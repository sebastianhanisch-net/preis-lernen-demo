"""Schätzer: Logit-Maximum-Likelihood aus gebuchten und nicht gebuchten Anfragen, mit schwacher Normalstrafe und Klemmen.

Modell: Eine Anfrage bucht zum Preis p mit Wahrscheinlichkeit 1 / (1 + exp(-(a - b p))). Die Daten stehen je Preisstufe als Zahl der Anfragen n[k]
und Zahl der Buchungen s[k]. Geschätzt wird (a, b) als Maximum von

    Summe_k [ s_k z_k - n_k log(1 + e^{z_k}) ]  -  ((a - 0)^2 + (b - 0,5)^2) / (2 * 10^2),     z_k = a - b p_k,

im Kasten a in [-5, 12], b in [0,05, 6]. Die Funktion ist streng konkav, das Maximum also eindeutig. Alle Funktionen rechnen R Läufe gleichzeitig:
n und s haben die Form (R, K), a und b die Form (R,)."""

import numpy as np

import prl_constants as C


def kaufwahrscheinlichkeit(p, a, b):
    """1 / (1 + exp(-(a - b p))); bei p = a / b genau 0,5."""
    return 1.0 / (1.0 + np.exp(-np.clip(a - b * p, -30.0, 30.0)))


def zielwert(n: np.ndarray, s: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bestrafte Log-Likelihood je Lauf."""
    z = a[:, None] - b[:, None] * C.PREISE
    ll = (s * z - n * np.logaddexp(0.0, z)).sum(axis=1)
    return ll - ((a - C.PRIOR_A) ** 2 + (b - C.PRIOR_B) ** 2) / (2.0 * C.PRIOR_SD ** 2)


def gradient_und_information(n: np.ndarray, s: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Gradient (g_a, g_b) der bestraften Log-Likelihood und die Einträge (i_aa, i_ab, i_bb) von minus der Hesse-Matrix."""
    mu = kaufwahrscheinlichkeit(C.PREISE, a[:, None], b[:, None])
    rest = s - n * mu
    gewicht = n * mu * (1.0 - mu)
    g_a = rest.sum(axis=1) - (a - C.PRIOR_A) / C.PRIOR_SD ** 2
    g_b = -(rest * C.PREISE).sum(axis=1) - (b - C.PRIOR_B) / C.PRIOR_SD ** 2
    i_aa = gewicht.sum(axis=1) + 1.0 / C.PRIOR_SD ** 2
    i_ab = -(gewicht * C.PREISE).sum(axis=1)
    i_bb = (gewicht * C.PREISE ** 2).sum(axis=1) + 1.0 / C.PRIOR_SD ** 2
    return g_a, g_b, i_aa, i_ab, i_bb


def ml_schritt(n: np.ndarray, s: np.ndarray, a: np.ndarray, b: np.ndarray):
    """Ein Newton-Schritt im Kasten: Eine Koordinate, die am Rand liegt und nach außen drängt, wird festgehalten; der Schritt ist auf Länge 1 je
    Koordinate begrenzt und wird halbiert, solange der Zielwert fällt."""
    g_a, g_b, i_aa, i_ab, i_bb = gradient_und_information(n, s, a, b)
    fest_a = ((a <= C.A_MIN) & (g_a < 0)) | ((a >= C.A_MAX) & (g_a > 0))
    fest_b = ((b <= C.B_MIN) & (g_b < 0)) | ((b >= C.B_MAX) & (g_b > 0))
    det = i_aa * i_bb - i_ab ** 2
    d_a = (i_bb * g_a - i_ab * g_b) / det
    d_b = (i_aa * g_b - i_ab * g_a) / det
    d_a = np.where(fest_b, g_a / i_aa, d_a)
    d_b = np.where(fest_a, g_b / i_bb, d_b)
    d_a = np.where(fest_a, 0.0, d_a)
    d_b = np.where(fest_b, 0.0, d_b)
    stutz = 1.0 / np.maximum(1.0, np.maximum(np.abs(d_a), np.abs(d_b)))
    alt = zielwert(n, s, a, b)
    toleranz = 1e-10 * (1.0 + np.abs(alt))
    for _ in range(30):
        a_neu = np.clip(a + stutz * d_a, C.A_MIN, C.A_MAX)
        b_neu = np.clip(b + stutz * d_b, C.B_MIN, C.B_MAX)
        schlechter = zielwert(n, s, a_neu, b_neu) < alt - toleranz
        if not schlechter.any():
            break
        stutz = np.where(schlechter, stutz * 0.5, stutz)
    return a_neu, b_neu


def schaetze(n: np.ndarray, s: np.ndarray, a: np.ndarray, b: np.ndarray, max_schritte: int = 60, genau: float = 1e-7):
    """Newton-Schritte vom Startwert (a, b) aus, bis sich in keinem Lauf mehr etwas um mehr als `genau` ändert."""
    for _ in range(max_schritte):
        a_neu, b_neu = ml_schritt(n, s, a, b)
        weite = max(np.abs(a_neu - a).max(), np.abs(b_neu - b).max())
        a, b = a_neu, b_neu
        if weite <= genau:
            break
    return a, b


def startwert(laeufe: int):
    """Mittel der Strafverteilung: a = 0, b = 0,5."""
    return np.full(laeufe, C.PRIOR_A), np.full(laeufe, C.PRIOR_B)

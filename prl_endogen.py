"""Reiter Endogenität: den Preis aus einer Preisgeschichte schätzen, die an etwas hing, das die Auswertung nicht sieht.

Modell (normiert, erfundene Einheiten): Absatz D = a - b p + s + Rauschen mit a = 2, b = 1; der beste feste Preis ist 1, der Erlös dort 1.
s ist ein Nachfragesignal (Mittel 0, Streuung `ss`), das der frühere Preissetzer sah und die Auswertung nicht. Der frühere Preis war
p = p0 + kappa * s / (2 b) + eigene Schwankung (Streuung `se`); kappa = 1 ist die für ihn beste Reaktion auf s. Ein gelostes ±delta je Periode
(`stoss`) ist der Preisstoß.

Grenzwert der Regressionssteigung bei unendlich vielen Daten (Standardrechnung zur ausgelassenen Variablen, hier selbst hergeleitet):
    cov(p, D) / var(p) = -b + k ss^2 / var(p),  k = kappa / (2 b),  var(p) = k^2 ss^2 + se^2 + delta^2
Mit R2 = k^2 ss^2 / var(p) (Anteil der Preisvarianz aus dem Signal) ist das -b (1 - 2 R2 / kappa): Ab R2 > kappa / 2 steigt die Gerade."""

import math

import numpy as np

import prl_blockrng as rng
import prl_constants as C

ZUEGE_JE_BEOBACHTUNG = 7


def preisvarianz(kappa: float, ss: float, se: float, delta: float = 0.0, b: float = C.END_B) -> float:
    return (kappa / (2 * b) * ss) ** 2 + se ** 2 + delta ** 2


def r_quadrat(kappa: float, ss: float, se: float, delta: float = 0.0, b: float = C.END_B):
    """Anteil der Preisvarianz, der vom Signal kommt; None, wenn der Preis gar nicht schwankt."""
    var = preisvarianz(kappa, ss, se, delta, b)
    return None if var <= 0 else (kappa / (2 * b) * ss) ** 2 / var


def grenzsteigung(kappa: float, ss: float, se: float, b: float = C.END_B, delta: float = 0.0):
    """Wohin die Steigung der Regression von D auf p mit wachsender Datenmenge geht; None ohne Preisschwankung (keine Regression möglich)."""
    var = preisvarianz(kappa, ss, se, delta, b)
    if var <= 0:
        return None
    return -b + kappa / (2 * b) * ss ** 2 / var


def grenzgerade(kappa: float, ss: float, se: float, p0: float, delta: float = 0.0):
    """(Achsenabschnitt, Steigung) im Grenzwert: Die Gerade geht durch den Mittelpunkt (p0, a - b p0) der Daten."""
    steig = grenzsteigung(kappa, ss, se, delta=delta)
    return (C.END_A - C.END_B * p0) - steig * p0, steig


def _mitte(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=-1, keepdims=True)


def ols(p: np.ndarray, d: np.ndarray):
    """Kleinste Quadrate von d auf p je Zeile: (Achse, Steigung). Zeilen ohne Preisschwankung liefern NaN."""
    p, d = np.atleast_2d(p), np.atleast_2d(d)
    x = _mitte(p)
    sxx = (x * x).sum(axis=1)
    ok = sxx > 1e-12 * np.maximum(1.0, (p * p).sum(axis=1))
    steig = np.where(ok, (x * _mitte(d)).sum(axis=1) / np.where(ok, sxx, 1.0), np.nan)
    return d.mean(axis=1) - steig * p.mean(axis=1), steig


def stoss_schaetzer(p: np.ndarray, d: np.ndarray, stoss: np.ndarray):
    """Nur den gelosten Stoß auswerten: Steigung = cov(stoss, d) / cov(stoss, p). Ohne Stoßvariation NaN."""
    p, d, z = np.atleast_2d(p), np.atleast_2d(d), _mitte(np.atleast_2d(stoss))
    nenner = (z * _mitte(p)).sum(axis=1)
    ok = np.abs(nenner) > 1e-12
    steig = np.where(ok, (z * _mitte(d)).sum(axis=1) / np.where(ok, nenner, 1.0), np.nan)
    return d.mean(axis=1) - steig * p.mean(axis=1), steig


def mit_kontrolle(p: np.ndarray, d: np.ndarray, w: np.ndarray):
    """Steigung von d auf p bei festgehaltener Messung w des Signals (Frisch-Waugh)."""
    p, d, c = np.atleast_2d(p), np.atleast_2d(d), _mitte(np.atleast_2d(w))
    scc = (c * c).sum(axis=1)
    pr = _mitte(p) - ((_mitte(p) * c).sum(axis=1) / scc)[:, None] * c
    dr = _mitte(d) - ((_mitte(d) * c).sum(axis=1) / scc)[:, None] * c
    steig = (pr * dr).sum(axis=1) / (pr * pr).sum(axis=1)
    return d.mean(axis=1) - steig * p.mean(axis=1), steig


def preisregel_standard(achse, steig, grenzen=C.END_PREISGRENZEN):
    """Preis, der p (Achse + Steigung p) maximiert, in den Preisgrenzen; bei nicht fallender Gerade die obere Grenze."""
    achse, steig = np.asarray(achse, float), np.asarray(steig, float)
    fallend = steig < 0
    p = np.where(fallend, achse / np.where(fallend, -2 * steig, 1.0), grenzen[1])
    return np.clip(p, *grenzen)


def preisregel_vorsichtig(achse, steig, mittel, streuung):
    """Nur im Bereich der Preisgeschichte (Mittel ± 2 Standardabweichungen); bei nicht fallender Gerade der alte Mittelpreis."""
    achse, steig = np.asarray(achse, float), np.asarray(steig, float)
    fallend = steig < 0
    p = np.where(fallend, achse / np.where(fallend, -2 * steig, 1.0), mittel)
    return np.clip(p, mittel - 2 * streuung, mittel + 2 * streuung)


def preis_aus(regel: str, achse, steig, mittel, streuung):
    if regel == "standard":
        return preisregel_standard(achse, steig)
    if regel == "vorsichtig":
        return preisregel_vorsichtig(achse, steig, mittel, streuung)
    raise ValueError(f"unbekannte Preisregel {regel!r}")


def erloes(p):
    return p * (C.END_A - C.END_B * p)


def verlust(p):
    """Entgangener erwarteter Erlös in % des Erlöses beim besten festen Preis."""
    best = erloes(C.END_A / (2 * C.END_B))
    return 100.0 * (1.0 - erloes(p) / best)


def stosskosten(delta: float) -> float:
    """Was ein gelostes ±delta je Periode im Mittel kostet, in % des besten Erlöses: b delta^2."""
    return 100.0 * C.END_B * delta ** 2 / erloes(C.END_A / (2 * C.END_B))


def mehr_der_alten_regel(kappa: float, ss: float, se: float, p0: float) -> float:
    """Um wie viel % der frühere, auf das Signal reagierende Preis mehr erlöst als der beste feste Preis (negativ: weniger).

    E[p (a - b p + s)] mit p = p0 + k s + eigene Schwankung, k = kappa / (2 b): p0 (a - b p0) + k ss^2 (1 - b k) - b se^2."""
    k = kappa / (2 * C.END_B)
    wert = erloes(p0) + k * ss ** 2 * (1 - C.END_B * k) - C.END_B * se ** 2
    return float(100.0 * (wert / erloes(C.END_A / (2 * C.END_B)) - 1.0))


def anteil_steigend(ss: tuple, se: tuple, kappa: tuple = (0.0, 1.5), teilung: int = 100) -> float:
    """Anteil (in %) des Bereichs, in dem die Grenzgerade steigt: kappa, Signalstreuung und eigene Schwankung gleichverteilt und unabhängig,
    ausgewertet auf den Mittelpunkten eines regelmäßigen Gitters (ohne Zufall)."""
    def mitten(lo, hi):
        return lo + (hi - lo) * (np.arange(teilung) + 0.5) / teilung

    k = mitten(*kappa)[:, None, None]
    s = mitten(*ss)[None, :, None]
    e = mitten(*se)[None, None, :]
    var = (k / (2 * C.END_B) * s) ** 2 + e ** 2
    return float(100.0 * np.mean(-C.END_B + k / (2 * C.END_B) * s ** 2 / var > 0))


# --- Simulation ------------------------------------------------------------------------------------------------------------------------------

def ziehe(seed: int, laeufe: int, n: int):
    """Standardisierte Zufallsgrößen je Lauf und Beobachtung: Signal, eigene Schwankung, Rauschen, Vorzeichen des Stoßes.

    Je Beobachtung werden 7 Züge verbraucht; die ersten Beobachtungen sind darum für jedes n dieselben."""
    u = rng.gleichverteilt(rng.lauf_seeds(seed, laeufe), 0, ZUEGE_JE_BEOBACHTUNG * n).reshape(laeufe, n, ZUEGE_JE_BEOBACHTUNG)

    def normal(i):
        # sweep-ok: prob-clamp-constant (nur Schutz vor log(0) im Box-Muller-Verfahren)
        return np.sqrt(-2.0 * np.log(np.maximum(u[:, :, i], 1e-12))) * np.cos(2.0 * math.pi * u[:, :, i + 1])

    return normal(0), normal(2), normal(4), np.where(u[:, :, 6] < 0.5, -1.0, 1.0)


def daten(zug, kappa: float, ss: float, se: float, p0: float, delta: float = 0.0, seps: float = C.END_RAUSCHEN):
    """Preise, Absätze, Signal und Stoß aus den standardisierten Zügen."""
    z_s, z_e, z_r, vz = zug
    s = ss * z_s
    stoss = delta * vz
    p = p0 + kappa / (2 * C.END_B) * s + se * z_e + stoss
    d = C.END_A - C.END_B * p + s + seps * z_r
    return p, d, s, stoss


def auswerten(p, d, stoss, auswertung: str, regel: str):
    """Schätzen und Preis wählen je Lauf: (Achse, Steigung, gewählter Preis)."""
    if auswertung == "alle":
        achse, steig = ols(p, d)
    elif auswertung == "stoss":
        achse, steig = stoss_schaetzer(p, d, stoss)
    else:
        raise ValueError(f"unbekannte Auswertung {auswertung!r}")
    preis = preis_aus(regel, achse, steig, p.mean(axis=1), p.std(axis=1))
    return achse, steig, preis


# --- Logit-Gegenprobe (Grenzwert, ohne Zufall) ---------------------------------------------------------------------------------------------

LOGIT_TAU, LOGIT_SE = 0.5, 0.03


def _logit(z):
    return 1.0 / (1.0 + np.exp(-z))


def _quadratur(knoten: int):
    x, w = np.polynomial.hermite_e.hermegauss(knoten)
    return x, w / w.sum()


def logit_grenzfall(kappa: float, p0: float = 1.0):
    """Buchungswahrscheinlichkeit sigma(2 + s - 2 p) statt linear, s ~ N(0; 0,5), Preis p0 + kappa * 0,25 * s + N(0; 0,03).

    Gibt (Grenzwert der logistischen Steigung, Verlust des Standardpreises in %, Verlust beim alten Preis in %) zurück, per Gauß-Hermite-
    Quadratur gerechnet. 0,25 ist die Ableitung des besten Preises nach s bei s = 0; bester Preis bei s = 0 ist 1."""
    xs, ws = _quadratur(80)
    xe, we = _quadratur(24)
    s = (LOGIT_TAU * xs)[:, None] + 0 * xe[None, :]
    p = p0 + kappa * 0.25 * s + LOGIT_SE * xe[None, :]
    y = _logit(2 + s - 2 * p)
    w = ws[:, None] * we[None, :]
    X = np.column_stack((np.ones(p.size), p.ravel()))
    y, w = y.ravel(), w.ravel()
    b = np.zeros(2)
    for _ in range(100):
        mu = _logit(X @ b)
        schritt = np.linalg.solve(X.T @ (X * (w * mu * (1 - mu))[:, None]), X.T @ (w * (y - mu)))
        b = b + schritt
        if np.abs(schritt).max() < 1e-10:
            break
    gitter = np.linspace(0.25, 2.0, 1751)
    wahr = gitter * (_logit(2 + LOGIT_TAU * xs[None, :] - 2 * gitter[:, None]) @ ws)
    fenster = gitter[(gitter >= C.END_PREISGRENZEN[0] - 1e-9) & (gitter <= C.END_PREISGRENZEN[1] + 1e-9)]
    preis = fenster[np.argmax(fenster * _logit(b[0] + b[1] * fenster))] if b[1] < 0 else C.END_PREISGRENZEN[1]
    def v(x):
        return float(100 * (1 - np.interp(x, gitter, wahr) / wahr.max()))
    return float(b[1]), v(preis), v(p0)

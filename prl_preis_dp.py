"""Preis-DP einer Abfahrt: exakte Rechnung für eine Kapazität, die zu einem festen Zeitpunkt verfällt.

ORIGINAL der Linie „Revenue Management und Preise“: Andere Demos kopieren diese Datei unverändert (bis auf den Import-Präfix) und vergleichen
den Quelltext in einem Kopier-Test. Nur numpy, keine Abhängigkeit von anderen Modulen der Demo und von Streamlit.

Modell
------
* C Slots, T Perioden. Je Periode höchstens eine Buchung über genau einen Slot; nicht verkaufte Slots verfallen, kein Restwert.
* Zur Wahl stehen K Preise (Vektor `preise`). Wird in einer Periode Preis j verlangt, kommt mit Wahrscheinlichkeit `q[j]` eine Buchung zustande.
  `q` ist also schon das Produkt aus Anfragewahrscheinlichkeit und Kaufanteil.
* `q` hat die Form (K,), wenn alle Perioden gleich sind, sonst (T, K) in zeitlicher Reihenfolge (Zeile 0 = erste Periode).
* Tabellen haben die Form (T, C): `tabelle[t, x - 1]` ist der Preisindex in Periode t (0 = erste) bei x freien Slots.
* Wertvektoren haben die Länge C + 1: `werte[x]` ist der erwartete Erlös ab der ersten Periode mit x freien Slots.
* Gleiche Werte: Der kleinere Preisindex gewinnt.

Rekursion (rückwärts, Restzeit wächst): V_neu(x) = V(x) + max_j q[j] (preise[j] - (V(x) - V(x - 1))). Die Differenz V(x) - V(x - 1) ist der
Grenzwert eines Slots (Bid-Price).
"""

import math

import numpy as np


def _perioden(q, T: int):
    """Funktion t -> q-Zeile der Periode t; prüft die Form von q."""
    q = np.asarray(q, float)
    if q.ndim == 1:
        return lambda t: q
    if q.shape[0] != T:
        raise ValueError(f"q hat {q.shape[0]} Zeilen, erwartet werden T = {T}")
    return lambda t: q[t]


def bellman_schritt(V: np.ndarray, preise: np.ndarray, q: np.ndarray):
    """Ein Rückwärtsschritt der DP. V: (C + 1,) Werte der Folgeperiode; gibt (neue Werte, gewählter Preisindex je x = 1..C) zurück."""
    d = V[1:] - V[:-1]                                            # Grenzwert eines Slots je Zustand
    A = np.empty((d.size, 2))
    A[:, 0] = 1.0
    A[:, 1] = d
    G = A @ np.vstack((q * preise, -q))                           # (C, K): q (p - d); als Matrixprodukt rund siebenmal schneller
    wahl = G.argmax(axis=1)
    neu = V.copy()
    neu[1:] += G[np.arange(d.size), wahl]
    return neu, wahl


def preis_dp(preise, q, C: int, T: int):
    """Exakte Preis-DP. Gibt (werte (C + 1,), tabelle (T, C)) zurück; werte[C] ist der erwartete Erlös der Abfahrt."""
    preise = np.asarray(preise, float)
    zeile = _perioden(q, T)
    V = np.zeros(C + 1)
    tabelle = np.zeros((T, C), dtype=np.uint16)
    for t in range(T - 1, -1, -1):
        V, tabelle[t] = bellman_schritt(V, preise, zeile(t))
    return V, tabelle


def bewerte_tabelle(tabelle: np.ndarray, preise, q) -> np.ndarray:
    """Erwarteter Erlös je Startbestand, wenn die Preise der Tabelle gesetzt werden und die Nachfrage `q` gilt (Wahrheit)."""
    preise = np.asarray(preise, float)
    T, C = tabelle.shape
    zeile = _perioden(q, T)
    W = np.zeros(C + 1)
    for t in range(T - 1, -1, -1):
        j = tabelle[t]
        W[1:] += zeile(t)[j] * (preise[j] + W[:-1] - W[1:])
    return W


def erwartete_verkaeufe(q, C: int, T: int) -> np.ndarray:
    """E[min(C, X)] mit X ~ Bin(T, q), je Eintrag von q: C - Summe_{k < C} (C - k) P(X = k), im Logarithmus gerechnet."""
    q = np.atleast_1d(np.asarray(q, float))
    if C >= T:
        return T * q                                              # der Bestand kann nicht ausgehen
    ergebnis = np.zeros(q.size)
    ergebnis[q >= 1.0] = min(C, T)
    innen = (q > 0.0) & (q < 1.0)
    if innen.any():
        p = q[innen]
        logp = T * np.log1p(-p)                                   # log P(X = 0)
        quot = np.log(p) - np.log1p(-p)
        fehlt = np.zeros(p.size)                                  # E[(C - X)+]
        for k in range(C):
            fehlt += (C - k) * np.exp(logp)
            logp += math.log((T - k) / (k + 1)) + quot
        ergebnis[innen] = C - fehlt
    return ergebnis


def festpreis_werte(preise, q, C: int, T: int) -> np.ndarray:
    """Erwarteter Erlös je Preis, wenn er die ganze Buchungszeit gilt. Bei konstantem q über die Binomialverteilung, sonst über die Rekursion."""
    preise = np.atleast_1d(np.asarray(preise, float))
    q = np.asarray(q, float)
    if q.ndim <= 1:
        return preise * erwartete_verkaeufe(q, C, T)
    zeile = _perioden(q, T)
    W = np.zeros((C + 1, preise.size))
    for t in range(T - 1, -1, -1):
        W[1:] += zeile(t) * (preise + W[:-1] - W[1:])
    return W[C]


def _nur_in_eine_richtung(preise, q, C: int, T: int, abwaerts: bool) -> float:
    preise = np.asarray(preise, float)
    if np.any(np.diff(preise) <= 0):
        raise ValueError("die Preise müssen aufsteigend und verschieden sein")
    zeile = _perioden(q, T)
    # D[x, k]: Wert bei x freien Slots, wenn nur noch Preise bis Index k (abwärts) bzw. ab Index k (aufwärts) erlaubt sind
    D = np.zeros((C + 1, preise.size))
    for t in range(T - 1, -1, -1):
        jetzt = D.copy()
        jetzt[1:] += zeile(t) * (preise + D[:-1] - D[1:])         # Preis j jetzt, danach gilt die Grenze j
        if abwaerts:
            D = np.maximum.accumulate(jetzt, axis=1)
        else:
            D = np.maximum.accumulate(jetzt[:, ::-1], axis=1)[:, ::-1]
    return float(D[C, -1] if abwaerts else D[C, 0])


def leiter_nur_abschriften(preise, q, C: int, T: int) -> float:
    """Beste Politik auf einer Preisleiter (aufsteigend), bei der der Preis im Lauf der Buchungszeit nie steigt."""
    return _nur_in_eine_richtung(preise, q, C, T, abwaerts=True)


def leiter_nur_aufschlaege(preise, q, C: int, T: int) -> float:
    """Beste Politik auf einer Preisleiter (aufsteigend), bei der der Preis nie fällt."""
    return _nur_in_eine_richtung(preise, q, C, T, abwaerts=False)


def simuliere_abfahrt(wahl, preise, q, C: int, u: np.ndarray) -> dict:
    """Eine Abfahrt mit vorgegebenen Zufallszahlen u (T Werte in [0, 1)): Buchung in Periode t, wenn u[t] < q[j].

    `wahl` ist eine Tabelle (T, C) oder ein einzelner Preisindex (fester Preis). Dieselben u für zwei Regeln heißt: dieselben Kunden
    (wer zu einem höheren Preis bucht, bucht auch zu einem niedrigeren, sofern q mit dem Preis fällt).
    Gibt Preisindex je Periode (-1, sobald ausverkauft), freie Slots nach 0..T Perioden und den Erlös zurück."""
    preise = np.asarray(preise, float)
    T = len(u)
    zeile = _perioden(q, T)
    index = np.full(T, -1, dtype=int)
    rest = np.zeros(T + 1, dtype=int)
    rest[0] = C
    erloes = 0.0
    x = C
    for t in range(T):
        if x > 0:
            j = int(wahl[t, x - 1]) if np.ndim(wahl) == 2 else int(wahl)
            index[t] = j
            if u[t] < zeile(t)[j]:
                erloes += float(preise[j])
                x -= 1
        rest[t + 1] = x
    return {"index": index, "rest": rest, "erloes": erloes, "verkauft": C - x}

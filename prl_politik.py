"""Preisregeln für viele Läufe gleichzeitig: Preistabelle (DP je Restzeit und freien Slots) oder ein Preis je Abfahrt, ihre exakte Bewertung,
die Startpreise und das erzwungene Experimentieren.

Eine Regel ist ein Array von Preisindizes: Form (R,) für einen Preis je Abfahrt, Form (T, R, C) für eine Tabelle mit `regel[t, r, x - 1]`
(Periode t, 0 = erste; x freie Slots). `q` ist die Verkaufswahrscheinlichkeit je Periode, Form (R, K) oder (K,) für alle Läufe gleich.

Die Preis-DP für eine einzelne Abfahrt steht im Original `prl_preis_dp.py`; hier steht dieselbe Rekursion über viele Läufe (Test: gleiche
Werte). Gleiche Werte: Der kleinere Preisindex gewinnt, wie im Original."""

import math

import numpy as np

import prl_constants as C
import prl_preis_dp as dp
from prl_schaetzer import kaufwahrscheinlichkeit


def verkaufswahrscheinlichkeit(a, b, lam: float = C.LAM) -> np.ndarray:
    """lam mal Buchungswahrscheinlichkeit je Preis; Form (R, K)."""
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return lam * kaufwahrscheinlichkeit(C.PREISE, a[:, None], b[:, None])


def tabelle(q: np.ndarray, slots: int, perioden: int = C.PERIODEN) -> np.ndarray:
    """Preistabelle je Lauf, Form (T, R, slots). Rückwärts: V(x) += max_j q_j (p_j - (V(x) - V(x - 1)))."""
    q = np.atleast_2d(q)
    laeufe = q.shape[0]
    qp = (q * C.PREISE)[:, None, :]
    minus_q = -q[:, None, :]
    V = np.zeros((laeufe, slots + 1))
    wahl = np.zeros((perioden, laeufe, slots), dtype=np.int16)
    puffer = np.empty((laeufe, slots, q.shape[1]))                   # wiederverwendet: rund dreimal schneller als je Periode neu anzulegen
    for t in range(perioden - 1, -1, -1):
        # Mit höchstens `rest` Perioden (diese eingeschlossen) sind Slots über `rest` hinaus wertlos: V(x) = V(rest) für x >= rest.
        oben = min(slots, perioden - t)
        d = V[:, 1:oben + 1] - V[:, :oben]
        wert = puffer[:, :oben]
        np.multiply(d[:, :, None], minus_q, out=wert)
        wert += qp                                                   # q (p - d)
        j = wert.argmax(axis=2)
        flach = j.ravel() + np.arange(0, laeufe * oben * q.shape[1], q.shape[1])
        bestes = wert.reshape(-1)[flach].reshape(laeufe, oben) if oben == slots else np.take_along_axis(wert, j[:, :, None], axis=2)[:, :, 0]
        wahl[t, :, :oben] = j
        V[:, 1:oben + 1] += bestes
        if oben < slots:
            wahl[t, :, oben:] = j[:, -1:]
            V[:, oben + 1:] = V[:, oben:oben + 1]
    return wahl


def verkaeufe(q: np.ndarray, slots: int, perioden: int) -> np.ndarray:
    """E[min(slots, Bin(perioden, q))] elementweise, über die Funktion des Originals."""
    q = np.asarray(q, float)
    return dp.erwartete_verkaeufe(q.ravel(), slots, perioden).reshape(q.shape)


def ein_preis(q: np.ndarray, slots: int, perioden: int = C.PERIODEN) -> np.ndarray:
    """Bester einzelner Preis je Lauf (Index), exakt über die Binomialverteilung."""
    q = np.atleast_2d(q)
    return (C.PREISE * verkaeufe(q, slots, perioden)).argmax(axis=1).astype(np.int16)


def beste_regel(q: np.ndarray, slots: int, klasse: str, perioden: int = C.PERIODEN) -> np.ndarray:
    """Die beste Regel der Klasse für die Nachfrage q. Kann die Grenze nie binden (slots >= perioden), ist auch die Tabelle ein einziger Preis."""
    if klasse == "einpreis" or slots >= perioden:
        return ein_preis(q, slots, perioden)
    if klasse != "tabelle":
        raise ValueError(f"unbekannte Klasse {klasse!r}")
    return tabelle(q, slots, perioden)


def bewerte(regel: np.ndarray, q_wahr: np.ndarray, slots: int, perioden: int = C.PERIODEN) -> np.ndarray:
    """Exakter erwarteter Erlös je Abfahrt jeder Regel unter der wahren Nachfrage; Form (R,)."""
    laeufe = regel.shape[0] if regel.ndim == 1 else regel.shape[1]
    q_wahr = np.broadcast_to(q_wahr, (laeufe, C.PREIS_ANZAHL))
    zeile = np.arange(laeufe)
    if regel.ndim == 1:
        return C.PREISE[regel] * verkaeufe(q_wahr[zeile, regel], slots, perioden)
    W = np.zeros((laeufe, slots + 1))
    for t in range(perioden - 1, -1, -1):
        j = regel[t]
        q = q_wahr[zeile[:, None], j]
        W[:, 1:] += q * (C.PREISE[j] + W[:, :-1] - W[:, 1:])
    return W[:, slots]


def preis_jetzt(regel: np.ndarray, t: int, x: np.ndarray) -> np.ndarray:
    """Preisindex je Lauf in Periode t bei x freien Slots (x = 0 liefert den Preis für einen Slot; verkauft wird dann nicht)."""
    if regel.ndim == 1:
        return regel
    return regel[t, np.arange(regel.shape[1]), np.maximum(x, 1) - 1]


def experimentier_versatz(s: int, kappa: float) -> int:
    """Verschiebung in Preisstufen für Abfahrt s: ±kappa * s^(-1/4) in Preiseinheiten, auf die nächste Stufe gerundet (halbe Stufen aufwärts);
    ungerade s verschieben nach oben, gerade nach unten."""
    stufen = int(math.floor(kappa * s ** -0.25 / C.PREIS_SCHRITT + 0.5 + 1e-9))
    return stufen if s % 2 else -stufen


def verschiebe(regel: np.ndarray, stufen: int) -> np.ndarray:
    """Alle Preise der Regel um `stufen` Preisstufen, an den Rändern der Preisleiter abgeschnitten."""
    if stufen == 0:
        return regel
    return np.clip(regel + stufen, 0, C.PREIS_ANZAHL - 1).astype(regel.dtype)


def startpreise(u: np.ndarray) -> np.ndarray:
    """Aus Zahlen in [0, 1) eine Preisstufe zwischen 9 und 36 (Preise 1,4 bis 4,1), gleichverteilt."""
    breite = C.START_INDEX_MAX - C.START_INDEX_MIN + 1
    return (C.START_INDEX_MIN + np.floor(u * breite)).astype(np.int16)


def zweiter_startpreis(u: np.ndarray, erster: np.ndarray) -> np.ndarray:
    """Gleichverteilt unter den Stufen 9 bis 36 ohne die erste (Schema „zwei verschiedene Startpreise“, nur für Messungen)."""
    breite = C.START_INDEX_MAX - C.START_INDEX_MIN
    k = (C.START_INDEX_MIN + np.floor(u * breite)).astype(np.int16)
    return k + (k >= erster).astype(np.int16)

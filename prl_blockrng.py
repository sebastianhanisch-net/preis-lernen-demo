"""Vektorisierte Blockfassung desselben SplitMix64-Bitstroms wie `prl_rng.SplitMix64` (nur numpy).

SplitMix64 erhöht den Zustand je Zug um eine feste Konstante, der i-te Wert eines Stroms lässt sich also direkt berechnen. So hat jeder Lauf einen
eigenen Strom, und jede Abfahrt einen festen Abschnitt darin: Verschiedene Regeln sehen dieselben Anfragen, und Lauf 7 eines Stapels von 100 ist
derselbe wie Lauf 7 eines Stapels von 500."""

import numpy as np

GAMMA = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1
_G = np.uint64(GAMMA)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _mische(z: np.ndarray) -> np.ndarray:
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def ausgaben(seeds, start: int, anzahl: int) -> np.ndarray:
    """Die Ausgaben Nummer start+1 bis start+anzahl der Ströme `seeds` (Skalar oder (R,)); Form (anzahl,) bzw. (R, anzahl), dtype uint64."""
    skalar = np.ndim(seeds) == 0
    s = np.asarray([int(seeds) & MASK] if skalar else seeds, dtype=np.uint64)
    schritte = np.arange(start + 1, start + anzahl + 1, dtype=np.uint64) * _G
    erg = _mische(s[:, None] + schritte[None, :])
    return erg[0] if skalar else erg


def gleichverteilt(seeds, start: int, anzahl: int) -> np.ndarray:
    """Wie `SplitMix64.random()`, blockweise: Werte in [0, 1) mit 53 Bit."""
    return (ausgaben(seeds, start, anzahl) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def lauf_seeds(haupt_seed: int, laeufe: int) -> np.ndarray:
    """Seeds der einzelnen Läufe: die ersten `laeufe` Ausgaben des Stroms mit dem Zufalls-Seed `haupt_seed`."""
    return ausgaben(int(haupt_seed), 0, laeufe)


def normal(seeds, start: int, anzahl: int) -> np.ndarray:
    """Standardnormalverteilte Werte (Box-Muller, je Wert zwei Züge). Mit np.log/np.cos gerechnet: in der letzten Binärstelle plattformabhängig."""
    u = gleichverteilt(seeds, start, 2 * anzahl)
    u1 = np.maximum(u[..., 0::2], 1e-12)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u[..., 1::2])

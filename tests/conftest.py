"""Gemeinsame Fixtures: Pfad zur Demo, die eingefrorenen Messreihen und die Mini-Instanzen."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def tabellen():
    return json.loads((ROOT / "prl_tabellen.json").read_text(encoding="utf-8"))


@pytest.fixture
def wahr():
    """Basisfall: Verkaufswahrscheinlichkeit je Periode, Form (1, 46)."""
    import prl_politik as P
    return P.verkaufswahrscheinlichkeit(3.0, 1.0)


@pytest.fixture
def zaehlungen():
    """Zwei Preise mit je 100 Anfragen: bei 1,5 (Stufe 10) 80 Buchungen, bei 3,5 (Stufe 30) 30 Buchungen. Ohne Strafe und Klemmen löst
    das Logit-Modell beide Anteile genau: a - 1,5 b = ln 4, a - 3,5 b = ln(3/7)."""
    n = np.zeros((1, 46))
    s = np.zeros((1, 46))
    n[0, 10] = n[0, 30] = 100
    s[0, 10], s[0, 30] = 80, 30
    return n, s

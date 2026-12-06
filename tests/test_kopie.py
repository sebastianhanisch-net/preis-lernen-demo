"""`prl_preis_dp.py` ist die unveränderte Kopie von `dyp_preis_dp.py` aus dynamischer-preis-demo.

Liegt der Nachbarordner daneben (lokal), wird Quelltext gegen Quelltext verglichen; sonst (CI) gegen die hinterlegte Prüfsumme des Quelltexts
mit vereinheitlichten Zeilenenden. Wer das Original ändert, muss die Kopie nachziehen und die Prüfsumme erneuern."""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
KOPIE = ROOT / "prl_preis_dp.py"
ORIGINAL = ROOT.parent / "dynamischer-preis-demo" / "dyp_preis_dp.py"
PRUEFSUMME = "76985f00d693bd5c44b222d3ddb6a2418b9de1a7d82834c34cfbc8406dacd318"


def _text(pfad: Path) -> str:
    return pfad.read_text(encoding="utf-8").replace("\r\n", "\n")


def test_kopie_passt_zur_pruefsumme():
    assert hashlib.sha256(_text(KOPIE).encode("utf-8")).hexdigest() == PRUEFSUMME


def test_kopie_ist_gleich_dem_original():
    if not ORIGINAL.is_file():
        pytest.skip("Nachbarordner dynamischer-preis-demo liegt nicht daneben")
    assert _text(KOPIE) == _text(ORIGINAL)

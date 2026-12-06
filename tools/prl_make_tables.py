"""Erzeugt oder prüft `prl_tabellen.json` (die eingefrorenen Messreihen).

    python tools/prl_make_tables.py                 alle Teile neu rechnen und schreiben
    python tools/prl_make_tables.py --teil basis    nur einen Teil (mehrfach möglich), die übrigen bleiben
    python tools/prl_make_tables.py --check         alle (oder die mit --teil genannten) Teile neu rechnen und mit der Datei vergleichen

`--check` vergleicht Zahlen mit einer kleinen Toleranz: Auf anderen Plattformen können exp und log in der letzten Binärstelle abweichen, einzelne
Läufe dann anders verlaufen und Anteile sich um wenige Zehntelpunkte verschieben (mit --toleranz einstellbar)."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prl_raster  # noqa: E402

DATEI = ROOT / "prl_tabellen.json"


def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {}


def schreiben(daten: dict):
    geordnet = {name: daten[name] for name in prl_raster.TEILE if name in daten}
    DATEI.write_text(json.dumps(geordnet, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def abweichungen(alt, neu, pfad: str, toleranz: float) -> list:
    if isinstance(alt, dict) and isinstance(neu, dict):
        if set(alt) != set(neu):
            return [f"{pfad}: andere Schlüssel"]
        return [m for k in alt for m in abweichungen(alt[k], neu[k], f"{pfad}.{k}", toleranz)]
    if isinstance(alt, list) and isinstance(neu, list):
        if len(alt) != len(neu):
            return [f"{pfad}: andere Länge"]
        return [m for i, (a, n) in enumerate(zip(alt, neu)) for m in abweichungen(a, n, f"{pfad}[{i}]", toleranz)]
    if isinstance(alt, (int, float)) and isinstance(neu, (int, float)):
        return [] if math.isclose(alt, neu, rel_tol=1e-3, abs_tol=toleranz) else [f"{pfad}: {alt} -> {neu}"]
    return [] if alt == neu else [f"{pfad}: {alt!r} -> {neu!r}"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--teil", action="append", choices=list(prl_raster.TEILE), help="nur diese Teile")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--toleranz", type=float, default=0.002)
    args = ap.parse_args(argv)
    teile = args.teil or list(prl_raster.TEILE)
    daten = laden()
    fehler = []
    for name in teile:
        t = time.perf_counter()
        neu = json.loads(json.dumps(prl_raster.TEILE[name]()))
        if args.check:
            if name not in daten:
                fehler.append(f"{name}: fehlt in der Datei")
            else:
                fehler += abweichungen(daten[name], neu, name, args.toleranz)
        else:
            daten = laden()
            daten[name] = neu
            schreiben(daten)
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
    if args.check:
        print(f"{len(teile)} Teile verglichen, {len(fehler)} Abweichungen")
        for zeile in fehler[:40]:
            print("  " + zeile)
        return 1 if fehler else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

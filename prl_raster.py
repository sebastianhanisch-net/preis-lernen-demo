"""Eingefrorene Messreihen: Jede Funktion rechnet einen Teil von `prl_tabellen.json` neu (Erzeuger: tools/prl_make_tables.py).

Alle Zufalls-Seeds, Laufzahlen und Abfahrtszahlen stehen hier; die Abstimmung (Stärke des Experimentierens, Größe des Preisstoßes) läuft auf
eigenen Seeds, gemessen wird auf anderen. Anteile in % der Läufe, Verlust und Regret in % der besten Regel derselben Klasse."""

import numpy as np

import prl_blockrng as rng
import prl_constants as C
import prl_endogen as E
import prl_politik as P
from prl_lernen import Fall, lernlauf

SEED = 9001                       # Mess-Seed
SEEDS_ZUSATZ = (9002, 9003)       # Gegenprobe mit anderen Läufen
SEED_ABSTIMMEN = 9101             # Stärke des Experimentierens
LAEUFE_ABSTIMMEN = 200
SEED_ZUFALL_AUFGABEN, SEED_ZUFALL_LAEUFE, ZUFALL_AUFGABEN, ZUFALL_ABFAHRTEN = 9201, 9202, 600, 300
KAPPAS_ABSTIMMEN = {5: (0.1, 0.15, 0.25, 0.5, 1.0, 2.0), 20: (0.25, 0.5, 1.0, 2.0)}
MARKEN = (20, 100, 400)
KURVE = (2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400)
BESTAND_ZUSATZ_C = (1, 2, 5, 8, 10)
PARAMETER_ALPHA = (2.0, 4.0)
PARAMETER_C = (5, 8, 10, 12, 14, 16, 20)
ECKEN = ((4.0, 0.75, 8), (4.0, 0.75, 10), (2.0, 0.75, 1), (2.0, 0.75, 2))      # (alpha, beta, C): Bestände mit flacherer Nachfrage
ECKEN_SEEDS = (SEED, 9002)

# Endogenität
SEED_HILFEN, SEED_MENGE, SEED_DELTA, SEED_AUFGABEN = 9301, 9302, 9303, 9304
ZELLE = {"kappa": 1.0, "ss": 0.2, "se": 0.05, "p0": 0.8}
DELTAS_ABSTIMMEN = (0.02, 0.05, 0.1, 0.15, 0.2)
DELTA_STANDARD = 0.05
RASTER_AUFGABEN, RASTER_ABSTIMM_AUFGABEN, RASTER_N, RASTER_LAEUFE, RASTER_HORIZONT = 1000, 300, 500, 100, 5000


def _r(x):
    """Sechs Nachkommastellen in der Datei: App und README runden jede Zahl dann nur einmal."""
    return round(float(x), 6)


def _marken(e, marken):
    return {str(s): [_r(e.anteil(s, C.SCHWELLE_1)), _r(e.anteil(s, C.SCHWELLE_5))] for s in marken if s <= e.abfahrten}


def _zusammen(e) -> dict:
    """Die Kennzahlen eines Stapels, wie sie in den Tabellen stehen."""
    s = e.abfahrten
    return {"anteil": _marken(e, [m for m in MARKEN if m <= s] + ([s] if s not in MARKEN else [])),
            "regret": _r(e.regret.mean()), "regret_se": _r(e.regret.std(ddof=1) / np.sqrt(e.regret.size)), "regret_median": _r(np.median(e.regret)),
            "regret_p90": _r(np.quantile(e.regret, 0.9)), "spanne": _r(e.spanne.mean())}


def _kurve(e) -> list:
    return [[s, _r(e.anteil(s, C.SCHWELLE_1)), _r(e.anteil(s, C.SCHWELLE_5))] for s in KURVE if e.fall.nstart <= s <= e.abfahrten]


def abstand_einpreis(slots: int, alpha=C.ALPHA, beta=C.BETA) -> float:
    """Um wie viel Prozent der beste einzelne Preis bei bekannter Nachfrage unter der besten Preistabelle liegt."""
    q = P.verkaufswahrscheinlichkeit(alpha, beta)
    tab = P.bewerte(P.beste_regel(q, slots, "tabelle"), q, slots)[0]
    ein = P.bewerte(P.beste_regel(q, slots, "einpreis"), q, slots)[0]
    return float(100.0 * (1.0 - ein / tab))


def buchungen_ohne_grenze(alpha=C.ALPHA, beta=C.BETA) -> float:
    """Erwartete Buchungen je Abfahrt beim besten Preis, wenn die Grenze nicht bindet."""
    q = P.verkaufswahrscheinlichkeit(alpha, beta)
    j = P.beste_regel(q, C.OHNE_GRENZE, "tabelle")[0]
    return float(C.PERIODEN * q[0, j])


# --- Preise lernen -----------------------------------------------------------------------------------------------------------------------------

def teil_basis() -> dict:
    """Ohne Grenze, 2 Startabfahrten, 1600 Abfahrten."""
    e = lernlauf(Fall(), SEED, C.LAEUFE, C.ABFAHRTEN_LANG)
    return {"anteil": _marken(e, (20, 100, 400, 1600)), "regret_400": _r(e.regret_bis[400].mean()), "regret_1600": _r(e.regret.mean()),
            "unveraendert_400_1600": _r(100 * np.mean(e.preis[400] == e.preis[1600]))}


def teil_seeds() -> list:
    zeilen = []
    for schema in C.SCHEMATA:
        for seed in (SEED, *SEEDS_ZUSATZ):
            e = lernlauf(Fall(schema=schema), seed, C.LAEUFE)
            zeilen.append({"schema": schema, "seed": seed, "u1": _r(e.anteil(400, 1)), "u5": _r(e.anteil(400, 5)), "regret": _r(e.regret.mean())})
    return zeilen


def teil_start() -> list:
    zeilen = []
    for n in (2, 5, 10, 20):
        e = lernlauf(Fall(nstart=n), SEED, C.LAEUFE)
        zeilen.append({"nstart": n, "u1": _r(e.anteil(400, 1)), "u5": _r(e.anteil(400, 5)), "regret": _r(e.regret.mean())})
    return zeilen


def _bestand(klasse: str) -> dict:
    erg = {}
    for c in range(C.C_MIN, C.C_MAX + 1):
        e = lernlauf(Fall(slots=c, klasse=klasse), SEED, C.LAEUFE)
        z = _zusammen(e)
        z["kurve"] = _kurve(e)
        z["unveraendert_100_400"] = _r(100 * np.mean(e.preis[100] == e.preis[400]))
        z["abstand"] = _r(abstand_einpreis(c) if klasse == "einpreis" else 0.0)
        erg[str(c)] = z
        print(f"    {klasse} C={c}: {z['anteil']['400']}", flush=True)
    return erg


def teil_bestand() -> dict:
    return _bestand("tabelle")


def teil_einpreis() -> dict:
    return _bestand("einpreis")


def teil_bestand_seeds() -> list:
    zeilen = []
    for seed in SEEDS_ZUSATZ:
        for c in BESTAND_ZUSATZ_C:
            e = lernlauf(Fall(slots=c), seed, C.LAEUFE)
            zeilen.append({"c": c, "seed": seed, "u1": _r(e.anteil(400, 1)), "u5": _r(e.anteil(400, 5)), "regret": _r(e.regret.mean())})
    return zeilen


def teil_parameter() -> list:
    zeilen = []
    for alpha in PARAMETER_ALPHA:
        for c in PARAMETER_C:
            e = lernlauf(Fall(slots=c, alpha=alpha), SEED, C.LAEUFE)
            zeilen.append({"alpha": alpha, "c": c, "u1": _r(e.anteil(400, 1)), "u5": _r(e.anteil(400, 5)), "regret": _r(e.regret.mean()),
                           "buchungen_ohne_grenze": _r(buchungen_ohne_grenze(alpha))})
        print(f"    alpha={alpha} fertig", flush=True)
    return zeilen


def teil_ecken() -> list:
    """Preistabelle bei beta = 0,75: Bestände, die nicht über den Buchungen ohne Grenze liegen."""
    zeilen = []
    for alpha, beta, c in ECKEN:
        for seed in ECKEN_SEEDS:
            e = lernlauf(Fall(slots=c, alpha=alpha, beta=beta), seed, C.LAEUFE)
            zeilen.append({"alpha": alpha, "beta": beta, "c": c, "seed": seed, "u1": _r(e.anteil(400, 1)), "u5": _r(e.anteil(400, 5)),
                           "regret": _r(e.regret.mean()), "buchungen_ohne_grenze": _r(buchungen_ohne_grenze(alpha, beta))})
            print(f"    ecken alpha={alpha} beta={beta} C={c} Seed {seed}: {zeilen[-1]['u1']}", flush=True)
    return zeilen


def zufallsaufgaben():
    """600 Logit-Nachfragen: beta in 0,7 bis 2,5; der Preis, bei dem die Hälfte bucht (alpha / beta), in 1,5 bis 3,5."""
    u = rng.gleichverteilt(SEED_ZUFALL_AUFGABEN, 0, 2 * ZUFALL_AUFGABEN)
    beta = 0.7 + 1.8 * u[0::2]
    mitte = 1.5 + 2.0 * u[1::2]
    return beta * mitte, beta


def teil_zufall() -> list:
    alpha, beta = zufallsaufgaben()
    zeilen = []
    for c in (3, 7, 20):
        for klasse in C.KLASSEN:
            e = lernlauf(Fall(slots=c, klasse=klasse, alpha=alpha, beta=beta), SEED_ZUFALL_LAEUFE, ZUFALL_AUFGABEN, ZUFALL_ABFAHRTEN)
            z = {"c": c, "klasse": klasse, "u1": _r(e.anteil(ZUFALL_ABFAHRTEN, 1)), "u5": _r(e.anteil(ZUFALL_ABFAHRTEN, 5)),
                 "regret": _r(e.regret.mean()), "regret_se": _r(e.regret.std(ddof=1) / np.sqrt(ZUFALL_AUFGABEN)), "regret_median": _r(np.median(e.regret))}
            zeilen.append(z)
            print(f"    Zufallsaufgaben C={c} {klasse}: {z['u1']} / {z['u5']}", flush=True)
    return zeilen


def teil_abstimmen() -> list:
    zeilen = []
    for c, kappas in KAPPAS_ABSTIMMEN.items():
        for kappa in (0.0, *kappas):
            e = lernlauf(Fall(slots=c, kappa=kappa), SEED_ABSTIMMEN, LAEUFE_ABSTIMMEN)
            zeilen.append({"c": c, "kappa": kappa, "regret": _r(e.regret.mean())})
            print(f"    abstimmen C={c} kappa={kappa}: {zeilen[-1]['regret']}", flush=True)
    return zeilen


def abgestimmt(abstimm_zeilen: list) -> dict:
    """Je C die Stärke mit dem kleinsten mittleren Regret auf den Abstimm-Läufen (ohne kappa = 0)."""
    return {c: min((z for z in abstimm_zeilen if z["c"] == c and z["kappa"] > 0), key=lambda z: z["regret"])["kappa"] for c in KAPPAS_ABSTIMMEN}


def gepaart(gierig: np.ndarray, anders: np.ndarray):
    """Gepaarte Differenz gierig minus anders (positiv: das Andere spart Regret) mit Standardfehler."""
    d = gierig - anders
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))


def zwang_zeile(e, e0) -> dict:
    spart, se = gepaart(e0.regret, e.regret)
    return {"kappa": e.fall.kappa, "regret": _r(e.regret.mean()), "spart": _r(spart), "spart_se": _r(se), "u1": _r(e.anteil(e.abfahrten, 1)),
            "u5": _r(e.anteil(e.abfahrten, 5)), "besser": _r(100 * np.mean(e.regret < e0.regret))}


def teil_zwang() -> list:
    zeilen = []
    for c in C.EXP3_C:
        e0 = lernlauf(Fall(slots=c), SEED, C.LAEUFE)
        for kappa in sorted(set(C.KAPPAS) | set(KAPPAS_ABSTIMMEN[c])):
            e = e0 if kappa == 0 else lernlauf(Fall(slots=c, kappa=kappa), SEED, C.LAEUFE)
            zeilen.append({"c": c, **zwang_zeile(e, e0)})
            print(f"    zwang C={c} kappa={kappa}: {zeilen[-1]['regret']}", flush=True)
    return zeilen


# --- Endogenität -------------------------------------------------------------------------------------------------------------------------------

def _median_verlust(preis) -> float:
    return _r(np.median(E.verlust(preis)))


def teil_hilfen() -> list:
    """Was in der Zelle kappa = 1 hilft: Median-Verlust über 1 000 Läufe bei 200 / 1 000 / 5 000 Beobachtungen (Standardregel)."""
    laeufe = 1000
    kappa, ss, se, p0 = ZELLE["kappa"], ZELLE["ss"], ZELLE["se"], ZELLE["p0"]
    zeilen = {}
    for n in (200, 1000, 5000):
        zug = E.ziehe(SEED_HILFEN, laeufe, n)
        werte = {}
        p, d, s, stoss = E.daten(zug, kappa, ss, se, p0)
        werte["regression"] = _median_verlust(E.auswerten(p, d, stoss, "alle", "standard")[2])
        werte["nie_aendern"] = _r(E.verlust(p0))
        for delta in (0.05, 0.1):
            pd, dd, _, st = E.daten(zug, kappa, ss, se, p0, delta=delta)
            werte[f"stoss_{delta}"] = _median_verlust(E.auswerten(pd, dd, st, "stoss", "standard")[2])
        werte["stoss_0.1_regression"] = _median_verlust(E.auswerten(pd, dd, st, "alle", "standard")[2])
        guete_zug = rng.normal(rng.lauf_seeds(SEED_HILFEN + 1, laeufe), 0, n)
        for guete in (0.9, 0.99):
            messung = s + ss * np.sqrt(1.0 / guete - 1.0) * guete_zug
            achse, steig = E.mit_kontrolle(p, d, messung)
            werte[f"signal_{guete}"] = _median_verlust(E.preisregel_standard(achse, steig))
            werte[f"signal_{guete}_steigung"] = _r(np.median(steig))
            vorsichtig = E.preisregel_vorsichtig(achse, steig, p.mean(axis=1), p.std(axis=1))
            werte[f"signal_{guete}_vorsichtig"] = _median_verlust(vorsichtig)
            werte[f"signal_{guete}_vorsichtig_preis"] = _r(np.median(vorsichtig))
        zeilen[n] = werte
        print(f"    hilfen n={n}: {werte}", flush=True)
    return [{"n": n, **w} for n, w in zeilen.items()]


def teil_menge() -> list:
    """Hilft mehr Datenmenge? Median-Verlust (Standard und vorsichtig) und Anteil steigender Geraden bei p0 = 0,8."""
    zeilen = []
    for kappa in (0.0, 0.25, 1.0):
        for n in (50, 200, 1000, 10000):
            laeufe = 500 if n < 10000 else 200
            p, d, _, stoss = E.daten(E.ziehe(SEED_MENGE, laeufe, n), kappa, ZELLE["ss"], ZELLE["se"], ZELLE["p0"])
            achse, steig, preis = E.auswerten(p, d, stoss, "alle", "standard")
            vors = E.preisregel_vorsichtig(achse, steig, p.mean(axis=1), p.std(axis=1))
            zeilen.append({"kappa": kappa, "n": n, "laeufe": laeufe, "standard": _median_verlust(preis), "vorsichtig": _median_verlust(vors),
                           "steigend": _r(100 * np.mean(steig >= 0)), "steigung": _r(np.median(steig))})
    return zeilen


def _aufgabe(u: np.ndarray) -> dict:
    return {"kappa": 1.5 * u[0], "ss": 0.05 + 0.35 * u[1], "se": 0.01 + 0.19 * u[2], "seps": 0.05 + 0.25 * u[3], "p0": 0.7 + 0.6 * u[4]}


def _versuch(zug, par: dict, delta: float, auswertung: str, regel: str):
    p, d, _, stoss = E.daten(zug, par["kappa"], par["ss"], par["se"], par["p0"], delta=delta, seps=par["seps"])
    return E.auswerten(p, d, stoss, auswertung, regel)[2]


def _mehrertrag(preis, p0: float, delta: float) -> float:
    """Mehrertrag gegenüber „Preis nie ändern“ in Periodenerträgen: Horizont mal Gewinn je Periode minus Kosten der Stöße während des Versuchs."""
    return float(RASTER_HORIZONT * (E.erloes(preis) - E.erloes(p0)).mean() - RASTER_N * C.END_B * delta ** 2)


def teil_delta() -> list:
    """Größe des Preisstoßes auf eigenen Aufgaben wählen: mittlerer Mehrertrag je Regel."""
    u = rng.gleichverteilt(SEED_DELTA, 0, 5 * RASTER_ABSTIMM_AUFGABEN).reshape(-1, 5)
    summe = {(d, r): 0.0 for d in DELTAS_ABSTIMMEN for r in C.REGELN_END}
    for i, zeile in enumerate(u):
        par = _aufgabe(zeile)
        zug = E.ziehe(SEED_DELTA * 1000 + i, RASTER_LAEUFE, RASTER_N)
        for delta in DELTAS_ABSTIMMEN:
            for regel in C.REGELN_END:
                summe[delta, regel] += _mehrertrag(_versuch(zug, par, delta, "stoss", regel), par["p0"], delta)
    return [{"delta": d, "regel": r, "mehrertrag": _r(v / len(u))} for (d, r), v in summe.items()]


def gewaehltes_delta(delta_zeilen: list, regel: str) -> float:
    return max((z for z in delta_zeilen if z["regel"] == regel), key=lambda z: z["mehrertrag"])["delta"]


def teil_end_raster() -> dict:
    """1 000 Zufallsaufgaben: Grenzwerte (unendlich viele Daten) und endliche Daten (500 Beobachtungen, 100 Läufe je Aufgabe)."""
    delta_zeilen = teil_delta()
    best = {r: gewaehltes_delta(delta_zeilen, r) for r in C.REGELN_END}
    print(f"    gewählter Stoß: {best}", flush=True)
    u = rng.gleichverteilt(SEED_AUFGABEN, 0, 5 * RASTER_AUFGABEN).reshape(-1, 5)
    varianten = (("regression_standard", 0.0, "alle", "standard"), ("regression_vorsichtig", 0.0, "alle", "vorsichtig"),
                 ("stoss_fest", DELTA_STANDARD, "stoss", "standard"), ("stoss_abgestimmt", best["standard"], "stoss", "standard"))
    endlich = {name: {"verlust": [], "mehrertrag": []} for name, *_ in varianten}
    grenz = {"standard": [], "vorsichtig": [], "nie": [], "steigung": []}
    for i, zeile in enumerate(u):
        par = _aufgabe(zeile)
        achse, steig = E.grenzgerade(par["kappa"], par["ss"], par["se"], par["p0"])
        streuung = np.sqrt(E.preisvarianz(par["kappa"], par["ss"], par["se"]))
        grenz["steigung"].append(steig)
        grenz["standard"].append(float(E.verlust(E.preisregel_standard(achse, steig))))
        grenz["vorsichtig"].append(float(E.verlust(E.preisregel_vorsichtig(achse, steig, par["p0"], streuung))))
        grenz["nie"].append(float(E.verlust(par["p0"])))
        zug = E.ziehe(SEED_AUFGABEN * 1000 + i, RASTER_LAEUFE, RASTER_N)
        for name, delta, auswertung, regel in varianten:
            preis = _versuch(zug, par, delta, auswertung, regel)
            endlich[name]["verlust"].append(float(E.verlust(preis).mean()))
            endlich[name]["mehrertrag"].append(_mehrertrag(preis, par["p0"], delta))
    nie = np.array(grenz["nie"])
    erg = {"delta": delta_zeilen, "delta_gewaehlt": best,
           "falsches_vorzeichen": _r(100 * np.mean(np.array(grenz["steigung"]) >= 0)), "grenzwert": [], "endlich": []}
    for name in ("standard", "vorsichtig", "nie"):
        v = np.array(grenz[name])
        erg["grenzwert"].append({"regel": name, "median": _r(np.median(v)), "ueber5": _r(100 * np.mean(v > 5)), "ueber20": _r(100 * np.mean(v > 20))})
    for name, delta, *_ in varianten:
        v = np.array(endlich[name]["verlust"])
        m = np.array(endlich[name]["mehrertrag"])
        erg["endlich"].append({"name": name, "delta": delta, "median": _r(np.median(v)), "ueber5": _r(100 * np.mean(v > 5)), "ueber20": _r(100 * np.mean(v > 20)),
                               "im_minus": _r(100 * np.mean(m < -1e-9)), "mehrertrag_mittel": _r(m.mean())})
    erg["endlich"].append({"name": "nie", "delta": 0.0, "median": _r(np.median(nie)), "ueber5": _r(100 * np.mean(nie > 5)),
                           "ueber20": _r(100 * np.mean(nie > 20)), "im_minus": 0.0, "mehrertrag_mittel": 0.0})
    return erg


TEILE = {"basis": teil_basis, "seeds": teil_seeds, "start": teil_start, "bestand": teil_bestand, "einpreis": teil_einpreis,
         "bestand_seeds": teil_bestand_seeds, "parameter": teil_parameter, "ecken": teil_ecken, "zufall": teil_zufall, "abstimmen": teil_abstimmen, "zwang": teil_zwang,
         "hilfen": teil_hilfen, "menge": teil_menge, "end_raster": teil_end_raster}

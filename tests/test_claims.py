"""Jede Messzahl der README, aus der README gelesen und gegen die richtig gerundete Zahl gehalten; dazu die Sätze, die README und App teilen.

Eingefrorene Messreihen (`prl_tabellen.json`) werden hier ausgewertet; billige Messreihen und Stichproben der teuren werden neu gerechnet (mit
Spielraum, weil Plattformen in der letzten Stelle verschieden runden und einzelne Läufe dann anders verlaufen können). Die Datei speichert sechs
Nachkommastellen, jede gedruckte Zahl wird daraus nur einmal gerundet."""

import re
from pathlib import Path

import numpy as np
import pytest

import prl_constants as C
import prl_endogen as E
import prl_evaluation as ev
import prl_politik as P
import prl_raster as R
from prl_lernen import Fall, lernlauf
from prl_texte import ANNAHMEN_MARKDOWN
from readme_zahlen import lies, passt, passt_fest, tabelle, zahl

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")

AUFLOESUNG = 5e-7                # möglicher Rundungsfehler der Datei (sechs gespeicherte Nachkommastellen)


def drin(*stuecke):
    for stueck in stuecke:
        assert stueck in README, f"nicht in der README: {stueck}"


def fest(wert, gedruckt, ort):
    passt_fest(wert, gedruckt, ort, AUFLOESUNG)


def prozente(zellen):
    """Tabellenzellen „12,3 %“ ohne das Prozentzeichen."""
    assert all(c.endswith(" %") for c in zellen), zellen
    return [c[:-2] for c in zellen]


def reihe(werte, gedruckt, ort):
    assert len(werte) == len(gedruckt), (ort, werte, gedruckt)
    for i, (wert, text) in enumerate(zip(werte, gedruckt)):
        fest(wert, text, f"{ort} {i}")


def zeilen_nach_name(anfang):
    return {z[0]: z[1:] for z in tabelle(anfang)}


def kopfzeile(anfang):
    """Spaltenüberschriften (ohne die erste) der ersten Tabelle nach `anfang`."""
    zeile = next(z for z in README.split(anfang, 1)[1].splitlines() if z.startswith("|"))
    return [c.strip() for c in zeile.strip().strip("|").split("|")][1:]


def test_annahmen_stehen_wortgleich_in_app_und_readme():
    assert ANNAHMEN_MARKDOWN.strip() in README
    assert "st.markdown(ANNAHMEN_MARKDOWN)" in APP


def test_modellangaben():
    assert C.PERIODEN == 20 and C.LAM == 0.8 and (C.ALPHA, C.BETA) == (3.0, 1.0)
    assert C.PREISE.size == 46 and (C.PREISE[0], C.PREISE[-1]) == (0.5, 5.0)
    assert C.START_INDEX_MAX - C.START_INDEX_MIN + 1 == 28 and (round(C.PREISE[C.START_INDEX_MIN], 1), round(C.PREISE[C.START_INDEX_MAX], 1)) == (1.4, 4.1)
    assert (C.PRIOR_A, C.PRIOR_B, C.PRIOR_SD, C.A_MIN, C.A_MAX, C.B_MIN, C.B_MAX) == (0.0, 0.5, 10.0, -5.0, 12.0, 0.05, 6.0)
    assert (C.LAEUFE, C.ABFAHRTEN, C.ABFAHRTEN_LANG, C.LIVE_LAEUFE, C.DEFAULT_NSTART) == (500, 400, 1600, 100, 2)
    assert (R.LAEUFE_ABSTIMMEN, R.RASTER_ABSTIMM_AUFGABEN, R.RASTER_AUFGABEN, R.RASTER_N, R.RASTER_LAEUFE, R.RASTER_HORIZONT) == (200, 300, 1000, 500, 100, 5000)
    assert len({R.SEED, R.SEED_ABSTIMMEN, *R.SEEDS_ZUSATZ}) == 4 and R.SEED_DELTA != R.SEED_AUFGABEN       # Abstimmen und Messen getrennt
    assert C.END_RAUSCHEN == 0.1 and C.END_PREISGRENZEN == (0.5, 1.5)


# --- Kurzfassung ----------------------------------------------------------------------------------------------------------------------------------

def test_kurzfassung_ohne_grenze(tabellen):
    s, a = tabellen["seeds"], tabellen["basis"]["anteil"]
    assert len(s) == 6 and {r["schema"] for r in s} == set(C.SCHEMATA) and {r["seed"] for r in s} == {R.SEED, *R.SEEDS_ZUSATZ}
    u1, u5, regret = ([r[k] for r in s] for k in ("u1", "u5", "regret"))
    g = lies("liegen am Ende {} bis {} % der Läufe (drei Zufalls-Seeds, zwei Startschemata) mehr als 1 % unter dem Erlös beim besten Preis, {} bis {} % mehr als 5 %.")
    reihe([min(u1), max(u1), min(u5), max(u5)], g, "Kurz Seeds")
    seed, lang, kurz = lies("Nach 1 600 Abfahrten sind es mit Zufalls-Seed {} fast ebenso viele ({} gegen {} %).")
    assert int(seed.replace(" ", "")) == R.SEED
    reihe([a["1600"][0], a["400"][0]], [lang, kurz], "Kurz 1600")
    reihe([min(regret), max(regret)], lies("Regret {} bis {} %. Mit 20 statt 2"), "Kurz Regret")
    fest(tabellen["start"][-1]["u1"], lies("Mit 20 statt 2 Startabfahrten bleiben {} % über 1 %")[0], "Kurz 20 Startabfahrten")
    assert tabellen["start"][-1]["nstart"] == 20


def test_kurzfassung_bestand(tabellen):
    tab, ein = tabellen["bestand"], tabellen["einpreis"]
    u1 = [r["anteil"]["400"][0] for r in ein.values()]
    u5 = [ein[str(c)]["anteil"]["400"][1] for c in range(1, 9)]
    fest(max(tab[str(c)]["anteil"]["400"][0] for c in range(1, 11)), lies("Bei 1 bis 10 Slots liegen nach 400 Abfahrten höchstens {} % der Läufe")[0], "Kurz knapp")
    fest(tab["10"]["anteil"]["100"][0], lies("Nach 100 Abfahrten sind es bei 10 Slots noch {} %")[0], "Kurz 10 Slots")
    g = lies("Über 1 % bleiben {} bis {} % der Läufe (C = 1 bis 20), über 5 % aber bei C = 1 bis 8 nur {} bis {} % statt {} % ohne Grenze")
    reihe([min(u1), max(u1), min(u5), max(u5), tab["20"]["anteil"]["400"][1]], g, "Kurz ein Preis")


def test_kurzfassung_experimentieren(tabellen):
    w = {(r["c"], r["kappa"]): r for r in tabellen["zwang"]}
    kappa, vorher, nachher, std, spart = lies("gewählten Stärke κ = {} sinkt das Regret von {} auf {} % und kein Lauf liegt mehr über 5 %; die Standardstärke κ = {} spart nur {} Punkte")
    assert zahl(kappa) == R.abgestimmt(tabellen["abstimmen"])[20] == 0.5 and zahl(std) == C.KAPPA_STANDARD
    reihe([w[20, 0.0]["regret"], w[20, 0.5]["regret"]], [vorher, nachher], "Kurz Regret Experimentieren")
    fest(w[20, 1.0]["spart"], spart, "Kurz spart")
    assert w[20, 0.5]["u5"] == 0.0 and w[20, 2.0]["spart"] < 0
    assert zahl(lies("Bei 5 Slots kostet Experimentieren ab κ = {}.")[0]) == 0.15


# --- 1 ohne Bestandsgrenze -------------------------------------------------------------------------------------------------------------------------

def test_mehr_daten(tabellen):
    basis = tabellen["basis"]
    a = basis["anteil"]
    z = zeilen_nach_name("### 1. Ohne Bestandsgrenze")
    marken = ("20", "100", "400", "1600")
    reihe([a[k][0] for k in marken], prozente(z["über 1 %"]), "Mehr Daten über 1")
    reihe([a[k][1] for k in marken], prozente(z["über 5 %"]), "Mehr Daten über 5")
    fest(basis["unveraendert_400_1600"], lies("in {} % der Läufe derselbe")[0], "unverändert")
    assert a["1600"][0] >= 0.75 * a["100"][0]                              # vorab festgelegt für „bleibt hängen“


def test_laengere_startphase(tabellen):
    s = tabellen["start"]
    z = zeilen_nach_name("Läufe derselbe.")
    assert [int(c) for c in kopfzeile("Läufe derselbe.")] == [r["nstart"] for r in s]
    reihe([r["u1"] for r in s], prozente(z["über 1 %"]), "Start über 1")
    reihe([r["u5"] for r in s], prozente(z["über 5 %"]), "Start über 5")
    reihe([r["regret"] for r in s], prozente(z["Regret"]), "Start Regret")
    assert s[-1]["u1"] < 0.5 * s[0]["u1"]                                  # vorab festgelegt: dann steht der Startumfang bei jeder Häufigkeit


def test_zufallsnachfragen(tabellen):
    werte = {(r["c"], r["klasse"]): r for r in tabellen["zufall"]}
    frei = werte[20, "tabelle"]
    u1, u5, mittel, median = lies("je ein Lauf, 300 Abfahrten): {} % über 1 %, {} % über 5 %; Regret im Mittel {} %, im Median {} %.")
    reihe([frei["u1"], frei["u5"]], [u1, u5], "Zufall Anteile")
    reihe([frei["regret"], frei["regret_median"]], [mittel, median], "Zufall Regret")
    reihe([werte[3, "tabelle"]["u1"], werte[7, "tabelle"]["u1"]], lies("Preistabelle bei C = 3 und 7 {} und {} % über 1 %"), "Zufall Tabelle")
    g = lies("ein Preis je Abfahrt {} und {} % ({} und {} % über 5 %), ohne Grenze {} % ({} %).")
    reihe([werte[3, "einpreis"]["u1"], werte[7, "einpreis"]["u1"], werte[3, "einpreis"]["u5"], werte[7, "einpreis"]["u5"], frei["u1"], frei["u5"]], g,
          "Zufall ein Preis")


# --- 2 Bestand ----------------------------------------------------------------------------------------------------------------------------------------

def test_bestandstabelle(tabellen):
    tab, ein = tabellen["bestand"], tabellen["einpreis"]
    cs = ("1", "2", "5", "8", "10", "11", "12", "14", "16", "20")
    z = zeilen_nach_name("### 2. Knapper Bestand")
    assert kopfzeile("### 2. Knapper Bestand") == list(cs)
    reihe([tab[c]["anteil"]["400"][0] for c in cs], prozente(z["Tabelle: über 1 %"]), "Tabelle über 1")
    reihe([tab[c]["regret"] for c in cs], prozente(z["Tabelle: Regret"]), "Tabelle Regret")
    reihe([ein[c]["anteil"]["400"][0] for c in cs], prozente(z["ein Preis: über 1 %"]), "ein Preis über 1")
    reihe([ein[c]["anteil"]["400"][1] for c in cs], prozente(z["ein Preis: über 5 %"]), "ein Preis über 5")
    knapp = [tab[str(c)]["anteil"]["400"][0] for c in range(1, 11)]
    assert max(knapp) <= 2.0 and tab["11"]["anteil"]["400"][0] > 2.0           # vorab festgelegt: „fast nie“ nur bis 2 % (Basisfall: bis 10 Slots)
    assert tab["1"]["anteil"]["400"][0] == max(knapp)


def test_buchungen_abstand_und_preisspanne(tabellen):
    tab, ein = tabellen["bestand"], tabellen["einpreis"]
    preis, buchungen = lies("Beim besten Preis des Rasters ({}) würden ohne Grenze im Mittel {} Slots je Abfahrt gebucht.")
    passt(ev.optimum(Fall())["preis"], preis, "bester Preis")
    passt(R.buchungen_ohne_grenze(), buchungen, "Buchungen ohne Grenze")
    abstand = {int(c): r["abstand"] for c, r in ein.items()}
    assert max(abstand, key=abstand.get) == 2
    fest(abstand[2], lies("bei 2 Slots am meisten ({} %)")[0], "Abstand bei 2 Slots")
    fest(tab["5"]["spanne"], lies("im Mittel um {} Preiseinheiten, ohne Grenze gar nicht")[0], "Preisspanne")
    assert tab["20"]["spanne"] == 0.0


def test_andere_nachfragen(tabellen):
    p = {(r["alpha"], r["c"]): r for r in tabellen["parameter"]}
    b2, a, b, c, d = lies("Bei α = 2 ({} Buchungen) sind es bei 5 / 8 / 10 / 12 Slots {} / {} / {} / {} % über 1 %")
    fest(p[2.0, 5]["buchungen_ohne_grenze"], b2, "Buchungen α 2")
    reihe([p[2.0, x]["u1"] for x in (5, 8, 10, 12)], [a, b, c, d], "α 2")
    b4, a, b, c, d, e = lies("bei α = 4 ({} Buchungen) bei 5 / 8 / 10 / 12 / 14 Slots {} / {} / {} / {} / {} %.")
    fest(p[4.0, 5]["buchungen_ohne_grenze"], b4, "Buchungen α 4")
    reihe([p[4.0, x]["u1"] for x in (5, 8, 10, 12, 14)], [a, b, c, d, e], "α 4")
    fest(max(r["u1"] for r in tabellen["bestand_seeds"]), lies("(9002, 9003; C = 1, 2, 5, 8, 10): höchstens {} % über 1 %")[0], "andere Seeds")
    assert {r["c"] for r in tabellen["bestand_seeds"]} == set(R.BESTAND_ZUSATZ_C) and {r["seed"] for r in tabellen["bestand_seeds"]} == set(R.SEEDS_ZUSATZ)
    # „höchstens 2 %, solange C nicht über den Buchungen ohne Grenze liegt“: alle gemessenen Zellen
    hoechstens = zahl(lies("bleiben es höchstens {} %, solange C nicht über diesen Buchungen liegt")[0])
    for r in tabellen["parameter"]:
        if r["c"] <= r["buchungen_ohne_grenze"]:
            assert r["u1"] <= hoechstens, r
    for c in range(1, int(R.buchungen_ohne_grenze()) + 1):
        assert tabellen["bestand"][str(c)]["anteil"]["400"][0] <= hoechstens


def test_flachere_nachfrage(tabellen):
    w = {(r["alpha"], r["c"], r["seed"]): r for r in tabellen["ecken"]}
    assert len(w) == len(R.ECKEN) * len(R.ECKEN_SEEDS) and {r["beta"] for r in tabellen["ecken"]} == {0.75}
    assert all(r["c"] <= r["buchungen_ohne_grenze"] for r in tabellen["ecken"])
    g = lies("Bei α = 4 ({} Buchungen) sind es bei 8 Slots {} und {} %, bei 10 Slots aber {} und {} % über 1 %; bei α = 2 ({} Buchungen) "
             "bei 1 Slot {} und {} %, bei 2 Slots {} und {} %.")
    fest(w[4.0, 8, 9001]["buchungen_ohne_grenze"], g[0], "Buchungen flach α 4")
    fest(w[2.0, 1, 9001]["buchungen_ohne_grenze"], g[5], "Buchungen flach α 2")
    reihe([w[4.0, c, s]["u1"] for c in (8, 10) for s in R.ECKEN_SEEDS], g[1:5], "flach α 4")
    reihe([w[2.0, c, s]["u1"] for c in (1, 2) for s in R.ECKEN_SEEDS], g[6:], "flach α 2")
    assert min(w[4.0, 10, s]["u1"] for s in R.ECKEN_SEEDS) > 2.0 and min(w[2.0, 1, s]["u1"] for s in R.ECKEN_SEEDS) > 2.0


def test_flachere_nachfrage_neu_gerechnet(tabellen):
    alt = next(r for r in tabellen["ecken"] if (r["alpha"], r["c"], r["seed"]) == (4.0, 10, R.SEED))
    e = lernlauf(Fall(slots=10, alpha=4.0, beta=0.75), R.SEED, C.LAEUFE)
    assert e.anteil(400, 1) == pytest.approx(alt["u1"], abs=2.0) and e.anteil(400, 5) == pytest.approx(alt["u5"], abs=1.0)


def test_befunde_und_korrekturen(tabellen):
    """Der Abschnitt „Befunde und Korrekturen“: jede Zahl aus den Messreihen."""
    block = " ".join(README.split("## Befunde und Korrekturen\n")[1].split("## Verifikation")[0].split())
    a, start = tabellen["basis"]["anteil"], tabellen["start"]
    zwang = {(r["c"], r["kappa"]): r for r in tabellen["zwang"]}
    frei = next(r for r in tabellen["zufall"] if r["c"] == 20 and r["klasse"] == "tabelle")
    ein = tabellen["einpreis"]
    endlich = {e["name"]: e for e in tabellen["end_raster"]["endlich"]}
    grenz = {g["regel"]: g for g in tabellen["end_raster"]["grenzwert"]}
    u1 = [r["anteil"]["400"][0] for r in ein.values()]
    u5 = [ein[str(c)]["anteil"]["400"][1] for c in range(1, 9)]
    regret = [ein[str(c)]["regret"] for c in range(1, 9)]
    ecke = {r["seed"]: r["u1"] for r in tabellen["ecken"] if (r["alpha"], r["c"]) == (4.0, 10)}

    g = lies("liegen nach 100 Abfahrten {} % der Läufe mehr als 1 % unter dem Erlös beim besten Preis, nach 1 600 Abfahrten noch {} %.", block)
    reihe([a["100"][0], a["1600"][0]], g, "Korrektur mehr Daten")
    fest(start[-1]["u1"], lies("mit 20 Startabfahrten sind es nach 400 Abfahrten {} %.", block)[0], "Korrektur Start")
    mittel, median = lies("Das Regret ist ohne Grenze im Mittel {} %; auf 600 Zufallsnachfragen (300 Abfahrten) im Median {} %.", block)
    reihe([zwang[20, 0.0]["regret"], frei["regret_median"]], [mittel, median], "Korrektur Regret")
    lo, hi, lo5, hi5, rlo, rhi, ohne = lies("über 1 % {} bis {} % der Läufe (über 5 % bei C = 1 bis 8 nur {} bis {} %; Regret dort {} bis {} statt {} %).", block)
    reihe([min(u1), max(u1), min(u5), max(u5)], [lo, hi, lo5, hi5], "Korrektur Bestand")
    reihe([min(regret), max(regret), tabellen["bestand"]["20"]["regret"]], [rlo, rhi, ohne], "Korrektur Bestand Regret")
    assert max(u5) < 0.5 * tabellen["bestand"]["20"]["anteil"]["400"][1] and max(regret) < tabellen["bestand"]["20"]["regret"]
    reihe([ecke[9001], ecke[9002]], lies("bei α = 4 und 10 Slots {} und {} % über 1 %.", block), "Korrektur flach")
    fest(-zwang[20, 2.0]["spart"], lies("kostet κ = 2 gegenüber gierig {} Punkte Regret", block)[0], "Korrektur κ 2")
    fest(zwang[20, 0.5]["besser"], lies("haben nur {} % der Läufe weniger Regret als gierig.", block)[0], "Korrektur besser")
    fest_med, nie_med, fest_5, nie_5, minus = lies("bei ±0,05 mit {} % etwa gleichauf mit „Preis nie ändern“ ({} %), wenn auch weniger Aufgaben über 5 % liegen "
                                                   "({} gegen {} %); in {} % der Aufgaben", block)
    reihe([endlich["stoss_fest"]["median"], endlich["nie"]["median"]], [fest_med, nie_med], "Korrektur Stoß Median")
    reihe([endlich["stoss_fest"]["ueber5"], endlich["nie"]["ueber5"], endlich["stoss_fest"]["im_minus"]], [fest_5, nie_5, minus], "Korrektur Stoß Anteile")
    fest(endlich["stoss_abgestimmt"]["median"], lies("±0,15 liegt beim Median klar darunter ({} %)", block)[0], "Korrektur abgestimmt")
    fest(endlich["stoss_abgestimmt"]["im_minus"], lies("auch dann sind es {} % der Aufgaben im Minus", block)[0], "Korrektur abgestimmt Minus")
    v_med, n_med, v5, n5, v20, n20 = lies("liegt der Median-Verlust bei {} % (nie ändern {} %), über 5 % Verlust aber {} gegen {} % der Aufgaben und über 20 % {} gegen {} %.", block)
    reihe([grenz["vorsichtig"]["median"], grenz["nie"]["median"]], [v_med, n_med], "Korrektur vorsichtig Median")
    reihe([grenz["vorsichtig"]["ueber5"], grenz["nie"]["ueber5"], grenz["vorsichtig"]["ueber20"], grenz["nie"]["ueber20"]], [v5, n5, v20, n20],
          "Korrektur vorsichtig Anteile")


def test_signal_mitgemessen(tabellen):
    w = {r["n"]: r for r in tabellen["hilfen"]}
    a, b, c = lies("verliert bei 0,9 hier nur {} / {} / {} %")
    reihe([w[n]["signal_0.9_vorsichtig"] for n in (200, 1000, 5000)], [a, b, c], "vorsichtig bei 0,9")
    fest(w[1000]["signal_0.9_vorsichtig_preis"], lies("(Preis {}) zufällig nahe am besten Preis 1")[0], "vorsichtiger Preis")
    # ohne die Obergrenze wäre der Standardpreis 1,8; die vorsichtige Grenze ist alter Preis plus zwei Standardabweichungen
    zug = E.ziehe(R.SEED_HILFEN, 1000, 1000)
    p, d, s, _ = E.daten(zug, 1.0, 0.2, 0.05, 0.8)
    messung = s + 0.2 * (1.0 / 0.9 - 1.0) ** 0.5 * R.rng.normal(R.rng.lauf_seeds(R.SEED_HILFEN + 1, 1000), 0, 1000)
    achse, steig = E.mit_kontrolle(p, d, messung)
    passt(float(np.median(achse / (-2 * steig))), lies("(ohne diese Obergrenze wäre er {})")[0], "ohne Obergrenze")
    assert s.var() / messung.var() == pytest.approx(0.9, abs=0.005)                 # Zuverlässigkeit = Var(Signal) / Var(Messung)
    assert 0.8 + 2 * E.preisvarianz(1.0, 0.2, 0.05) ** 0.5 == pytest.approx(w[1000]["signal_0.9_vorsichtig_preis"], abs=0.01)
    assert "Var(Signal) / Var(Messung)" in README and "Var(Signal) / Var(Messung)" in APP


def test_experimentierregel_der_literatur_ist_nicht_nachgebaut():
    satz = "Diese Regel ist hier nicht nachgebaut: Die Demo verschiebt jede Abfahrt die ganze Regel abwechselnd um ±κ·s^(−1/4); die gemessenen Kosten gelten für diese Verschiebung."
    assert satz in README and satz in APP
    kleine_aenderung = "Diese Änderung ist hier nicht nachgebaut; die App zeigt die gierige Regel und eine eigene Verschiebung (Experiment 3)."
    assert kleine_aenderung in README and kleine_aenderung in APP


# --- 3 Experimentieren ------------------------------------------------------------------------------------------------------------------------------

def test_experimentieren(tabellen):
    w = {(r["c"], r["kappa"]): r for r in tabellen["zwang"]}
    ks = C.KAPPAS
    z = zeilen_nach_name("### 3. Erzwungenes Experimentieren")
    assert [zahl(c) for c in kopfzeile("### 3. Erzwungenes Experimentieren")] == list(ks)
    for i, (k, text) in enumerate(zip(ks, prozente(z["20 Slots: Regret"]))):
        fest(w[20, k]["regret"], text, f"20 Slots κ {i}")
    reihe([w[20, k]["u5"] for k in ks], prozente(z["20 Slots: über 5 %"]), "20 Slots über 5")
    for k, text in zip(ks, prozente(z["5 Slots: Regret"])):
        fest(w[5, k]["regret"], text, f"5 Slots κ {k:g}".replace(".", ","))
    a, a_se, b, b_se, c = lies("κ = 0,5 spart {} Punkte (Standardfehler {}), κ = 1 spart {} ({}, also nur knapp mehr als zwei Standardfehler), κ = 2 kostet {}.")
    reihe([w[20, 0.5]["spart"], w[20, 0.5]["spart_se"], w[20, 1.0]["spart"], w[20, 1.0]["spart_se"], -w[20, 2.0]["spart"]], [a, a_se, b, b_se, c], "gespart")
    fest(w[20, 0.5]["besser"], lies("Auch mit κ = 0,5 haben nur {} % der Läufe ein kleineres Regret als gierig")[0], "besser")
    k5 = w[5, 0.1]
    mit, ohne, diff, se, besser = lies("Regret {} gegen {} %, Differenz −{} Punkte (Ersparnis gegenüber gierig, negativ: κ = 0,1 hat das etwas höhere Regret), Standardfehler {}, also knapp unter zwei Standardfehlern; {} % der Läufe haben weniger Regret")
    reihe([k5["regret"], w[5, 0.0]["regret"]], [mit, ohne], "5 Slots κ 0,1")
    assert k5["spart"] < 0
    reihe([-k5["spart"], k5["spart_se"]], [diff, se], "5 Slots Differenz")
    fest(k5["besser"], besser, "5 Slots besser")
    # vorab festgelegt: „spart“ oder „kostet“ erst ab mehr als zwei Standardfehlern
    assert w[20, 0.5]["spart"] > 2 * w[20, 0.5]["spart_se"] and w[20, 1.0]["spart"] > 2 * w[20, 1.0]["spart_se"]
    assert w[20, 1.0]["spart"] < 3 * w[20, 1.0]["spart_se"]                       # „nur knapp“
    assert -w[20, 2.0]["spart"] > 2 * w[20, 2.0]["spart_se"]
    assert 1.8 * k5["spart_se"] < abs(k5["spart"]) <= 2 * k5["spart_se"]          # „knapp“ nicht belastbar
    abstimm = {(r["c"], r["kappa"]): r["regret"] for r in tabellen["abstimmen"]}
    assert abstimm[5, 0.0] < abstimm[5, 0.1] and abstimm[20, 0.0] > abstimm[20, 0.5]      # „rein gierig lag davor“ nur bei 5 Slots
    drin("κ = 0,1 als beste Stärke über null gewählt (rein gierig lag auch dort noch davor")
    assert zahl(lies("Ab κ = {} kostet das Experimentieren.")[0]) == 0.15
    for k in (0.15, 0.25, 0.5, 1.0, 2.0):
        assert -w[5, k]["spart"] > 2 * w[5, k]["spart_se"], k
    assert w[20, 0.5]["u5"] == 0.0


def test_grenzfall_experimentieren_neu_gerechnet():
    """5 Slots, κ = 0,5: 0,585472, knapp über der Rundungsgrenze. Neu gerechnet als Band (einzelne Läufe können je Plattform anders verlaufen)."""
    e = lernlauf(Fall(slots=5, kappa=0.5), R.SEED, C.LAEUFE)
    assert float(e.regret.mean()) == pytest.approx(0.585472, abs=0.02)


def test_abgestimmte_staerke_und_preset(tabellen):
    best = R.abgestimmt(tabellen["abstimmen"])
    assert best == {5: 0.1, 20: 0.5}
    assert C.PRESETS["Experimentieren"]["kappa"] == best[20]
    assert "κ = 0,5 (auf getrennten Läufen gewählt)" in C.PRESET_HELP["Experimentieren"]
    drin("auf den getrennten Läufen κ = 0,1 als beste Stärke", "gewählten Stärke κ = 0,5")


def test_verschiebung_bei_kleiner_staerke_endet_nach_16_abfahrten():
    benutzt = [s for s in range(1, C.ABFAHRTEN + 1) if P.experimentier_versatz(s, 0.1) != 0]
    assert benutzt == list(range(1, 17))
    drin("nur bis zur 16. Abfahrt")
    assert "ab der 17. Abfahrt null" in APP


# --- 4 Endogenität -----------------------------------------------------------------------------------------------------------------------------------

def test_grenzsteigung_und_verlust_je_kopplung():
    z = zeilen_nach_name("### 4. Endogenität")
    ks = [zahl(c) for c in kopfzeile("### 4. Endogenität")]
    assert ks == [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5]
    for k, text in zip(ks, z["Steigung (wahr −1)"]):
        steigung = E.grenzsteigung(k, 0.2, 0.05)
        assert text[0] in "+−" and (text[0] == "+") == (steigung > 0)
        passt(abs(steigung), text[1:], "Steigung")
    for k, text in zip(ks, prozente(z["Verlust bei alten Preisen um 1"])):
        passt(float(E.verlust(E.preisregel_standard(*E.grenzgerade(k, 0.2, 0.05, 1.0)))), text, "Verlust je κ")
    passt(E.mehr_der_alten_regel(1.0, 0.2, 0.05, 1.0), lies("erlöst bei κ = 1 (Mittelpreis 1) {} % **mehr**")[0], "alte Regel")
    assert zahl(lies("Die {} % folgen aus der gewählten Obergrenze 1,5.")[0]) == 25


def test_mehr_daten_helfen_nicht(tabellen):
    neu = R.teil_menge()
    for alt, n in zip(tabellen["menge"], neu):
        assert n["standard"] == pytest.approx(alt["standard"], abs=0.05) and n["vorsichtig"] == pytest.approx(alt["vorsichtig"], abs=0.05)
    w = {(r["kappa"], r["n"]): r for r in tabellen["menge"]}
    von, n_klein, auf, n_gross = lies("Ohne Kopplung fällt der Median-Verlust der Standardregel von {} % ({} Beobachtungen) auf {} % ({})")
    assert (zahl(n_klein), zahl(n_gross)) == (50, 10000)
    reihe([w[0.0, 50]["standard"], w[0.0, 10000]["standard"]], [von, auf], "mehr Daten")
    mit_kopplung = zahl(lies("mit κ = 1 bleibt er bei {} %.")[0])
    assert all(w[1.0, n]["standard"] == pytest.approx(mit_kopplung) for n in (50, 200, 1000, 10000))
    fest(w[0.0, 1000]["vorsichtig"], lies("ohne Kopplung bei {} % stehen")[0], "vorsichtig ohne Kopplung")


def test_was_hilft(tabellen):
    neu = {r["n"]: r for r in R.teil_hilfen()}
    w = {r["n"]: r for r in tabellen["hilfen"]}
    for n, r in w.items():
        for k, v in r.items():
            assert neu[n][k] == pytest.approx(v, abs=0.03), (n, k)
    z = zeilen_nach_name("Median-Verlust bei 200 / 1 000 / 5 000 Beobachtungen):")
    zeilen = (("nur Regression", "–", "regression"), ("Preis nie ändern", "–", "nie_aendern"),
              ("geloster Preisstoß ±0,05, nur diese Variation auswerten", "0,25 %", "stoss_0.05"), ("Stoß ±0,1, ebenso", "1,00 %", "stoss_0.1"),
              ("Stoß ±0,1, gewöhnliche Regression", "1,00 %", "stoss_0.1_regression"), ("Signal mitgemessen, Zuverlässigkeit 0,9", "Messung", "signal_0.9"),
              ("Signal mitgemessen, Zuverlässigkeit 0,99", "Messung", "signal_0.99"))
    assert set(z) == {name for name, *_ in zeilen}
    for name, kosten, key in zeilen:
        assert z[name][0] == kosten
        reihe([w[n][key] for n in (200, 1000, 5000)], z[name][1].split(" / "), f"hilft {key}")
    assert E.stosskosten(0.05) == pytest.approx(0.25) and E.stosskosten(0.1) == pytest.approx(1.0)


def test_raster_der_zufallsaufgaben(tabellen):
    r = tabellen["end_raster"]
    endlich = {e["name"]: e for e in r["endlich"]}
    z = zeilen_nach_name("Median über die Aufgaben):")
    zeilen = (("Preis nie ändern", "nie"), ("Regression, Standardregel", "regression_standard"), ("Regression, vorsichtig", "regression_vorsichtig"),
              ("Preisstoß ±0,05", "stoss_fest"), ("Preisstoß ±0,15 (abgestimmt)", "stoss_abgestimmt"))
    assert set(z) == {name for name, _ in zeilen}
    for name, key in zeilen:
        e, zellen = endlich[key], z[name]
        fest(e["median"], prozente(zellen[:1])[0], f"Raster Median {key}")
        fest(e["ueber5"], prozente(zellen[1:2])[0], f"Raster über 5 {key}")
        if key == "nie":
            assert zellen[2] == "–"
        else:
            fest(e["im_minus"], prozente(zellen[2:])[0], f"Raster Minus {key}")
    assert r["delta_gewaehlt"]["standard"] == 0.15
    reihe([endlich["stoss_fest"]["median"], endlich["nie"]["median"]], lies("etwa gleichauf mit „nichts ändern“ ({} gegen {} %)"), "Raster Stoß")
    # der abgestimmte Stoß liegt klar unter „nie ändern“; der feste etwa gleichauf (weniger als ein Zehntelpunkt)
    assert endlich["stoss_abgestimmt"]["median"] < 0.5 * endlich["nie"]["median"]
    assert abs(endlich["stoss_fest"]["median"] - endlich["nie"]["median"]) < 0.1
    grenz = {g["regel"]: g for g in r["grenzwert"]}
    v, nie = grenz["vorsichtig"], grenz["nie"]
    g = lies("**Vorsichtig bei unendlich vielen Daten:** Median {} % gegen {} % bei „nie ändern“; über 5 %: {} gegen {} % der Aufgaben, über 20 %: {} gegen {} %.")
    reihe([v["median"], nie["median"]], g[:2], "Grenzwert Median")
    reihe([v["ueber5"], nie["ueber5"], v["ueber20"], nie["ueber20"]], g[2:], "Grenzwert Anteile")
    fest(r["falsches_vorzeichen"], lies("der 1 000 Aufgaben (erster Bereich) waren es {} %")[0], "falsches Vorzeichen")


def test_raster_neu_gerechnet(tabellen):
    neu = R.teil_end_raster()
    alt = tabellen["end_raster"]
    assert neu["delta_gewaehlt"] == alt["delta_gewaehlt"]
    assert neu["falsches_vorzeichen"] == pytest.approx(alt["falsches_vorzeichen"], abs=0.2)
    for a, n in zip(alt["endlich"], neu["endlich"]):
        assert n["median"] == pytest.approx(a["median"], abs=0.05) and n["ueber5"] == pytest.approx(a["ueber5"], abs=0.3)


def test_anteil_steigender_geraden():
    bereiche = (((0.05, 0.4), (0.01, 0.2)), ((0.05, 0.2), (0.01, 0.2)), ((0.05, 0.2), (0.05, 0.3)), ((0.02, 0.1), (0.05, 0.3)))
    zellen = tabelle("**Wie oft steigt die Gerade?**")
    assert len(zellen) == len(bereiche)
    for (ss, se), (signal, schwankung, anteil) in zip(bereiche, zellen):
        assert [zahl(x) for x in signal.split(" bis ")] == list(ss) and [zahl(x) for x in schwankung.split(" bis ")] == list(se)
        passt(E.anteil_steigend(ss, se), prozente([anteil])[0], "steigende Gerade")


def test_logit_gegenprobe():
    kappa, steigung, verlust = lies("Bei κ = {} ist die Steigung positiv (+{}), der Verlust {} %.")
    b05, v05, _ = E.logit_grenzfall(zahl(kappa))
    assert zahl(kappa) == 0.05
    passt(b05, steigung, "Logit Steigung")
    passt(v05, verlust, "Logit Verlust")
    b0, v0, _ = E.logit_grenzfall(0.0)
    assert v0 == pytest.approx(0.0, abs=0.01)
    ohne, wahr = lies("Ohne Kopplung ist sie −{} statt −{} (gedämpft)")
    passt(-b0, ohne, "Logit ohne Kopplung")
    assert zahl(wahr) == 2
    for k in (0.1, 0.25, 0.5, 1.0):
        b, v, _ = E.logit_grenzfall(k)
        assert b > 0 and v == pytest.approx(v05)
    assert "(0.0, 0.05, 0.1, 0.25, 0.5, 1.0)" in APP


def test_standardfehler_der_anteile():
    laeufe_klein, hoechstens_klein, laeufe, hoechstens = lies("bei {} Läufen bis {} Prozentpunkte Standardfehler, bei {} Läufen bis {}.")
    assert (zahl(laeufe_klein), zahl(laeufe)) == (C.LIVE_LAEUFE, C.LAEUFE)
    passt(ev.anteil_se(50.0, C.LIVE_LAEUFE), hoechstens_klein, "Standardfehler live")
    passt(ev.anteil_se(50.0, C.LAEUFE), hoechstens, "Standardfehler eingefroren")


# --- Stichproben der teuren Messreihen neu gerechnet ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("slots,klasse", [(20, "tabelle"), (5, "tabelle"), (1, "tabelle"), (5, "einpreis")])
def test_stichprobe_bestand(tabellen, slots, klasse):
    e = lernlauf(Fall(slots=slots, klasse=klasse), R.SEED, C.LAEUFE)
    alt = tabellen["bestand" if klasse == "tabelle" else "einpreis"][str(slots)]
    assert e.anteil(400, 1) == pytest.approx(alt["anteil"]["400"][0], abs=2.0)
    assert e.anteil(400, 5) == pytest.approx(alt["anteil"]["400"][1], abs=2.0)
    assert e.regret.mean() == pytest.approx(alt["regret"], abs=0.08)


def test_stichprobe_experimentieren(tabellen):
    alt = {(r["c"], r["kappa"]): r for r in tabellen["zwang"]}
    e0 = lernlauf(Fall(), R.SEED, C.LAEUFE)
    e = lernlauf(Fall(kappa=0.5), R.SEED, C.LAEUFE)
    neu = R.zwang_zeile(e, e0)
    assert neu["spart"] == pytest.approx(alt[20, 0.5]["spart"], abs=0.15) and neu["regret"] == pytest.approx(alt[20, 0.5]["regret"], abs=0.1)


def test_standardlauf_haengt_wie_beschrieben():
    """Der Zufalls-Seed der Voreinstellung zeigt einen Lauf, der ohne Grenze hängen bleibt; die Presets zeigen ihren Namen."""
    e = lernlauf(Fall(), C.DEFAULT_SEED, 1)
    assert e.verlust[400, 0] > C.SCHWELLE_1
    assert lernlauf(Fall(slots=5), C.DEFAULT_SEED, 1).verlust[400, 0] < C.SCHWELLE_1
    assert lernlauf(Fall(nstart=20), C.DEFAULT_SEED, 1).verlust[400, 0] < C.SCHWELLE_1


# --- Struktur der Texte -------------------------------------------------------------------------------------------------------------------------------

def test_testzahl_in_der_readme_ist_eingetragen():
    assert re.search(r"Zusammen \d+ Tests\.", README)


def test_repository_und_app_adresse():
    drin("github.com/sebastianhanisch-net/preis-lernen-demo", "https://sebastianhanisch-preis-lernen-demo.streamlit.app/")
    assert "github.com/sebastian-hanisch" not in README


def test_wahre_nachfrage_hat_den_beschriebenen_bestpreis():
    opt = ev.optimum(Fall())
    assert opt["preis"] == pytest.approx(2.6) and opt["buchungen_ohne_grenze"] == pytest.approx(9.58, abs=0.01)

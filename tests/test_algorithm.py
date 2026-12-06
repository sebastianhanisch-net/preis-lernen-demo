"""Jede Einheit des Kerns an einer Mini-Instanz (DEMO-PLAYBOOK §1b), dazu die Handbeispiele und die Zweig-Tests."""

import itertools
import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import prl_blockrng as rng
import prl_constants as C
import prl_endogen as E
import prl_lernen as L
import prl_politik as P
import prl_preis_dp as dp
import prl_schaetzer as S
from prl_rng import SplitMix64


# --- Zufall ---------------------------------------------------------------------------------------------------------------------------------

def test_blockfassung_liefert_denselben_bitstrom_wie_splitmix64():
    for seed in (0, 1, 9001, 2 ** 63 + 5):
        quelle = SplitMix64(seed)
        einzeln = [quelle.next_u64() for _ in range(20)]
        assert rng.ausgaben(seed, 0, 20).tolist() == einzeln
        assert rng.ausgaben(seed, 7, 5).tolist() == einzeln[7:12]
        quelle = SplitMix64(seed)
        assert rng.gleichverteilt(seed, 0, 20).tolist() == [quelle.random() for _ in range(20)]


def test_blockfassung_je_lauf_und_gleiche_seeds_fuer_jeden_stapel():
    seeds = rng.lauf_seeds(9001, 5)
    assert rng.lauf_seeds(9001, 500)[:5].tolist() == seeds.tolist()
    block = rng.gleichverteilt(seeds, 3, 4)
    for zeile, seed in zip(block, seeds):
        assert zeile.tolist() == rng.gleichverteilt(int(seed), 3, 4).tolist()


def test_blocknormal_stimmt_mit_der_klasse_bis_auf_rundung():
    quelle = SplitMix64(77)
    assert rng.normal(77, 0, 10) == pytest.approx([quelle.normal() for _ in range(10)], rel=1e-12)


# --- Preisraster, Kaufwahrscheinlichkeit, Schätzer -------------------------------------------------------------------------------------------

def test_preisraster_und_startstufen():
    assert C.PREISE.size == 46 and C.PREISE[0] == 0.5 and C.PREISE[-1] == 5.0
    assert C.PREISE[C.START_INDEX_MIN] == pytest.approx(1.4) and C.PREISE[C.START_INDEX_MAX] == pytest.approx(4.1)


def test_kaufwahrscheinlichkeit_bei_a_durch_b_ist_ein_halb():
    assert S.kaufwahrscheinlichkeit(3.0, 3.0, 1.0) == 0.5
    assert S.kaufwahrscheinlichkeit(1.5, 3.0, 2.0) == 0.5
    assert S.kaufwahrscheinlichkeit(2.0, 3.0, 1.0) == pytest.approx(1 / (1 + math.exp(-1)))


def test_ml_gradient_ist_am_ende_null(zaehlungen):
    n, s = zaehlungen
    a, b = S.schaetze(n, s, *S.startwert(1), genau=1e-12)
    g_a, g_b, *_ = S.gradient_und_information(n, s, a, b)
    assert abs(g_a[0]) < 1e-8 and abs(g_b[0]) < 1e-8


def test_ml_trifft_bei_zwei_preisen_die_geschlossene_logit_loesung(zaehlungen, monkeypatch):
    monkeypatch.setattr(C, "PRIOR_SD", 1e9)                       # ohne Strafe
    n, s = zaehlungen
    a, b = S.schaetze(n, s, *S.startwert(1), genau=1e-12)
    b_soll = (math.log(4) - math.log(3 / 7)) / 2.0
    assert b[0] == pytest.approx(b_soll, rel=1e-8)
    assert a[0] == pytest.approx(math.log(4) + 1.5 * b_soll, rel=1e-8)


def test_ml_ein_schritt_verbessert_den_zielwert(zaehlungen):
    n, s = zaehlungen
    a, b = S.startwert(1)
    a2, b2 = S.ml_schritt(n, s, a, b)
    assert S.zielwert(n, s, a2, b2)[0] > S.zielwert(n, s, a, b)[0]


@pytest.mark.parametrize("alle_gebucht", [True, False])
def test_ml_wenn_alle_oder_keine_gebucht_wurden(alle_gebucht):
    """Alle Anfragen gebucht oder keine: Ohne Strafe liefe die Schätzung davon. Mit Strafe und Klemmen bleibt sie im Kasten, und dort ist
    der Gradient null oder zeigt über den Rand hinaus (Bedingung des Maximums im Kasten)."""
    n = np.zeros((1, 46))
    n[0, 12] = n[0, 25] = 40
    s = n.copy() if alle_gebucht else np.zeros((1, 46))
    a, b = S.schaetze(n, s, *S.startwert(1), genau=1e-10, max_schritte=300)
    g_a, g_b, *_ = S.gradient_und_information(n, s, a, b)
    for wert, g, lo, hi in ((a[0], g_a[0], C.A_MIN, C.A_MAX), (b[0], g_b[0], C.B_MIN, C.B_MAX)):
        assert lo <= wert <= hi
        assert abs(g) < 1e-6 or (wert == lo and g < 0) or (wert == hi and g > 0)
    assert (S.kaufwahrscheinlichkeit(C.PREISE[25], a[0], b[0]) > 0.9) == alle_gebucht
    assert (S.kaufwahrscheinlichkeit(C.PREISE[12], a[0], b[0]) < 0.1) != alle_gebucht


def test_ml_klemme_wird_erreicht():
    """Buchungen steigen mit dem Preis: Das freie Maximum hätte b < 0, geschätzt wird die untere Klemme."""
    n = np.zeros((1, 46))
    n[0, 10] = n[0, 30] = 100
    s = np.zeros((1, 46))
    s[0, 10], s[0, 30] = 20, 70
    a, b = S.schaetze(n, s, *S.startwert(1), genau=1e-10)
    assert b[0] == C.B_MIN
    g_a, g_b, *_ = S.gradient_und_information(n, s, a, b)
    assert abs(g_a[0]) < 1e-6 and g_b[0] < 0


def test_ml_mit_nur_einem_beobachteten_preis_trifft_den_anteil_ungefaehr():
    n, s = np.zeros((1, 46)), np.zeros((1, 46))
    n[0, 20], s[0, 20] = 200, 120
    a, b = S.schaetze(n, s, *S.startwert(1))
    assert S.kaufwahrscheinlichkeit(C.PREISE[20], a[0], b[0]) == pytest.approx(0.6, abs=0.001)     # den Rest bestimmt die schwache Strafe


# --- Politiken --------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("slots", [1, 2, 5, 12, 19, 20, 25])
def test_tabelle_ueber_viele_laeufe_gleicht_dem_original(slots):
    """Dieselbe Rekursion wie prl_preis_dp.preis_dp (Kopie aus dynamischer-preis-demo): gleiche Preise je Zustand und gleicher Wert."""
    a, b = np.array([3.0, 2.2, 4.0]), np.array([1.0, 0.8, 1.7])
    q = P.verkaufswahrscheinlichkeit(a, b)
    wahl = P.tabelle(q, slots)
    werte = P.bewerte(wahl, q, slots)
    for r in range(3):
        v, t = dp.preis_dp(C.PREISE, q[r], slots, C.PERIODEN)
        assert werte[r] == pytest.approx(v[slots], rel=1e-12)
        for periode in range(C.PERIODEN):
            erreichbar = np.arange(1, slots + 1) >= max(1, slots - periode)           # höchstens `periode` Slots sind schon weg
            gleich = wahl[periode, r][erreichbar] == t[periode][erreichbar]
            assert gleich.all(), (slots, r, periode)


def test_ohne_bindende_grenze_ist_die_tabelle_ein_einziger_preis(wahr):
    """C = T: In allen erreichbaren Zuständen steht derselbe Preis, und zwar der beste Rasterpreis."""
    v, t = dp.preis_dp(C.PREISE, wahr[0], 20, 20)
    erreichbar = {int(t[periode, x - 1]) for periode in range(20) for x in range(1, 21) if x >= 20 - periode}
    assert len(erreichbar) == 1
    j = P.beste_regel(wahr, 20, "tabelle")
    assert j.ndim == 1 and j[0] == erreichbar.pop()
    assert P.bewerte(j, wahr, 20)[0] == pytest.approx(v[20], rel=1e-12)
    assert P.beste_regel(wahr, 20, "einpreis")[0] == j[0]
    assert len({int(x) for x in np.unique(dp.preis_dp(C.PREISE, wahr[0], 5, 20)[1])}) >= 5      # mit C = 5 mehrere Preise


def test_bester_preis_ohne_grenze_handbeispiel(wahr):
    """p* = 1 + exp(3 - p*) = 2,557; Erlös je Anfrage p* - 1; 9,7 Slots je Abfahrt."""
    lo, hi = 1.0, 5.0
    for _ in range(80):
        mitte = (lo + hi) / 2
        lo, hi = (mitte, hi) if 1 + math.exp(3 - mitte) > mitte else (lo, mitte)
    assert lo == pytest.approx(2.557, abs=5e-4)
    assert lo * S.kaufwahrscheinlichkeit(lo, 3, 1) == pytest.approx(lo - 1, abs=1e-10)
    j = P.beste_regel(wahr, 20, "tabelle")[0]
    assert abs(C.PREISE[j] - lo) <= 0.051
    assert 20 * wahr[0, j] == pytest.approx(9.7, abs=0.35)
    assert 20 * 0.8 * S.kaufwahrscheinlichkeit(lo, 3, 1) == pytest.approx(9.7, abs=0.05)


@pytest.mark.parametrize("slots,soll", [(2, 5.10), (5, 3.95), (10, 1.38)])
def test_ein_preis_liegt_unter_der_tabelle_handbeispiel(wahr, slots, soll):
    tab = P.bewerte(P.beste_regel(wahr, slots, "tabelle"), wahr, slots)[0]
    ein = P.bewerte(P.beste_regel(wahr, slots, "einpreis"), wahr, slots)[0]
    assert 100 * (1 - ein / tab) == pytest.approx(soll, abs=0.006)


def test_ein_preis_gegen_die_binomialsumme(wahr):
    for slots in (1, 4, 11, 20):
        werte = [C.PREISE[j] * sum(min(slots, k) * math.comb(20, k) * wahr[0, j] ** k * (1 - wahr[0, j]) ** (20 - k) for k in range(21)) for j in range(46)]
        j = P.ein_preis(wahr, slots)[0]
        assert j == int(np.argmax(werte))
        assert P.bewerte(np.array([j]), wahr, slots)[0] == pytest.approx(max(werte), rel=1e-12)


def test_unbekannte_klasse_ist_ein_fehler(wahr):
    with pytest.raises(ValueError):
        P.beste_regel(wahr, 5, "irgendwas")


def test_bewerte_dp_politik_ergibt_den_dp_wert_und_nie_mehr(wahr):
    for slots in (1, 5, 19):
        v = dp.preis_dp(C.PREISE, wahr[0], slots, 20)[0][slots]
        assert P.bewerte(P.tabelle(wahr, slots), wahr, slots)[0] == pytest.approx(v, rel=1e-12)
        for andere in (P.ein_preis(wahr, slots), P.verschiebe(P.tabelle(wahr, slots), 3), P.verschiebe(P.tabelle(wahr, slots), -3)):
            assert P.bewerte(andere, wahr, slots)[0] <= v + 1e-12


def test_preis_jetzt_liest_die_tabelle_nach_periode_und_freien_slots():
    wahl = np.arange(2 * 1 * 3).reshape(2, 1, 3)
    assert P.preis_jetzt(wahl, 1, np.array([2]))[0] == wahl[1, 0, 1]
    assert P.preis_jetzt(wahl, 0, np.array([0]))[0] == wahl[0, 0, 0]
    assert P.preis_jetzt(np.array([7, 8]), 5, np.array([1, 0])).tolist() == [7, 8]


# --- Experimentieren und Startpreise ---------------------------------------------------------------------------------------------------------

def test_experimentier_versatz_vorzeichen_und_groesse():
    assert all(P.experimentier_versatz(s, 0.0) == 0 for s in range(1, 30))          # kappa = 0 ändert nichts
    assert P.experimentier_versatz(1, 1.0) == 10 and P.experimentier_versatz(2, 1.0) == -8      # 1/0,1 und 2^-0,25/0,1 = 8,4
    assert P.experimentier_versatz(16, 1.0) == -5 and P.experimentier_versatz(81, 0.5) == 2     # 0,5/0,1; 0,5/3/0,1 = 1,67
    assert P.experimentier_versatz(16, 0.5) == -3                                   # genau 2,5 Stufen: aufwärts
    for s in range(1, 100):
        v = P.experimentier_versatz(s, 1.0)
        assert (v >= 0) == bool(s % 2)
    assert P.experimentier_versatz(401, 0.25) == 1 and P.experimentier_versatz(701, 0.25) == 0   # auf dem Raster verschwindet kleines kappa


def test_verschiebe_schneidet_am_rand_ab():
    assert P.verschiebe(np.array([0, 44, 45]), 3).tolist() == [3, 45, 45]
    assert P.verschiebe(np.array([0, 44, 45]), -3).tolist() == [0, 41, 42]
    regel = np.array([5, 6])
    assert P.verschiebe(regel, 0) is regel


def test_startpreise_liegen_in_den_stufen_9_bis_36():
    assert P.startpreise(np.array([0.0, 0.999999])).tolist() == [9, 36]
    assert set(P.startpreise(np.arange(28) / 28 + 1e-9).tolist()) == set(range(9, 37))
    erster = np.array([9, 20, 36], dtype=np.int16)
    for u in np.linspace(0, 0.999999, 80):
        zweiter = P.zweiter_startpreis(np.full(3, u), erster)
        assert (zweiter != erster).all() and (zweiter >= 9).all() and (zweiter <= 36).all()


# --- Abfahrt ----------------------------------------------------------------------------------------------------------------------------------

def test_nach_dem_ausverkauf_wird_nichts_mehr_beobachtet():
    """1 Slot, jede Periode eine Anfrage, jede bucht: eine Anfrage, eine Buchung, danach nichts."""
    u = np.zeros((1, 20))
    p_kauf = np.ones((1, 46))
    tag = L.abfahrt(np.array([10]), 1, u, u, p_kauf)
    assert tag["n"].sum() == 1 and tag["s"].sum() == 1 and tag["verkauft"][0] == 1


def test_nichtbuchungen_werden_gezaehlt_und_ohne_anfrage_nichts():
    p_kauf = np.zeros((1, 46))
    tag = L.abfahrt(np.array([10]), 3, np.zeros((1, 20)), np.zeros((1, 20)), p_kauf)
    assert tag["n"][0, 10] == 20 and tag["s"].sum() == 0
    leer = L.abfahrt(np.array([10]), 3, np.full((1, 20), 0.99), np.zeros((1, 20)), p_kauf)      # 0,99 >= lam: keine Anfrage
    assert leer["n"].sum() == 0 and leer["spanne"][0] == 0.0


def test_buchungen_hoechstens_slots_und_preisspanne_aus_der_tabelle(wahr):
    seeds = rng.lauf_seeds(5, 200)
    u = rng.gleichverteilt(seeds, 0, 40)
    for slots in (1, 5, 20):
        regel = np.repeat(P.tabelle(wahr, slots), 200, axis=1)
        tag = L.abfahrt(regel, slots, u[:, :20], u[:, 20:], np.broadcast_to(wahr / C.LAM, (200, 46)))
        assert (tag["verkauft"] <= slots).all() and (tag["s"] <= tag["n"]).all()
        assert tag["s"].sum() == tag["verkauft"].sum()
        if slots == 5:
            assert tag["spanne"].mean() > 0.3
        if slots == 20:
            assert tag["spanne"].max() == 0.0


# --- Lernlauf ---------------------------------------------------------------------------------------------------------------------------------

def test_lernlauf_ist_reproduzierbar_und_lauf_unabhaengig_von_der_stapelgroesse():
    klein = L.lernlauf(L.Fall(slots=5), 123, 4, 30)
    gross = L.lernlauf(L.Fall(slots=5), 123, 9, 30)
    assert np.array_equal(klein.preis, gross.preis[:, :4]) and np.allclose(klein.regret, gross.regret[:4])
    einzeln = L.lernlauf(L.Fall(slots=5), 123, 1, 30, nur_lauf=3)
    assert np.array_equal(einzeln.preis[:, 0], gross.preis[:, 3])


def test_lernlauf_verlust_nie_negativ_und_regret_aus_den_benutzten_regeln():
    e = L.lernlauf(L.Fall(slots=7, klasse="tabelle"), 5, 6, 40, mit_verlauf=True)
    assert np.isnan(e.verlust[:2]).all() and (e.verlust[2:] >= -1e-9).all()
    assert e.regret == pytest.approx(e.verlauf["verlust_benutzt"].mean(axis=0))
    assert e.regret_bis[40] == pytest.approx(e.regret)
    assert e.verlauf["verlust_benutzt"][2:] == pytest.approx(e.verlust[2:40])        # gierig: benutzt = geschätzt
    assert e.n.sum() >= e.s.sum() > 0


def test_startphase_benutzt_zufaellige_feste_preise():
    e = L.lernlauf(L.Fall(nstart=5), 8, 30, 10, mit_verlauf=True)
    start = e.verlauf["erster"][:5]
    assert start.min() >= 9 and start.max() <= 36 and len(np.unique(start)) > 10
    assert (e.verlauf["tief"][:5] == e.verlauf["hoch"][:5]).all()                    # ein Preis je Startabfahrt


def test_zweig_klasse_experimentieren_und_schema_aendern_etwas():
    basis = L.lernlauf(L.Fall(slots=5), 77, 20, 40)
    ein = L.lernlauf(L.Fall(slots=5, klasse="einpreis"), 77, 20, 40)
    zwang = L.lernlauf(L.Fall(slots=5, kappa=1.0), 77, 20, 40)
    schema = L.lernlauf(L.Fall(slots=5, schema="verschieden"), 77, 20, 40)
    assert not np.allclose(basis.regret, ein.regret)
    assert not np.allclose(basis.regret, zwang.regret) and zwang.regret.mean() > basis.regret.mean()
    assert not np.allclose(basis.regret, schema.regret)
    assert ein.spanne.mean() == 0.0 < basis.spanne.mean()


def test_experimentieren_aendert_die_geschaetzte_regel_erst_ueber_die_daten():
    """Die Verschiebung wirkt auf die benutzte Regel; bewertet wird als „verlust“ die geschätzte Regel ohne Verschiebung."""
    e = L.lernlauf(L.Fall(slots=20, kappa=1.0), 3, 10, 12, mit_verlauf=True)
    assert not np.allclose(e.verlauf["verlust_benutzt"][2:], e.verlust[2:12])


# --- Endogenität: Handbeispiele ----------------------------------------------------------------------------------------------------------------

def _punkte(kappa, ss=0.2, se=0.05, p0=1.0, delta=0.0, laerm=0.0):
    """Gleich wahrscheinliche Punkte mit den Mittelwerten und Varianzen des Modells: (Preis, Absatz, Signal, Stoß, Messung)."""
    pkt = []
    for vs, ve, vd, vl in itertools.product((-1, 1), repeat=4):
        s, e, d = vs * ss, ve * se, vd * delta
        p = p0 + kappa * s / 2 + e + d
        pkt.append((p, 2 - p + s, s, d, s + vl * laerm))
    return [np.array(spalte)[None, :] for spalte in zip(*pkt)]


def test_handbeispiel_steigende_nachfragekurve():
    p, d, s, _, _ = _punkte(1.0)
    achse, steig = E.ols(p, d)
    assert steig[0] == pytest.approx(0.6, abs=1e-12)
    assert E.r_quadrat(1.0, 0.2, 0.05) == pytest.approx(0.8)
    assert E.grenzsteigung(1.0, 0.2, 0.05) == pytest.approx(0.6)
    assert E.grenzsteigung(1.0, 0.2, 0.05) == pytest.approx(-(1 - 2 * 0.8 / 1.0))
    assert E.preisregel_standard(achse, steig)[0] == 1.5 and E.verlust(1.5) == pytest.approx(25.0)


@pytest.mark.parametrize("kappa,soll,verlust", [(0.0, -1.00, 0.0), (0.05, -0.60, 10.75), (0.1, -0.23, 25.0), (0.25, 0.60, 25.0),
                                                (0.5, 1.00, 25.0), (1.0, 0.60, 25.0), (1.5, 0.20, 25.0)])
def test_grenzsteigung_und_verlust_je_kopplung(kappa, soll, verlust):
    steig = E.grenzsteigung(kappa, 0.2, 0.05)
    assert steig == pytest.approx(soll, abs=0.005)
    p, d, *_ = _punkte(kappa)
    achse, ist = E.ols(p, d)
    assert ist[0] == pytest.approx(steig, abs=1e-12)
    assert E.verlust(E.preisregel_standard(achse, ist))[0] == pytest.approx(verlust, abs=0.02)
    g_achse, g_steig = E.grenzgerade(kappa, 0.2, 0.05, 1.0)
    assert g_achse == pytest.approx(achse[0]) and g_steig == pytest.approx(ist[0])
    if kappa:
        assert (steig > 0) == (E.r_quadrat(kappa, 0.2, 0.05) > kappa / 2)


def test_handbeispiel_ein_schaetzschritt():
    achse, steig = E.ols(np.array([4.0, 7.0]), np.array([5.0, 3.0]))
    assert achse[0] == pytest.approx(23 / 3) and steig[0] == pytest.approx(-2 / 3)
    assert achse[0] / (-2 * steig[0]) == pytest.approx(23 / 4)


def test_handbeispiel_selbstbestaetigender_preis():
    """D = 10 - p, bester Preis 5. Die Gerade 12 - 1,5 p empfiehlt 4 und sagt dort genau den wahren Absatz 6 voraus; verschenkt: 4 %."""
    a, b = Fr(12), Fr(3, 2)
    p = a / (2 * b)
    assert p == 4 and a - b * p == 10 - p == 6
    assert 1 - p * (10 - p) / 25 == Fr(1, 25)


def test_alter_preis_verliert_vier_prozent():
    assert E.verlust(0.8) == pytest.approx(4.0)


def test_handbeispiel_preisstoss():
    for delta in (0.02, 0.05, 0.1):
        assert E.stosskosten(delta) == pytest.approx(100 * delta ** 2)
        for p in (0.8, 1.0, 1.3):
            assert E.erloes(p) - (E.erloes(p + delta) + E.erloes(p - delta)) / 2 == pytest.approx(delta ** 2)
        p, d, _, z, _ = _punkte(1.0, delta=delta)
        assert E.stoss_schaetzer(p, d, z)[1][0] == pytest.approx(-1.0)
        steig = E.ols(p, d)[1][0]
        assert steig == pytest.approx(E.grenzsteigung(1.0, 0.2, 0.05, delta=delta))
        assert steig > 0 if delta < 0.1 else steig == pytest.approx(-1 / 9)
        achse = 1.2 - steig * 0.8                                                  # Gerade durch den Mittelpunkt der Historie p0 = 0,8
        assert E.preisregel_standard(achse, steig) == 1.5


def test_handbeispiel_signal_zu_90_prozent_zuverlaessig():
    p, d, s, _, w = _punkte(1.0, laerm=1 / 15)
    assert np.var(s) / np.var(w) == pytest.approx(0.9)
    assert E.mit_kontrolle(p, d, w)[1][0] == pytest.approx(-3 / 7)
    p, d, s, _, w = _punkte(1.0)
    assert E.mit_kontrolle(p, d, w)[1][0] == pytest.approx(-1.0)


def test_preisregeln_bei_steigender_und_fallender_gerade():
    assert E.preisregel_standard(2.0, -1.0) == 1.0
    assert E.preisregel_standard(9.0, -1.0) == 1.5 and E.preisregel_standard(0.2, -1.0) == 0.5
    assert E.preisregel_standard(0.4, 0.6) == 1.5 and E.preisregel_standard(0.4, 0.0) == 1.5
    assert E.preisregel_vorsichtig(0.4, 0.6, 0.8, 0.1) == 0.8                      # steigend: alter Mittelpreis
    assert E.preisregel_vorsichtig(2.0, -1.0, 0.8, 0.05) == pytest.approx(0.9)     # höchstens Mittel + 2 Standardabweichungen
    assert E.preisregel_vorsichtig(2.0, -1.0, 0.9, 0.2) == 1.0
    with pytest.raises(ValueError):
        E.preis_aus("mutig", 2.0, -1.0, 1.0, 0.1)


def test_vorsichtig_bei_kappa_zwei_verliert_17_prozent():
    p, d, *_ = _punkte(2.0)
    achse, steig = E.ols(p, d)
    assert steig[0] == pytest.approx(-0.059, abs=5e-4)
    preis = E.preisregel_vorsichtig(achse, steig, p.mean(axis=1), p.std(axis=1))
    assert E.verlust(preis)[0] == pytest.approx(17.0, abs=0.05)


def test_ohne_preisschwankung_keine_zahl():
    """Preisvarianz 0: keine Regression (None bzw. NaN), keine erfundene Steigung."""
    assert E.grenzsteigung(0.0, 0.2, 0.0) is None and E.r_quadrat(0.0, 0.2, 0.0) is None
    konstant = np.full((1, 20), 0.8)
    assert np.isnan(E.ols(konstant, np.arange(20.0)[None, :])[1][0])
    assert np.isnan(E.stoss_schaetzer(konstant, np.arange(20.0)[None, :], np.zeros((1, 20)))[1][0])


def test_daten_sind_praefixe_und_zweige_unterscheiden_sich():
    kurz, lang = E.ziehe(11, 3, 40), E.ziehe(11, 3, 100)
    for a, b in zip(kurz, lang):
        assert np.array_equal(a, b[:, :40])
    p, d, _, z = E.daten(E.ziehe(11, 50, 400), 1.0, 0.2, 0.05, 0.8, delta=0.1)
    alle = E.auswerten(p, d, z, "alle", "standard")
    stoss = E.auswerten(p, d, z, "stoss", "standard")
    vorsichtig = E.auswerten(p, d, z, "stoss", "vorsichtig")
    assert not np.allclose(alle[1], stoss[1]) and not np.allclose(stoss[2], vorsichtig[2])
    with pytest.raises(ValueError):
        E.auswerten(p, d, z, "raten", "standard")


def test_logit_grenzfall_gegenfall_ohne_kopplung():
    steig, v, alt = E.logit_grenzfall(0.0, 1.0)
    assert steig == pytest.approx(-1.888, abs=0.002) and v == pytest.approx(0.0, abs=0.01)
    steig, v, alt = E.logit_grenzfall(0.1, 1.0)
    assert steig > 0 and v == pytest.approx(16.24, abs=0.05) and alt == pytest.approx(0.08, abs=0.01)

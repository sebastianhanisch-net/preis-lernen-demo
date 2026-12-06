"""Randfälle: Schätzer an den Schranken, ein einziger beobachteter Preis, keine Preisschwankung, ein Slot, Grenzen der Regler."""

import numpy as np
import pytest

import prl_constants as C
import prl_endogen as E
import prl_evaluation as ev
import prl_politik as P
import prl_schaetzer as S
from prl_lernen import Fall, lernlauf


@pytest.mark.parametrize("gebucht", [0.0, 1.0])
def test_alle_oder_keine_anfragen_gebucht_bleibt_in_den_schranken(gebucht):
    n = np.zeros((1, 46))
    s = np.zeros((1, 46))
    n[0, 20] = 200
    s[0, 20] = 200 * gebucht
    a, b = S.schaetze(n, s, *S.startwert(1))
    assert C.A_MIN <= a[0] <= C.A_MAX and C.B_MIN <= b[0] <= C.B_MAX
    assert np.isfinite(a[0]) and np.isfinite(b[0])
    regel = P.beste_regel(P.verkaufswahrscheinlichkeit(a, b), C.OHNE_GRENZE, "tabelle")
    assert 0 <= int(regel[0]) < C.PREIS_ANZAHL


def test_ohne_beobachtung_liefert_die_strafe_den_mittelwert():
    a, b = S.schaetze(np.zeros((1, 46)), np.zeros((1, 46)), *S.startwert(1), genau=1e-12)
    assert a[0] == pytest.approx(C.PRIOR_A, abs=1e-6) and b[0] == pytest.approx(C.PRIOR_B, abs=1e-6)


def test_nur_ein_beobachteter_preis():
    n = np.zeros((1, 46))
    s = np.zeros((1, 46))
    n[0, 20], s[0, 20] = 100, 60
    a, b = S.schaetze(n, s, *S.startwert(1), genau=1e-12)
    # bei einem Preis ist nur der Anteil dort bestimmt (bis auf die schwache Strafe)
    assert S.kaufwahrscheinlichkeit(C.PREISE[20], a[0], b[0]) == pytest.approx(0.6, abs=0.01)


@pytest.mark.parametrize("klasse", C.KLASSEN)
def test_ein_slot(klasse):
    e = lernlauf(Fall(slots=1, klasse=klasse), 3, 4, 20, mit_verlauf=True)
    assert e.verlauf["verkauft"].max() <= 1
    assert np.nanmin(e.verlust) >= -1e-9 and np.isfinite(e.regret).all()
    assert ev.pruefe_lauf(e) is None


@pytest.mark.parametrize("alpha", [C.ALPHA_MIN, C.ALPHA_MAX])
@pytest.mark.parametrize("beta", [C.BETA_MIN, C.BETA_MAX])
def test_regler_ecken_der_nachfrage(alpha, beta):
    opt = ev.optimum(Fall(alpha=alpha, beta=beta))
    assert C.PREISE[0] < opt["preis"] < C.PREISE[-1]                  # der beste Preis liegt nie am Rand des Rasters
    assert 1.0 <= opt["preis"] <= 4.3
    e = lernlauf(Fall(alpha=alpha, beta=beta), 1, 3, 10)
    assert np.nanmin(e.verlust) >= -1e-9


def test_laengste_startphase_und_groesstes_kappa():
    e = lernlauf(Fall(nstart=C.NSTART_MAX, kappa=max(C.KAPPAS), slots=5), 2, 3, 25, mit_verlauf=True)
    assert np.isnan(e.verlust[C.NSTART_MAX - 1]).all() and np.isfinite(e.verlust[C.NSTART_MAX:]).all()
    assert e.verlauf["erster"].min() >= 0 and e.verlauf["erster"].max() < C.PREIS_ANZAHL


def test_stapel_kennzahlen_beginnen_bei_der_startphase():
    k = ev.stapel_kennzahlen(lernlauf(Fall(nstart=5), 2, 10, 20))
    assert k["kurve"][0][0] == 5 and k["kurve"][-1][0] == 20 and k["laeufe"] == 10
    assert 0 <= k["u5"] <= k["u1"] <= 100


def test_optimum_ohne_grenze_gleich_fuer_beide_klassen():
    a = ev.optimum(Fall(klasse="tabelle"))
    b = ev.optimum(Fall(klasse="einpreis"))
    assert a["erloes"] == pytest.approx(b["erloes"]) and b["abstand"] == pytest.approx(0.0, abs=1e-9)
    assert ev.optimum(Fall(slots=5, klasse="einpreis"))["abstand"] > 0


@pytest.mark.parametrize("kappa,se,delta,auswertung", [(0.0, 0.01, 0.0, "alle"), (1.5, 0.01, 0.0, "alle"), (1.0, 0.2, 0.2, "stoss"), (0.0, 0.05, 0.0, "stoss")])
def test_endogen_live_an_den_raendern(kappa, se, delta, auswertung):
    erg = ev.endogen_live(kappa, C.END_SS_MIN, se, C.END_P0_MIN, delta, min(C.END_N), auswertung, "standard", C.END_SEED)
    assert np.isfinite(erg["alt"]) and erg["kosten"] == pytest.approx(100 * delta ** 2)
    if auswertung == "stoss" and delta == 0:
        assert erg["steigung"] is None and erg["verlust"] is None
    else:
        assert np.isfinite(erg["steigung"]) and 0 <= erg["verlust"] <= 100


def test_preis_ohne_schwankung_hat_keine_regression():
    assert E.grenzsteigung(0.0, 0.2, 0.0) is None and E.r_quadrat(0.0, 0.2, 0.0) is None
    _, steig = E.ols(np.full((1, 10), 1.0), np.arange(10.0)[None, :])
    assert np.isnan(steig[0])

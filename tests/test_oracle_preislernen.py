"""Orakel gegen die Definition (DEMO-PLAYBOOK §12): jeweils ein anderer Rechenweg als im Kern.

* ML: direkte Maximierung der aufgeschriebenen Likelihood (Summe über einzelne Preise) auf einem immer feiner werdenden Raster, ohne Newton.
* Preis-DP: Vollaufzählung aller Preistabellen auf einer Winzinstanz; der Wert jeder Tabelle durch Aufzählung aller Anfragefolgen.
* Lernschleife: dieselben Zufallszahlen, aber jede Anfrage einzeln in einer Schleife über einzelne Läufe, Perioden und Abfahrten.
* Grenzsteigung: Kovarianzen einer vollständig aufgezählten diskreten Verteilung und eine große Simulation mit dem Generator von numpy.
* Verlust: Neuberechnung aus der Definition."""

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


def _likelihood(n, s, a, b):
    """Die Definition, Preis für Preis (a, b als Gitter)."""
    wert = -((a - 0.0) ** 2 + (b - 0.5) ** 2) / 200.0
    for k in np.nonzero(n)[0]:
        p = 0.5 + 0.1 * k
        z = a - b * p
        wert = wert + s[k] * (-np.logaddexp(0.0, -z)) + (n[k] - s[k]) * (-np.logaddexp(0.0, z))
    return wert


def _raster_maximum(n, s):
    a_lo, a_hi, b_lo, b_hi = -5.0, 12.0, 0.05, 6.0
    for _ in range(12):
        a = np.linspace(a_lo, a_hi, 81)
        b = np.linspace(b_lo, b_hi, 81)
        A, B = np.meshgrid(a, b, indexing="ij")
        werte = _likelihood(n, s, A, B)
        i, j = np.unravel_index(np.argmax(werte), werte.shape)
        da, db = a[1] - a[0], b[1] - b[0]
        # das Fenster bleibt breit genug für den schmalen schrägen Grat zwischen a und b
        a_lo, a_hi = max(-5.0, a[i] - 8 * da), min(12.0, a[i] + 8 * da)
        b_lo, b_hi = max(0.05, b[j] - 8 * db), min(6.0, b[j] + 8 * db)
    return a[i], b[j], werte[i, j]


@pytest.mark.parametrize("seed", range(12))
def test_ml_gegen_direkte_maximierung_auf_feinem_raster(seed):
    g = np.random.default_rng(seed)
    n = np.zeros(46)
    for k in g.choice(46, size=int(g.integers(1, 7)), replace=False):
        n[k] = g.integers(1, 25)
    s = g.binomial(n.astype(int), 1 / (1 + np.exp(-(g.uniform(1, 5) - g.uniform(0.3, 2.5) * C.PREISE)))).astype(float)
    a, b = S.schaetze(n[None, :], s[None, :], *S.startwert(1), genau=1e-10, max_schritte=200)
    a_r, b_r, wert_r = _raster_maximum(n, s)
    wert = _likelihood(n, s, a[0], b[0])
    assert wert >= wert_r - 1e-7                                       # nicht schlechter als das Raster
    assert S.zielwert(n[None, :], s[None, :], a, b)[0] == pytest.approx(wert, rel=1e-10)
    p = C.PREISE[np.nonzero(n)[0]]
    schaetzung = S.kaufwahrscheinlichkeit(p, a[0], b[0])
    raster = S.kaufwahrscheinlichkeit(p, a_r, b_r)
    assert schaetzung == pytest.approx(raster, abs=0.005)              # an den beobachteten Preisen dieselbe Buchungswahrscheinlichkeit


def test_ml_warmstart_in_vielen_laeufen_gleichzeitig_wie_einzeln():
    g = np.random.default_rng(3)
    n = g.integers(0, 6, (40, 46)).astype(float)
    s = g.binomial(n.astype(int), 0.4).astype(float)
    a, b = S.schaetze(n, s, *S.startwert(40), genau=1e-10)
    for r in range(0, 40, 7):
        a1, b1 = S.schaetze(n[r:r + 1], s[r:r + 1], *S.startwert(1), genau=1e-10)
        assert a1[0] == pytest.approx(a[r], abs=1e-7) and b1[0] == pytest.approx(b[r], abs=1e-7)


def _wert_durch_aufzaehlung(tab, preise, q, slots, perioden):
    """Erwarteter Erlös über alle Verläufe Buchung / keine Buchung je Periode."""
    gesamt = 0.0
    for folge in itertools.product((0, 1), repeat=perioden):
        x, w, erloes = slots, 1.0, 0.0
        for t, gebucht in enumerate(folge):
            if x == 0:
                w *= 1.0 if not gebucht else 0.0
                continue
            j = tab[t][x - 1]
            w *= q[j] if gebucht else 1 - q[j]
            if gebucht:
                erloes += preise[j]
                x -= 1
        gesamt += w * erloes
    return gesamt


def test_preis_dp_gegen_vollaufzaehlung_auf_winzinstanz():
    preise, q, slots, perioden = [1.0, 2.0, 3.5], [0.7, 0.45, 0.2], 2, 3
    bester = max(_wert_durch_aufzaehlung([tab[:2], tab[2:4], tab[4:]], preise, q, slots, perioden) for tab in itertools.product(range(3), repeat=6))
    werte, tab = dp.preis_dp(preise, q, slots, perioden)
    assert werte[slots] == pytest.approx(bester, rel=1e-12)
    assert _wert_durch_aufzaehlung(tab.tolist(), preise, q, slots, perioden) == pytest.approx(bester, rel=1e-12)


@pytest.mark.parametrize("slots", [2, 3])
def test_tabelle_und_bewertung_ueber_alle_anfragefolgen(slots):
    """Die Bewertung einer fremden Regel (hier der Preistabelle zu falschen Parametern) gegen die Aufzählung aller 2^10 Verläufe."""
    wahr = P.verkaufswahrscheinlichkeit(3.0, 1.0)
    falsch = P.verkaufswahrscheinlichkeit(2.0, 0.7)
    regel = P.tabelle(falsch, slots, perioden=10)
    wert = P.bewerte(regel, wahr, slots, perioden=10)[0]
    soll = _wert_durch_aufzaehlung([regel[t, 0].tolist() for t in range(10)], C.PREISE.tolist(), wahr[0].tolist(), slots, 10)
    assert wert == pytest.approx(soll, rel=1e-12)


@pytest.mark.parametrize("fall", [L.Fall(slots=4), L.Fall(slots=4, klasse="einpreis"), L.Fall(slots=20, kappa=0.5, nstart=3),
                                  L.Fall(slots=6, kappa=1.0)])
def test_lernlauf_gegen_die_simulation_einzelner_anfragen(fall):
    """Zweiter Rechenweg für die ganze Schleife: je Lauf, Abfahrt und Periode einzeln, Preise aus dem Original preis_dp bzw. festpreis_werte,
    Zufallszahlen aus der nicht vektorisierten Klasse SplitMix64."""
    from prl_rng import SplitMix64

    laeufe, abfahrten, T = 3, 25, C.PERIODEN
    e = L.lernlauf(fall, 4711, laeufe, abfahrten, mit_verlauf=True)
    haupt = SplitMix64(4711)
    seeds = [haupt.next_u64() for _ in range(laeufe)]
    preise = C.PREISE
    p_wahr = 1 / (1 + np.exp(-(3 - preise)))
    q_wahr = 0.8 * p_wahr

    def beste(q):
        if fall.klasse == "tabelle" and fall.slots < T:
            return dp.preis_dp(preise, q, fall.slots, T)[1]
        j = int(np.argmax(dp.festpreis_werte(preise, q, fall.slots, T)))
        return np.full((T, fall.slots), j)

    def wert(tab):
        return dp.bewerte_tabelle(tab, preise, q_wahr)[fall.slots]

    opt = wert(beste(q_wahr))
    for r, seed in enumerate(seeds):
        quelle = SplitMix64(seed)
        n, s = np.zeros((1, 46)), np.zeros((1, 46))
        a, b = S.startwert(1)
        entgangen = 0.0
        for nr in range(abfahrten):
            u = [quelle.random() for _ in range(1 + 2 * T)]
            if nr < fall.nstart:
                tab = np.full((T, fall.slots), 9 + int(u[0] * 28))
                benutzt = tab
            else:
                a, b = S.schaetze(n, s, a, b)
                tab = beste(0.8 * S.kaufwahrscheinlichkeit(preise, a[0], b[0]))
                stufen = 0
                if fall.kappa > 0:
                    stufen = int(math.floor(fall.kappa * (nr + 1) ** -0.25 / 0.1 + 0.5 + 1e-9)) * (1 if (nr + 1) % 2 else -1)
                benutzt = np.clip(tab.astype(int) + stufen, 0, 45)
            entgangen += opt - wert(benutzt)
            x = fall.slots
            for t in range(T):
                if x == 0:
                    break
                j = int(benutzt[t, x - 1])
                if t == 0:
                    assert j == e.verlauf["erster"][nr, r]
                if u[1 + t] < 0.8:
                    n[0, j] += 1
                    if u[1 + T + t] < p_wahr[j]:
                        s[0, j] += 1
                        x -= 1
            assert fall.slots - x == e.verlauf["verkauft"][nr, r]
        assert np.array_equal(n[0], e.n[r]) and np.array_equal(s[0], e.s[r])
        assert 100 * entgangen / (abfahrten * opt) == pytest.approx(e.regret[r], abs=1e-9)


def _kovarianz(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((u - mx) * (v - my) for u, v in zip(x, y)) / len(x)


@pytest.mark.parametrize("kappa,ss,se,delta", [(1, Fr(1, 5), Fr(1, 20), Fr(0)), (Fr(1, 2), Fr(3, 10), Fr(1, 10), Fr(1, 20)),
                                               (Fr(3, 2), Fr(1, 10), Fr(1, 50), Fr(1, 10)), (Fr(0), Fr(2, 5), Fr(1, 5), Fr(1, 50))])
def test_grenzsteigung_gegen_die_kovarianzen_einer_aufgezaehlten_verteilung(kappa, ss, se, delta):
    """Drei unabhängige Zweipunktgrößen haben dieselben ersten und zweiten Momente wie das Modell; exakte Brüche."""
    p, d = [], []
    for vs, ve, vd in itertools.product((-1, 1), repeat=3):
        preis = Fr(4, 5) + kappa * vs * ss / 2 + ve * se + vd * delta
        p.append(preis)
        d.append(2 - preis + vs * ss)
    soll = _kovarianz(p, d) / _kovarianz(p, p)
    assert E.grenzsteigung(float(kappa), float(ss), float(se), delta=float(delta)) == pytest.approx(float(soll), abs=1e-12)


@pytest.mark.parametrize("kappa,ss,se", [(1.0, 0.2, 0.05), (0.25, 0.3, 0.1), (1.5, 0.1, 0.02)])
def test_grenzsteigung_gegen_eine_grosse_simulation(kappa, ss, se):
    """2 Mio. Beobachtungen mit numpys Generator und Normalverteilung. Standardfehler der Steigung ist rund
    (Reststreuung 0,2) / (Preisstreuung 0,05 bis 0,1 · Wurzel n) < 0,003; die Toleranz 0,012 ist mehr als das Vierfache."""
    g = np.random.default_rng(5)
    n = 2_000_000
    s = ss * g.standard_normal(n)
    p = 1.0 + kappa / 2 * s + se * g.standard_normal(n)
    d = 2 - p + s + 0.1 * g.standard_normal(n)
    assert np.polyfit(p, d, 1)[0] == pytest.approx(E.grenzsteigung(kappa, ss, se), abs=0.012)


def test_eigene_schaetzer_gegen_numpy():
    g = np.random.default_rng(9)
    p = g.uniform(0.5, 1.5, 300)
    w = g.standard_normal(300)
    z = g.choice((-0.1, 0.1), 300)
    d = 2 - p + 0.4 * w + g.standard_normal(300)
    assert E.ols(p, d)[1][0] == pytest.approx(np.polyfit(p, d, 1)[0], rel=1e-10)
    X = np.column_stack((np.ones(300), p, w))
    assert E.mit_kontrolle(p, d, w)[1][0] == pytest.approx(np.linalg.lstsq(X, d, rcond=None)[0][1], rel=1e-10)
    Z = np.column_stack((np.ones(300), z))
    erste = Z @ np.linalg.lstsq(Z, p, rcond=None)[0]                # zweistufig: erst p auf den Stoß, dann d auf die Vorhersage
    assert E.stoss_schaetzer(p, d, z)[1][0] == pytest.approx(np.polyfit(erste, d, 1)[0], rel=1e-8)


def test_logit_grenzfall_gegen_eine_grosse_stichprobe():
    """Der Grenzwert per Quadratur gegen eine logistische Anpassung an 400 000 gezogenen Perioden (Anteile statt 0/1)."""
    g = np.random.default_rng(51)
    s = 0.5 * g.standard_normal(400_000)
    p = 1.0 + 0.25 * 0.25 * s + 0.03 * g.standard_normal(400_000)
    y = 1 / (1 + np.exp(-(2 + s - 2 * p)))
    X = np.column_stack((np.ones_like(p), p))
    b = np.zeros(2)
    for _ in range(40):
        mu = 1 / (1 + np.exp(-(X @ b)))
        b += np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (y - mu))
    assert E.logit_grenzfall(0.25, 1.0)[0] == pytest.approx(b[1], abs=0.15)


def test_verlust_aus_der_definition():
    for preis in (0.5, 0.8, 1.0, 1.31, 1.5):
        gitter = np.linspace(0, 2, 200001)
        best = (gitter * (2 - gitter)).max()
        assert E.verlust(preis) == pytest.approx(100 * (1 - preis * (2 - preis) / best), abs=1e-6)


def test_lauf_seeds_stimmen_mit_der_klasse():
    from prl_rng import SplitMix64
    q = SplitMix64(9001)
    assert rng.lauf_seeds(9001, 4).tolist() == [q.next_u64() for _ in range(4)]

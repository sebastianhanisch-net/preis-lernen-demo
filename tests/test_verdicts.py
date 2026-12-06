"""Verdikte an von Hand gesetzten Werten: jede Schwelle, jeder Zweig und jede Zahl im Text."""

import pytest

import prl_constants as C
import prl_evaluation as ev


def test_zahlen_schreibweise():
    assert ev.zahl(2.5) == "2,5" and ev.zahl(-0.0001, 2) == "0,00"
    assert ev.mit_vorzeichen(1.5) == "+1,50" and ev.mit_vorzeichen(-1.5) == "-1,50" and ev.mit_vorzeichen(0.001) == "0,00"


def test_einzellauf_nennt_nur_den_lauf():
    art, text = ev.verdict_einzel(3.24, 20, "tabelle", 400)
    assert art == "warning" and "3,2 %** unter dem besten Preis" in text and "400 Abfahrten" in text
    assert ev.verdict_einzel(1.0, 20, "tabelle", 400)[0] == "success"          # genau 1 %: nicht „mehr als“
    assert ev.verdict_einzel(1.01, 20, "tabelle", 400)[0] == "warning"
    assert "der besten Preistabelle" in ev.verdict_einzel(0.2, 5, "tabelle", 400)[1]
    assert "dem besten Einzelpreis" in ev.verdict_einzel(0.2, 5, "einpreis", 400)[1]
    assert "Quote" not in text and "Läufe liegen" not in text
    assert "ausgehen; wie oft, zeigen die Wiederholungen unten." in text
    mit = ev.verdict_einzel(3.24, 20, "tabelle", 400, 0.5)[1]
    assert "ausgehen. Häufigkeiten mit Experimentieren zeigt Experiment 3." in mit and "Wiederholungen" not in mit


def test_haengen_ab_zehn_prozent():
    art, text = ev.verdict_haengen(54.0, 13.8, 2.1, 2, 400, 500, "eingefroren")
    assert art == "warning" and "**54,0 %**" in text and "13,8 % mehr als 5 %" in text and "2,10 %" in text and "2 Startabfahrten" in text and "500 Läufe, eingefroren" in text
    assert "Ohne Bestandsgrenze" in text and "besten Preis" in text
    assert ev.verdict_haengen(10.0, 0.0, 0.5, 20, 400, 500, "x")[0] == "warning"
    art, text = ev.verdict_haengen(9.8, 0.4, 0.5, 20, 400, 500, "x")
    assert art == "success" and "**9,8 %**" in text and "kaum" not in text


def test_haengen_nahe_der_schwelle_sagt_es():
    # Standardfehler bei 11 % und 100 Läufen: rund 3,1 Punkte
    assert "Schwelle" in ev.verdict_haengen(11.0, 0.0, 1.0, 2, 400, 100, "live")[1]
    assert "Schwelle" not in ev.verdict_haengen(54.0, 0.0, 1.0, 2, 400, 100, "live")[1]
    assert "Schwelle" not in ev.verdict_haengen(0.0, 0.0, 1.0, 2, 400, 100, "live")[1]


def test_bestand_ohne_grenze():
    art, text = ev.verdict_bestand(20, "tabelle", 54.0, 13.8, 0.0, 9.7, 2, 400, 500, "eingefroren")
    assert art == "warning" and text.startswith("Keine Bestandsgrenze") and "ändert sich innerhalb der Abfahrt nicht" in text and "54,0 %" in text
    assert ev.verdict_bestand(20, "einpreis", 5.0, 0.0, 0.0, 9.7, 20, 400, 500, "x")[0] == "info"


def test_bestand_mit_tabelle():
    art, text = ev.verdict_bestand(5, "tabelle", 0.0, 0.0, 0.0, 9.7, 2, 400, 500, "eingefroren")
    assert art == "success" and "nur **0,0 %**" in text and "besten Preistabelle" in text and "C = 5" in text
    art, text = ev.verdict_bestand(14, "tabelle", 32.2, 4.4, 0.0, 9.7, 2, 400, 500, "eingefroren")
    assert art == "warning" and "32,2 %" in text and "4,4 % mehr als 5 %" in text and "9,7 Slots" in text
    assert "bindet" not in text                                                     # keine Ursache behaupten


def test_bestand_mit_einem_preis_nennt_den_abstand_zur_tabelle():
    art, text = ev.verdict_bestand(5, "einpreis", 43.2, 2.6, 3.4, 9.7, 2, 400, 500, "eingefroren")
    assert art == "warning" and "43,2 %" in text and "besten Einzelpreis" in text and "3,4 % unter der besten Preistabelle" in text
    assert ev.verdict_bestand(5, "einpreis", 4.0, 0.0, 3.4, 9.7, 20, 400, 500, "x")[0] == "success"


def test_zwang_ohne_experimentieren():
    art, text = ev.verdict_zwang(0.0, 20, 0.0, 0.0, 12.0, 12.0, 2, 500, "eingefroren")
    assert art == "info" and "nichts zu vergleichen" in text


def test_zwang_spart_kostet_oder_unklar():
    art, text = ev.verdict_zwang(0.5, 20, 0.9, 0.1, 0.0, 12.0, 2, 500, "eingefroren")
    assert art == "success" and "spart 0,90 Punkte" in text and "0,0 % mit, 12,0 % ohne" in text and "keine Grenze" in text
    art, text = ev.verdict_zwang(1.0, 5, -0.3, 0.05, 0.0, 0.0, 2, 500, "eingefroren")
    assert art == "warning" and "kostet 0,30 Punkte" in text and "C = 5" in text and "keine Grenze" not in text
    art, text = ev.verdict_zwang(1.0, 20, 0.2, 0.1, 0.0, 12.0, 2, 500, "x")          # genau zwei Standardfehler: nicht belastbar
    assert art == "info" and "Kein belastbarer Unterschied" in text and "+0,20" in text
    assert ev.verdict_zwang(1.0, 20, 0.21, 0.1, 0.0, 12.0, 2, 500, "x")[0] == "success"


def _end(**kw):
    werte = dict(auswertung="alle", delta=0.0, kappa=1.0, grenz=0.6, r2=0.8, steigung=0.6, verlust=25.0, alt=4.0, kosten=0.0, n=1000)
    werte.update(kw)
    return ev.verdict_endogen(**werte)


def test_endogen_steigende_gerade():
    art, text = _end()
    assert art == "warning" and "steigt mit dem Preis" in text and "0,80 > κ/2 = 0,500" in text and "+0,60 statt −1" in text
    assert "Mehr Daten ändern daran nichts" in text and "Grenzwert bei vielen Daten" in text and "Verlust 25,00 %" in text and "beim alten Preis 4,00 %" in text


def test_endogen_flach_und_kaum_verzerrt():
    art, text = _end(grenz=-0.6, r2=0.01, kappa=0.05, verlust=10.8)
    assert art == "warning" and "zu flach" in text and "-0,60 statt −1" in text and "beim alten Preis" in text
    art, text = _end(grenz=0.0, r2=0.5, kappa=1.0)
    assert "zu flach" in text and "0,00 statt −1" in text                            # Steigung genau null: nicht „steigt“
    art, text = _end(grenz=-0.95, kappa=0.01, r2=0.0, verlust=0.1)
    assert art == "success" and "verzerrt die Kopplung kaum" in text
    art, text = _end(grenz=-0.951, kappa=0.0, r2=0.0, verlust=9.0)
    assert art == "info" and "kaum" in text
    assert "zu flach" in _end(grenz=-0.94, kappa=0.01, r2=0.0)[1]


def test_endogen_nur_stoss():
    art, text = _end(auswertung="stoss", delta=0.05, steigung=-0.98, verlust=0.35, kosten=0.25)
    assert art == "success" and "-0,98" in text and "Kosten 0,25 % je Periode" in text and "Verlust 0,35 %, beim alten Preis 4,00 %" in text
    art, text = _end(auswertung="stoss", delta=0.01, steigung=-0.5, verlust=9.0, kosten=0.01)
    assert art == "warning" and "nicht besser als nichts ändern" in text
    art, text = _end(auswertung="stoss", delta=0.0, steigung=None, verlust=None)
    assert art == "warning" and "δ = 0" in text and "%" not in text


def test_endogen_stoss_der_mehr_kostet_als_er_bringt():
    # je Periode: Gewinn gegen den alten Preis 1,00 - 0,02 = 0,98 %, Kosten 4 %
    art, text = _end(auswertung="stoss", delta=0.2, steigung=-1.0, verlust=0.02, alt=1.0, kosten=4.0)
    assert art == "info" and "kostet der Stoß je Periode mehr, als der neue Preis je Periode einbringt" in text and "wie lange der Preis danach gilt" in text
    art, text = _end(auswertung="stoss", delta=0.1, steigung=-1.0, verlust=0.5, alt=1.5, kosten=1.0)      # Kosten gleich Gewinn: nicht „mehr“
    assert art == "success" and "kostet der Stoß" not in text
    assert _end(auswertung="stoss", delta=0.1, steigung=-1.0, verlust=0.5, alt=1.5, kosten=1.01)[0] == "info"
    art, text = _end(auswertung="stoss", delta=0.2, steigung=-1.0, verlust=2.0, alt=1.0, kosten=4.0)      # schlechter als nichts ändern geht vor
    assert art == "warning" and "nicht besser als nichts ändern" in text


def test_zwang_kleine_differenzen_mit_drei_stellen():
    art, text = ev.verdict_zwang(0.25, 5, -0.00396, 0.00205, 0.0, 0.0, 2, 500, "x")
    assert art == "info" and "-0,004 Punkte" in text and "Standardfehler 0,002" in text and "abwechselnd um ±κ·s^(−1/4) verschoben" in text


def test_endogen_ohne_preisschwankung():
    art, text = _end(grenz=None, r2=None, verlust=None)
    assert art == "warning" and "nicht geschwankt" in text


@pytest.mark.parametrize("u,laeufe", [(0.0, 100), (100.0, 500), (50.0, 100)])
def test_standardfehler_eines_anteils(u, laeufe):
    assert ev.anteil_se(u, laeufe) == pytest.approx((u * (100 - u) / laeufe) ** 0.5)
    assert C.VERDIKT_SCHWELLE == 10.0

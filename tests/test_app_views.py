"""Die App im Standardfall, in jedem Preset, in jeder Ansicht und an den Rändern der Regler (AppTest): keine Ausnahme, die richtigen Verdikte."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import prl_constants as C
import prl_texte

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
ARTEN = ("success", "info", "warning", "error")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    _ok(at)
    return at


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def _meldungen(at) -> list:
    return [(art, m.value) for art in ARTEN for m in getattr(at, art)]


def _text(at) -> str:
    return " ".join(m.value for m in at.markdown)


def _verdikt(at, anfang: str):
    treffer = [(a, t) for a, t in _meldungen(at) if t.startswith(anfang)]
    assert treffer, (anfang, _meldungen(at))
    return treffer[0]


def test_standardansicht():
    at = _app()
    assert [m.label for m in at.metric][:4] == ["Verlust der Regel am Ende", "Regret dieses Laufs", "erster Preis am Ende", "mittlere Preisspanne je Abfahrt"]
    assert _verdikt(at, "Dieser Lauf")[0] == "warning"                       # der gewählte Zufalls-Seed zeigt einen hängenden Lauf
    assert _verdikt(at, "Ohne Bestandsgrenze")[0] == "warning"
    assert _verdikt(at, "Keine Bestandsgrenze")[0] == "warning"
    assert not [t for _, t in _meldungen(at) if t.startswith("Das Preset")]
    for teil in ("Wo die Annahmen enden", "Experiment 1", "Experiment 2", "Experiment 3", "Experiment 4"):
        assert any(teil in s.value for s in at.subheader), teil
    assert [e.label for e in at.expander][-2:] == ["⚠️ Annahmen, Grenzen und bekannte Probleme", "📐 Mathematische Formulierung"]
    assert "erfundene Daten" in _text(at).lower() or "Alle Daten sind erfunden" in _text(at)
    assert "keine Beratung" in _text(at)
    assert any(prl_texte.ANNAHMEN_MARKDOWN.strip() == m.value.strip() for m in at.markdown)


def _preset(name) -> AppTest:
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    _ok(at)
    return at


def test_preset_knapper_bestand():
    at = _preset("Knapper Bestand")
    art, text = _verdikt(at, "Bestand und Preistabelle")
    assert art == "success" and "C = 5" in text


def test_preset_ein_preis():
    at = _preset("Ein Preis je Abfahrt")
    art, text = _verdikt(at, "Mit einem Preis je Abfahrt")
    assert art == "warning" and "C = 5" in text


def test_preset_lange_startphase():
    at = _preset("Lange Startphase")
    art, text = _verdikt(at, "Ohne Bestandsgrenze")
    assert "20 Startabfahrten" in text


def test_preset_experimentieren():
    at = _preset("Experimentieren")
    assert at.radio(key="kappa_select").value == C.PRESETS["Experimentieren"]["kappa"]
    assert at.radio(key="e3kappa_radio").value == C.PRESETS["Experimentieren"]["kappa"]
    assert _verdikt(at, f"κ = {C.PRESETS['Experimentieren']['kappa']:.2f}".replace(".", ","))[0] == "success"


def test_preset_gekoppelter_preis():
    at = _preset("Gekoppelter Preis")
    assert _verdikt(at, "Das Preset")[0] == "info"
    assert "steigt mit dem Preis" in _verdikt(at, "**Die geschätzte Nachfrage")[1]


def test_endogen_standard_ist_zu_flach():
    art, text = _verdikt(_app(), "**Die Kurve ist zu flach")
    assert "statt −1" in text and "beim alten Preis" in text


@pytest.mark.parametrize("kappa,delta,auswertung,regel,anfang", [
    (0.0, 0.0, "alle", "standard", "**Hier verzerrt die Kopplung kaum"),
    (1.0, 0.0, "stoss", "standard", "Ohne Preisstoß"),
    (1.0, 0.05, "stoss", "standard", "Nur den Stoß ausgewertet"),
    (1.0, 0.05, "alle", "vorsichtig", "**Die geschätzte Nachfrage steigt"),
])
def test_endogen_ansichten(kappa, delta, auswertung, regel, anfang):
    at = _app()
    at.slider(key="kend_slider").set_value(kappa)
    at.slider(key="delta_slider").set_value(delta)
    at.radio(key="auswertung_radio").set_value(auswertung)
    at.radio(key="regel_radio").set_value(regel)
    at.run()
    _ok(at)
    _verdikt(at, anfang)


@pytest.mark.parametrize("key,wert", [("c_slider", 1), ("c_slider", 12), ("nstart_slider", 20), ("alpha_slider", C.ALPHA_MIN), ("alpha_slider", C.ALPHA_MAX),
                                      ("beta_slider", C.BETA_MIN), ("beta_slider", C.BETA_MAX), ("ss_slider", C.END_SS_MAX), ("se_slider", C.END_SE_MAX),
                                      ("p0_slider", C.END_P0_MAX)])
def test_regler_an_den_raendern(key, wert):
    at = _app()
    at.slider(key=key).set_value(wert).run()
    _ok(at)


def test_einpreis_und_tabelle_bei_einem_slot():
    at = _app()
    at.slider(key="c_slider").set_value(1)
    at.radio(key="klasse_radio").set_value("einpreis")
    at.run()
    _ok(at)
    _verdikt(at, "Mit einem Preis je Abfahrt")


@pytest.mark.parametrize("c", C.EXP3_C)
@pytest.mark.parametrize("kappa", [0.0, 2.0])
def test_experiment_3(c, kappa):
    at = _app()
    at.radio(key="e3c_radio").set_value(c)
    at.radio(key="e3kappa_radio").set_value(kappa)
    at.run()
    _ok(at)
    if kappa == 0:
        _verdikt(at, "κ = 0 ist die gierige Regel")
    else:
        assert [t for _, t in _meldungen(at) if t.startswith("κ = 2,00")]


def test_abseits_des_basisfalls_wird_live_gerechnet():
    at = _app()
    at.slider(key="alpha_slider").set_value(3.5).run()
    _ok(at)
    assert "live" in _verdikt(at, "Ohne Bestandsgrenze")[1]
    assert [t for _, t in _meldungen(at) if t.startswith("κ = 1,00") and "live" in t]


def test_permalink_wird_begrenzt_uebernommen():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["c"] = "999"
    at.query_params["nstart"] = "x"
    at.query_params["klasse"] = "einpreis"
    at.run()
    _ok(at)
    assert at.slider(key="c_slider").value == C.C_MAX and at.slider(key="nstart_slider").value == C.DEFAULT_NSTART
    assert at.radio(key="klasse_radio").value == "einpreis"

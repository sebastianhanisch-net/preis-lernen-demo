"""Presets: vollständig, innerhalb der Reglergrenzen, Standard-Preset = Standardeinstellungen, Permalink begrenzt und rastet ein."""

import prl_constants as C
import prl_presets as P


def test_jedes_preset_hat_einen_hilfetext_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert preset and set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_setting_specs_und_preset_schluessel_passen():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_standard_preset_ist_die_standardeinstellung():
    erstes = next(iter(C.PRESETS))
    assert P.preset_werte(erstes) == {k: spec.default for k, spec in P.SETTING_SPECS.items()}


def test_preset_werte_liegen_in_grenzen_und_auswahlen():
    for name in C.PRESETS:
        for key, wert in P.preset_werte(name).items():
            spec = P.SETTING_SPECS[key]
            if spec.auswahl is not None:
                assert wert in spec.auswahl, (name, key)
            else:
                assert spec.lo <= wert <= spec.hi, (name, key)


def test_presets_sind_untereinander_verschieden():
    werte = [tuple(sorted(P.preset_werte(n).items())) for n in C.PRESETS]
    assert len(set(werte)) == len(werte)


def test_jedes_preset_zeigt_was_sein_name_sagt():
    w = {n: P.preset_werte(n) for n in C.PRESETS}
    assert w["Ohne Grenze"]["c_slider"] == C.PERIODEN and w["Ohne Grenze"]["kappa_select"] == 0
    assert w["Knapper Bestand"]["c_slider"] < C.PERIODEN / 2 and w["Knapper Bestand"]["klasse_radio"] == "tabelle"
    assert w["Ein Preis je Abfahrt"]["klasse_radio"] == "einpreis"
    assert w["Lange Startphase"]["nstart_slider"] == C.NSTART_MAX and w["Lange Startphase"]["c_slider"] == C.PERIODEN
    assert w["Experimentieren"]["kappa_select"] > 0 and w["Experimentieren"]["e3kappa_radio"] == w["Experimentieren"]["kappa_select"]
    assert w["Gekoppelter Preis"]["kend_slider"] > C.DEFAULT_KAPPA_END


def test_permalink_begrenzt_und_rastet_ein():
    def f(key, text):
        return P.begrenzen(P.SETTING_SPECS[key], text)

    assert f("c_slider", "999") == C.C_MAX and f("c_slider", "-3") == C.C_MIN
    assert f("c_slider", "abc") is None and f("c_slider", "7.5") is None
    assert f("alpha_slider", "2.74") == 2.5 and f("alpha_slider", "2.76") == 3.0
    assert f("alpha_slider", "nan") is None and f("alpha_slider", "inf") == C.ALPHA_MAX
    assert f("se_slider", "0.057") == 0.06
    assert f("kappa_select", "0.5") == 0.5 and f("kappa_select", "0.3") is None
    assert f("klasse_radio", "einpreis") == "einpreis" and f("klasse_radio", "x") is None
    assert f("n_select", "5000") == 5000 and f("n_select", "123") is None
    assert f("seed_input", "10000000") == C.SEED_MAX

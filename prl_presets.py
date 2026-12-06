"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import prl_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    schritt: float | None = None
    auswahl: tuple | None = None


SETTING_SPECS = {
    # Seitenleiste: das Lernen
    "c_slider": SettingSpec("c", int, C.DEFAULT_C, C.C_MIN, C.C_MAX, 1),
    "klasse_radio": SettingSpec("klasse", str, "tabelle", auswahl=C.KLASSEN),
    "nstart_slider": SettingSpec("nstart", int, C.DEFAULT_NSTART, C.NSTART_MIN, C.NSTART_MAX, 1),
    "kappa_select": SettingSpec("kappa", float, 0.0, auswahl=C.KAPPAS),
    "alpha_slider": SettingSpec("alpha", float, C.ALPHA, C.ALPHA_MIN, C.ALPHA_MAX, C.ALPHA_SCHRITT),
    "beta_slider": SettingSpec("beta", float, C.BETA, C.BETA_MIN, C.BETA_MAX, C.BETA_SCHRITT),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX, 1),
    # Experiment 3
    "e3c_radio": SettingSpec("e3c", int, C.OHNE_GRENZE, auswahl=C.EXP3_C),
    "e3kappa_radio": SettingSpec("e3k", float, C.KAPPA_STANDARD, auswahl=C.KAPPAS),
    # Experiment 4: Endogenität
    "kend_slider": SettingSpec("kend", float, C.DEFAULT_KAPPA_END, C.END_KAPPA_MIN, C.END_KAPPA_MAX, 0.05),
    "se_slider": SettingSpec("se", float, C.DEFAULT_SE, C.END_SE_MIN, C.END_SE_MAX, 0.01),
    "ss_slider": SettingSpec("ss", float, C.DEFAULT_SS, C.END_SS_MIN, C.END_SS_MAX, 0.05),
    "p0_slider": SettingSpec("p0", float, C.DEFAULT_P0, C.END_P0_MIN, C.END_P0_MAX, 0.05),
    "delta_slider": SettingSpec("delta", float, C.DEFAULT_DELTA, C.END_DELTA_MIN, C.END_DELTA_MAX, 0.01),
    "n_select": SettingSpec("n", int, C.DEFAULT_N, auswahl=C.END_N),
    "auswertung_radio": SettingSpec("aus", str, "alle", auswahl=C.AUSWERTUNGEN),
    "regel_radio": SettingSpec("regel", str, "standard", auswahl=C.REGELN_END),
}
PRESET_KEYS = {"c": "c_slider", "klasse": "klasse_radio", "nstart": "nstart_slider", "kappa": "kappa_select", "alpha": "alpha_slider",
               "beta": "beta_slider", "seed": "seed_input", "e3c": "e3c_radio", "e3kappa": "e3kappa_radio", "kappa_end": "kend_slider",
               "se": "se_slider", "ss": "ss_slider", "p0": "p0_slider", "delta": "delta_slider", "n": "n_select",
               "auswertung": "auswertung_radio", "regel": "regel_radio"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def begrenzen(spec: SettingSpec, text: str):
    """Wert aus der Adresszeile: auf die Auswahl bzw. die Reglergrenzen begrenzen und auf den Schritt einrasten; sonst None."""
    try:
        wert = spec.caster(text)
    except (ValueError, TypeError):
        return None
    if spec.auswahl is not None:
        return wert if wert in spec.auswahl else None
    if wert != wert:                                              # NaN
        return None
    wert = min(spec.hi, max(spec.lo, wert))
    if spec.schritt:
        wert = spec.lo + round((wert - spec.lo) / spec.schritt) * spec.schritt
    return spec.caster(round(wert, 6))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            wert = begrenzen(spec, qp[spec.url_param])
            if wert is not None:
                st.session_state[state_key] = wert
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def preset_werte(name) -> dict:
    """Alle Reglerwerte eines Presets (nicht genannte stehen auf dem Standard; der Zufalls-Seed bleibt bei jedem Preset der Standard)."""
    preset = C.PRESETS[name]
    schluessel = {state_key: key for key, state_key in PRESET_KEYS.items()}
    werte = {state_key: preset.get(schluessel[state_key], spec.default) for state_key, spec in SETTING_SPECS.items()}
    if "kappa" in preset:                                          # das Preset zum Experimentieren stellt auch Experiment 3 darauf ein
        werte["e3kappa_radio"] = preset["kappa"]
    return werte


def apply_preset(name):
    for state_key, wert in preset_werte(name).items():
        st.session_state[state_key] = wert


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    for name in C.PRESETS:
        if all(st.session_state.get(k, SETTING_SPECS[k].default) == v for k, v in preset_werte(name).items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)

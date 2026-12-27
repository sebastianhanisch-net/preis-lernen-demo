"""Preis lernen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Containerslots, dieselbe Abfahrt immer wieder: Wer seine Preise aus den eigenen Buchungen schätzt und jedes Mal den dafür besten Preis nimmt,
kann ohne Bestandsgrenze an einem falschen Preis hängen bleiben; gemessen wird, wie oft, was knapper Bestand und erzwungenes Experimentieren
daran ändern, und was passiert, wenn der alte Preis an etwas Unbeobachtetem hing. Alle Daten sind erfunden.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import prl_constants as C
import prl_endogen as E
import prl_evaluation as ev
import prl_visualization as V
from prl_layout import dunkles_design, kopf_css
from prl_lernen import Fall, lernlauf
from prl_presets import (
    aktives_preset,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from prl_texte import ANNAHMEN_MARKDOWN

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Preis lernen – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner="Rechne den einen Lauf (rund eine Sekunde) ...", max_entries=32)
def _einzel(slots, klasse, nstart, alpha, beta, kappa, seed):
    e = ev.einzellauf(Fall(slots=slots, klasse=klasse, nstart=nstart, alpha=alpha, beta=beta, kappa=kappa), seed)
    verlauf = {k: v.copy() for k, v in e.verlauf.items()}
    return {"verlust": e.verlust[:, 0].copy(), "preis": e.preis[:, 0].copy(), "regret": float(e.regret[0]), "a": float(e.a[0]), "b": float(e.b[0]),
            "n": e.n[0].copy(), "s": e.s[0].copy(), "spanne": float(e.spanne[0]), "verlauf": verlauf, "fehler": ev.pruefe_lauf(e)}


@st.cache_data(show_spinner=f"Rechne {C.LIVE_LAEUFE} Wiederholungen (je nach Slots und Klasse 1 bis 10 Sekunden) ...", max_entries=32)
def _stapel(slots, klasse, nstart, alpha, beta, kappa, seed):
    e = lernlauf(Fall(slots=slots, klasse=klasse, nstart=nstart, alpha=alpha, beta=beta, kappa=kappa), seed, C.LIVE_LAEUFE, C.ABFAHRTEN)
    return ev.stapel_kennzahlen(e)


@st.cache_data(show_spinner=False, max_entries=64)
def _optimum(slots, klasse, alpha, beta):
    return ev.optimum(Fall(slots=slots, klasse=klasse, alpha=alpha, beta=beta))


@st.cache_data(show_spinner="Rechne die Wiederholungen zur Endogenität ...", max_entries=32)
def _endogen(kappa, ss, se, p0, delta, n, auswertung, regel):
    return ev.endogen_live(kappa, ss, se, p0, delta, n, auswertung, regel, C.END_SEED)


@st.cache_data(show_spinner=False)
def _logit():
    return [(k, *E.logit_grenzfall(k)) for k in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)], E.logit_grenzfall(1.0, 0.8)[2]


VORZEICHEN_BEREICHE = (((0.05, 0.4), (0.01, 0.2)), ((0.05, 0.2), (0.01, 0.2)), ((0.05, 0.2), (0.05, 0.3)), ((0.02, 0.1), (0.05, 0.3)))


@st.cache_data(show_spinner=False)
def _vorzeichen():
    return [(ss, se, E.anteil_steigend(ss, se)) for ss, se in VORZEICHEN_BEREICHE]


@st.cache_data(show_spinner=False)
def _tabellen():
    return ev.lade_tabellen()


def _verdikt(paar):
    art, text = paar
    getattr(st, art)(text)


def _tabelle(zeilen):
    st.dataframe(zeilen, hide_index=True, width="stretch")


def _p(x, stellen=1):
    return f"{ev.zahl(x, stellen)} %"


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in prl_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🎓 Preis lernen")
st.markdown(
    """
Dieselbe Abfahrt mit **Containerslots** fährt immer wieder. Die Nachfrage ist unbekannt; nach jeder Abfahrt wird sie aus den eigenen Buchungen geschätzt, und für die nächste wird der Preis genommen, der **nach dieser Schätzung** der beste ist
(**gieriges Preissetzen**). Gemessen wird, wie oft man damit an einem **falschen Preis hängen bleibt**, was **knapper Bestand** und **erzwungenes Experimentieren** daran ändern, und was passiert, wenn alte Preise an etwas Unbeobachtetem hingen
(**Endogenität**). Alle Daten sind erfunden; ein Anwendungsbeispiel, keine Beratung.

Weiter unten: vier Experimente (**🔬**), **🚧 Wo die Annahmen enden**, die Ausklapper **⚠️ Annahmen, Grenzen und bekannte Probleme** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/preise-lernen-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Dieselbe Fahrt eines Schiffs findet immer wieder statt, und niemand weiß, wie die Kunden auf den Preis reagieren. Man schätzt das aus den eigenen Buchungen und verlangt jedes Mal den Preis, der danach am besten aussieht. Fachleute nennen das **gieriges Preissetzen**.

Der Haken: Neue Beobachtungen gibt es nur zu den Preisen, die man verlangt. So kann sich ein falscher Preis festsetzen. Die Demo zählt, wie oft das passiert und was es kostet. Sie zeigt auch, was knappe Plätze und **absichtliches Experimentieren** daran ändern, und warum alte Preise täuschen können, wenn sie an etwas hingen, das in den Daten fehlt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/preise-lernen-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert gieriges Preislernen", expanded=True):
    st.markdown(
        f"""
1. Eine Abfahrt hat **{C.PERIODEN} Perioden**; je Periode kommt mit Wahrscheinlichkeit {ev.zahl(C.LAM, 1)} eine Anfrage. Sie bucht zum verlangten Preis p mit einer Wahrscheinlichkeit, die mit p fällt (**Logit-Nachfrage** mit den zwei
   unbekannten Zahlen α und β). Bei {C.OHNE_GRENZE} Slots kann der Bestand nie ausgehen: „ohne Grenze“.
2. **Startphase:** Die ersten n Abfahrten laufen mit einem zufällig gezogenen festen Preis.
3. Danach wird vor jeder Abfahrt **neu geschätzt** (alle bisherigen Anfragen mit Buchung oder Nichtbuchung), und für diese Schätzung die beste Preisregel gerechnet.
4. **Verlust** einer geschätzten Regel: um wie viel Prozent ihr erwarteter Erlös je Abfahrt, gerechnet mit den **wahren** Werten, unter der besten Regel **derselben Klasse** liegt. **Regret:** der über alle Abfahrten entgangene Erlös in
   Prozent dessen, was diese beste Regel erlöst hätte.

| Verfahren | Was es tut |
|---|---|
| **Maximum-Likelihood** | die Werte α und β, bei denen die beobachteten Buchungen und Nichtbuchungen am wahrscheinlichsten sind (mit schwacher Strafe gegen Ausreißer in den ersten Abfahrten) |
| **Preistabelle** | ein Preis je Restzeit und Zahl freier Slots, aus der exakten Preis-DP (dynamische Programmierung) |
| **ein Preis je Abfahrt** | ein Preis für die ganze Abfahrt, der den erwarteten Erlös maximiert |
| **gieriges Preissetzen** | immer die Regel, die nach der letzten Schätzung die beste ist (certainty equivalence) |
| **erzwungenes Experimentieren** | den Preis abwechselnd um +κ·s^(−1/4) und −κ·s^(−1/4) verschieben (s: Nummer der Abfahrt; gerundet auf das Preisraster von 0,10) |
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Abfahrt**")
    slots = st.slider("Slots C", *bounds("c_slider"), key="c_slider", help=f"Containerslots je Abfahrt. Bei {C.OHNE_GRENZE} Slots und {C.PERIODEN} Perioden bindet die Grenze nie.")
    klasse = st.radio("Preisregel", C.KLASSEN, format_func=C.KLASSE_NAMEN.get, key="klasse_radio",
                      help="Preistabelle: der Preis darf sich während der Abfahrt ändern. Ein Preis je Abfahrt: er steht vorher fest.")
    st.markdown("**Lernen**")
    nstart = st.slider("Startabfahrten n", *bounds("nstart_slider"), key="nstart_slider", help="So viele Abfahrten laufen zu Beginn mit einem zufällig gezogenen Preis.")
    kappa = st.radio("Experimentieren κ", C.KAPPAS, format_func=lambda k: f"{k:g}".replace(".", ","), key="kappa_select", horizontal=True,
                     help="Wirkt auf den einen Lauf oben; 0 ist rein gierig. Experiment 3 hat eigene Regler, die Experimente 1 und 2 rechnen gierig.")
    st.markdown("**Wahre Nachfrage**")
    alpha = st.slider("α (Niveau)", *bounds("alpha_slider"), step=C.ALPHA_SCHRITT, key="alpha_slider", help="Größer: mehr Anfragen buchen zu jedem Preis.")
    beta = st.slider("β (Preisempfindlichkeit)", *bounds("beta_slider"), step=C.BETA_SCHRITT, key="beta_slider", help="Größer: die Buchungswahrscheinlichkeit fällt steiler mit dem Preis.")
    st.markdown("**Zufall**")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)

slots, nstart, seed = int(slots), int(nstart), int(seed)
alpha, beta, kappa = float(alpha), float(beta), float(kappa)
tabellen = _tabellen()
opt = _optimum(slots, klasse, alpha, beta)

if aktives_preset() == C.PRESET_ENDOGEN:
    st.info("Das Preset „Gekoppelter Preis“ stellt **Experiment 4** weiter unten ein (Endogenität). Der Lauf hier oben ist der Standardfall.")

# --- Primäransicht: ein Lernlauf ------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ein Lernlauf")
lauf = _einzel(slots, klasse, nstart, alpha, beta, kappa, seed)
if lauf["fehler"]:
    st.error(f"Prüfung des Laufs fehlgeschlagen: {lauf['fehler']}")
st.markdown(
    f"{slots} Slots{' (ohne Grenze)' if slots >= C.OHNE_GRENZE else ''}, {C.KLASSE_NAMEN[klasse]}, {nstart} Startabfahrten, "
    f"{'gierig' if kappa == 0 else f'Experimentieren mit κ = {ev.zahl(kappa, 2)}'}, {C.ABFAHRTEN} Abfahrten. Bei bekannter Nachfrage beginnt die beste Regel mit dem Preis {ev.zahl(opt['preis'], 1)}."
)
ende = float(lauf["verlust"][-1])
preis_ende = float(C.PREISE[int(lauf["preis"][-1])])
m = st.columns(4)
m[0].metric("Verlust der Regel am Ende", _p(ende, 1), help="Erwarteter Erlös der zuletzt geschätzten Regel gegen die beste Regel derselben Klasse, mit den wahren Werten.")
m[1].metric("Regret dieses Laufs", _p(lauf["regret"], 2), help="Entgangener Erlös über alle Abfahrten in % des Erlöses der besten Regel.")
m[2].metric("erster Preis am Ende", ev.zahl(preis_ende, 1), delta=f"{ev.mit_vorzeichen(preis_ende - opt['preis'], 1)} gegen {ev.zahl(opt['preis'], 1)}", delta_color="off",
            help="Preis der zuletzt geschätzten Regel in der ersten Periode bei vollem Bestand.")
m[3].metric("mittlere Preisspanne je Abfahrt", ev.zahl(lauf["spanne"], 2), help="Höchster minus niedrigster verlangter Preis innerhalb einer Abfahrt, im Mittel.")
_verdikt(ev.verdict_einzel(ende, slots, klasse, C.ABFAHRTEN, kappa))
st.plotly_chart(V.build_preisverlauf(lauf["verlauf"], opt["preis"], nstart), width="stretch", key="preisverlauf")
st.caption("Grau hinterlegt: Startphase mit zufälligem Preis. Das Band zeigt, welche Preise innerhalb der Abfahrt verlangt wurden.")
links, rechts = st.columns(2)
links.markdown("**Geschätzte gegen wahre Nachfrage (am Ende)**")
links.plotly_chart(V.build_nachfragekurve(lauf["a"], lauf["b"], alpha, beta, lauf["n"], lauf["s"]), width="stretch", key="nachfragekurve")
links.caption(f"Geschätzt α = {ev.zahl(lauf['a'], 2)}, β = {ev.zahl(lauf['b'], 2)}; wahr α = {ev.zahl(alpha, 2)}, β = {ev.zahl(beta, 2)}. Punktfläche: Zahl der Anfragen bei diesem Preis.")
rechts.markdown("**Verlust der geschätzten Regel**")
rechts.plotly_chart(V.build_verlust(lauf["verlust"]), width="stretch", key="verlust_lauf")
rechts.caption("Verlust der Regel, die aus den bis dahin beobachteten Abfahrten geschätzt wurde, ab der ersten Schätzung. Gepunktet: 1 % und 5 %.")

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Bleibt der gierige Preis ohne Bestandsgrenze hängen?")
st.caption(f"Ohne Grenze ({C.OHNE_GRENZE} Slots), rein gierig. Regler: Startabfahrten, α, β und Zufalls-Seed in der Seitenleiste. Mehr Daten werden es schon richten?")
live1 = _stapel(C.OHNE_GRENZE, "tabelle", nstart, alpha, beta, 0.0, seed)
zeile1 = ev.zeile_start(tabellen, nstart, alpha, beta)
if zeile1 is None:
    _verdikt(ev.verdict_haengen(live1["u1"], live1["u5"], live1["regret"], nstart, C.ABFAHRTEN, live1["laeufe"], f"Zufalls-Seed {seed}, live"))
else:
    _verdikt(ev.verdict_haengen(zeile1["u1"], zeile1["u5"], zeile1["regret"], nstart, C.ABFAHRTEN, C.LAEUFE, "eingefroren"))
st.markdown(f"**{C.LIVE_LAEUFE} Wiederholungen mit Zufalls-Seed {seed}** (der Lauf oben ist bei gleichen Einstellungen die erste davon):")
st.plotly_chart(V.build_anteile(live1["kurve"]), width="stretch", key="anteile1")
st.caption(f"Am Ende: {_p(live1['u1'])} über 1 %, {_p(live1['u5'])} über 5 %; Regret im Mittel {_p(live1['regret'], 2)}.")

basis = tabellen["basis"]
a_b = basis["anteil"]
st.markdown(
    f"**Mehr Daten** (eingefroren, {C.LAEUFE} Läufe, α = 3, β = 1, 2 Startabfahrten): Über 1 % liegen nach 20 Abfahrten {_p(a_b['20'][0])}, nach 100 {_p(a_b['100'][0])}, nach 400 {_p(a_b['400'][0])} "
    f"und nach {ev.zahl(C.ABFAHRTEN_LANG, 0)} Abfahrten {_p(a_b['1600'][0])} der Läufe. Über 5 %: {_p(a_b['20'][1])}, {_p(a_b['100'][1])}, {_p(a_b['400'][1])}, {_p(a_b['1600'][1])}. "
    f"Zwischen Abfahrt 400 und {ev.zahl(C.ABFAHRTEN_LANG, 0)} blieb der erste Preis der geschätzten Regel in {_p(basis['unveraendert_400_1600'])} der Läufe derselbe."
)
links, rechts = st.columns(2)
links.markdown("**Längere Startphase** (500 Läufe, 400 Abfahrten):")
links.dataframe([{"Startabfahrten": z["nstart"], "über 1 %": _p(z["u1"]), "über 5 %": _p(z["u5"]), "Regret": _p(z["regret"], 2)} for z in tabellen["start"]], hide_index=True, width="stretch")
rechts.markdown("**Andere Läufe, anderes Startschema** (2 Startabfahrten):")
SCHEMA_NAMEN = {"unabhaengig": "zwei unabhängige Preise", "verschieden": "zwei verschiedene Preise"}
rechts.dataframe([{"Startpreise": SCHEMA_NAMEN[z["schema"]], "Zufalls-Seed": z["seed"], "über 1 %": _p(z["u1"]), "über 5 %": _p(z["u5"]), "Regret": _p(z["regret"], 2)}
                  for z in tabellen["seeds"]], hide_index=True, width="stretch")
zufall20 = next(z for z in tabellen["zufall"] if z["c"] == C.OHNE_GRENZE and z["klasse"] == "tabelle")
st.markdown(
    f"**600 Zufallsnachfragen** (je ein Lauf, 300 Abfahrten, ohne Grenze): über 1 % in {_p(zufall20['u1'])}, über 5 % in {_p(zufall20['u5'])} der Aufgaben; Regret im Mittel "
    f"{_p(zufall20['regret'], 2)}, im Median {_p(zufall20['regret_median'], 2)}. Häufig heißt hier nicht teuer: Der Befund ist die Häufigkeit, nicht der mittlere Schaden."
)

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Knapper Bestand und Preise, die sich ändern")
st.caption("Rein gierig. Regler: Slots, Preisregel, Startabfahrten, α, β und Zufalls-Seed in der Seitenleiste.")
live2 = live1 if (slots >= C.OHNE_GRENZE and klasse == "tabelle") else _stapel(slots, klasse, nstart, alpha, beta, 0.0, seed)
zeile2 = ev.zeile_bestand(tabellen, slots, klasse, nstart, alpha, beta)
if zeile2 is None:
    u1, u5, quelle, laeufe = live2["u1"], live2["u5"], f"Zufalls-Seed {seed}, live", live2["laeufe"]
else:
    u1, u5, quelle, laeufe = *zeile2["anteil"][str(C.ABFAHRTEN)], "eingefroren", C.LAEUFE
_verdikt(ev.verdict_bestand(slots, klasse, u1, u5, opt["abstand"], opt["buchungen_ohne_grenze"], nstart, C.ABFAHRTEN, laeufe, quelle))
links, rechts = st.columns([3, 2])
links.markdown(f"**{C.LIVE_LAEUFE} Wiederholungen mit diesen Einstellungen** (live):")
links.plotly_chart(V.build_anteile(live2["kurve"]), width="stretch", key="anteile2")
rechts.metric("mittlere Preisspanne je Abfahrt (live)", ev.zahl(live2["spanne"], 2))
rechts.metric("Regret im Mittel (live)", _p(live2["regret"], 2))
rechts.markdown(
    f"Bei bekannter Nachfrage würden beim besten Preis ohne Grenze im Mittel {ev.zahl(opt['buchungen_ohne_grenze'])} Slots je Abfahrt gebucht. "
    f"Je weiter C darunter liegt, desto knapper ist der Bestand."
)
st.markdown(f"**Alle Bestände** (eingefroren, {C.LAEUFE} Läufe, {C.ABFAHRTEN} Abfahrten, α = 3, β = 1, 2 Startabfahrten):")
st.plotly_chart(V.build_bestandsraster(tabellen["bestand"], tabellen["einpreis"], slots), width="stretch", key="bestandsraster")
auswahl = sorted({1, 2, 5, 8, 10, 11, 12, 13, 14, 16, 18, 20} | {slots})
_tabelle([{"Slots": c, "Tabelle: über 1 %": _p(tabellen["bestand"][str(c)]["anteil"]["400"][0]), "Tabelle: über 5 %": _p(tabellen["bestand"][str(c)]["anteil"]["400"][1]),
           "Tabelle: Regret": _p(tabellen["bestand"][str(c)]["regret"], 2), "Preisspanne": ev.zahl(tabellen["bestand"][str(c)]["spanne"], 2),
           "ein Preis: über 1 %": _p(tabellen["einpreis"][str(c)]["anteil"]["400"][0]), "ein Preis: über 5 %": _p(tabellen["einpreis"][str(c)]["anteil"]["400"][1]),
           "ein Preis: Regret": _p(tabellen["einpreis"][str(c)]["regret"], 2), "ein Preis unter der Tabelle": _p(tabellen["einpreis"][str(c)]["abstand"])}
          for c in auswahl])
st.caption(
    "Verlust und Regret zählen gegen die beste Regel **derselben Klasse**. Ein Preis je Abfahrt liegt schon bei bekannter Nachfrage unter der Preistabelle (letzte Spalte); das ist in seinen Anteilen nicht enthalten. "
    "Dass die Preisänderungen innerhalb der Abfahrt der Grund für das Lernen sind, ist eine Deutung: Gemessen sind Häufigkeiten und Preisspannen."
)
ein_knapp = [tabellen["einpreis"][str(c)] for c in range(1, 9)]
ein_u1, ein_u5 = ([z["anteil"]["400"][i] for z in ein_knapp] for i in (0, 1))
frei = tabellen["bestand"][str(C.OHNE_GRENZE)]["anteil"]["400"]
st.caption(
    f"Bei **einem** Preis je Abfahrt hängt das Urteil über den knappen Bestand an der Schwelle (eingefrorene Reihe, C = 1 bis 8): Über 1 % liegen {ev.zahl(min(ein_u1))} bis {_p(max(ein_u1))} der Läufe "
    f"(ohne Grenze {_p(frei[0])}), über 5 % nur {ev.zahl(min(ein_u5))} bis {_p(max(ein_u5))} (ohne Grenze {_p(frei[1])})."
)
with st.expander("Gegenproben zum Bestand: andere Läufe, andere Nachfrage"):
    st.markdown("**Andere Zufalls-Seeds** (Preistabelle, 500 Läufe):")
    _tabelle([{"Slots": z["c"], "Zufalls-Seed": z["seed"], "über 1 %": _p(z["u1"]), "über 5 %": _p(z["u5"]), "Regret": _p(z["regret"], 2)} for z in tabellen["bestand_seeds"]])
    st.markdown("**Anderes α** (β = 1, Preistabelle, 500 Läufe). In diesen Messungen mit β = 1 verschiebt sich der Übergang mit den Buchungen ohne Grenze:")
    _tabelle([{"α": ev.zahl(z["alpha"], 1), "Slots": z["c"], "Buchungen ohne Grenze": ev.zahl(z["buchungen_ohne_grenze"]), "über 1 %": _p(z["u1"]), "über 5 %": _p(z["u5"]),
               "Regret": _p(z["regret"], 2)} for z in tabellen["parameter"]])
    st.markdown("**Flachere Nachfrage** (β = 0,75, Preistabelle, 500 Läufe). Hier gilt das nicht überall: Schon Bestände unter den Buchungen ohne Grenze können über 2 % liegen.")
    _tabelle([{"α": ev.zahl(z["alpha"], 1), "Slots": z["c"], "Zufalls-Seed": z["seed"], "Buchungen ohne Grenze": ev.zahl(z["buchungen_ohne_grenze"]), "über 1 %": _p(z["u1"]),
               "über 5 %": _p(z["u5"]), "Regret": _p(z["regret"], 2)} for z in tabellen["ecken"]])
    st.markdown("**600 Zufallsnachfragen** (je ein Lauf, 300 Abfahrten):")
    _tabelle([{"Slots": z["c"], "Preisregel": C.KLASSE_NAMEN[z["klasse"]], "über 1 %": _p(z["u1"]), "über 5 %": _p(z["u5"]), "Regret": _p(z["regret"], 2),
               "Regret (Median)": _p(z["regret_median"], 2)} for z in tabellen["zufall"]])
st.markdown(
    "Kann jede Anfrage die billigste offene Preisstufe wählen (vollständiger Buy-down), ist „welche Stufen öffnen?“ dieselbe Aufgabe wie die Preis-DP auf einer Leiter (Demo `grenzerloes-demo`). "
    "Hier ist das nicht das Thema und nicht gemessen: Ob sich die Befunde auf eine solche Leiter mit wenigen Stufen übertragen, ist unbekannt."
)

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Erzwungenes Experimentieren")
st.caption("Preistabelle; Startabfahrten, α, β und Zufalls-Seed aus der Seitenleiste, Slots und Stärke hier. Verglichen wird auf denselben Anfragen mit dem rein gierigen Verfahren.")
links, rechts = st.columns(2)
e3c = links.radio("Slots", C.EXP3_C, format_func=lambda c: f"{c} (keine Grenze)" if c >= C.OHNE_GRENZE else str(c), key="e3c_radio", horizontal=True)
e3k = rechts.radio("Stärke κ", C.KAPPAS, format_func=lambda k: f"{k:g}".replace(".", ","), key="e3kappa_radio", horizontal=True)
e3c, e3k = int(e3c), float(e3k)
abgestimmt = {int(c): min((z for z in tabellen["abstimmen"] if z["c"] == c and z["kappa"] > 0), key=lambda z: z["regret"])["kappa"] for c in C.EXP3_C}
zeile3 = ev.zeile_zwang(tabellen, e3c, e3k, nstart, alpha, beta)
if zeile3 is None:
    gierig = _stapel(e3c, "tabelle", nstart, alpha, beta, 0.0, seed)
    mit = gierig if e3k == 0 else _stapel(e3c, "tabelle", nstart, alpha, beta, e3k, seed)
    d = gierig["regrets"] - mit["regrets"]
    spart, spart_se = float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5)
    _verdikt(ev.verdict_zwang(e3k, e3c, spart, spart_se, mit["u5"], gierig["u5"], nstart, mit["laeufe"], f"Zufalls-Seed {seed}, live"))
    _tabelle([{"Verfahren": name, "Regret": _p(z["regret"], 2), "über 1 %": _p(z["u1"]), "über 5 %": _p(z["u5"])}
              for name, z in (("gierig", gierig), (f"κ = {ev.zahl(e3k, 2)}", mit))])
    st.caption("Mit diesen Einstellungen wird live gerechnet; die eingefrorene Reihe je Stärke gilt für α = 3, β = 1 und 2 Startabfahrten.")
else:
    ohne = ev.zeile_zwang(tabellen, e3c, 0.0, nstart, alpha, beta)
    _verdikt(ev.verdict_zwang(e3k, e3c, zeile3["spart"], zeile3["spart_se"], zeile3["u5"], ohne["u5"], nstart, C.LAEUFE, "eingefroren"))
reihe = [z for z in tabellen["zwang"] if z["c"] == e3c]
st.markdown(f"**Je Stärke** (eingefroren, {e3c} Slots, {C.LAEUFE} Läufe, α = 3, β = 1, 2 Startabfahrten):")
st.plotly_chart(V.build_kappa(reihe, e3k), width="stretch", key="kappa_chart")
_tabelle([{"κ": f"{z['kappa']:g}".replace(".", ","), "Regret": _p(z["regret"], 2), "gespart gegen gierig (Punkte)": ev.mit_vorzeichen(z["spart"]),
           "Standardfehler": ev.zahl(z["spart_se"], 2), "über 1 %": _p(z["u1"]), "über 5 %": _p(z["u5"]), "Läufe mit weniger Regret als gierig": _p(z["besser"], 0)} for z in reihe])
std3 = ev.zeile_zwang(tabellen, e3c, C.KAPPA_STANDARD, C.DEFAULT_NSTART, C.ALPHA, C.BETA)
best3 = ev.zeile_zwang(tabellen, e3c, abgestimmt[e3c], C.DEFAULT_NSTART, C.ALPHA, C.BETA)
gierig_abstimmen = next(z["regret"] for z in tabellen["abstimmen"] if z["c"] == e3c and z["kappa"] == 0)
bestes_abstimmen = next(z["regret"] for z in tabellen["abstimmen"] if z["c"] == e3c and z["kappa"] == abgestimmt[e3c])
vorn = " (rein gierig lag dort noch davor)" if gierig_abstimmen <= bestes_abstimmen else ""
st.markdown(
    f"**Standard und abgestimmt** ({e3c} Slots): Die Stärke κ = {ev.zahl(C.KAPPA_STANDARD, 0)} ergibt ein Regret von {_p(std3['regret'], 2)}. Auf **getrennten** Läufen wurde κ = {ev.zahl(abgestimmt[e3c], 2)} als beste Stärke "
    f"über null gewählt{vorn}; auf den Messläufen ergibt sie {_p(best3['regret'], 2)}. Rein gierig sind es {_p(ev.zeile_zwang(tabellen, e3c, 0.0, C.DEFAULT_NSTART, C.ALPHA, C.BETA)['regret'], 2)}."
)
st.caption(
    "Die Verschiebung wird auf das Preisraster von 0,10 gerundet: Bei κ = 0,1 (in der Tabelle für 5 Slots) ist sie ab der 17. Abfahrt null. "
    "„Läufe mit weniger Regret als gierig“ zeigt, dass ein kleineres mittleres Regret nicht heißt, dass die meisten Läufe gewinnen."
)

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Wenn der alte Preis an etwas Unbeobachtetem hing (Endogenität)")
st.markdown(
    "Ein eigenes, einfaches Modell: Absatz = 2 − Preis + **Signal** + Rauschen; der beste feste Preis ist 1. Wer früher die Preise gesetzt hat, sah das Signal (etwa eine volle Voranfrageliste) und ging "
    "mit dem Preis mit, mit der Stärke κ (1 = seine beste Reaktion), dazu eine eigene Schwankung. Die Auswertung sieht nur Preise und Absätze."
)
s1, s2, s3 = st.columns(3)
kend = s1.slider("Kopplung κ", *bounds("kend_slider"), step=0.05, key="kend_slider", help="0: Der alte Preis hatte mit dem Signal nichts zu tun.")
ss = s1.slider("Streuung des Signals", *bounds("ss_slider"), step=0.05, key="ss_slider")
se = s1.slider("eigene Preisschwankung", *bounds("se_slider"), step=0.01, key="se_slider", help="Streuung der Preise, die nicht vom Signal kommt.")
p0 = s2.slider("alter mittlerer Preis", *bounds("p0_slider"), step=0.05, key="p0_slider")
delta = s2.slider("Geloster Preisstoß ±δ", *bounds("delta_slider"), step=0.01, key="delta_slider", help="Je Periode ein zufällig gewähltes Plus oder Minus δ auf den Preis.")
n = s2.select_slider("Beobachtungen n", C.END_N, key="n_select")
auswertung = s3.radio("Auswertung", C.AUSWERTUNGEN, format_func=C.AUSWERTUNG_NAMEN.get, key="auswertung_radio")
regel = s3.radio("Preisregel", C.REGELN_END, format_func=C.REGEL_END_NAMEN.get, key="regel_radio")
kend, ss, se, p0, delta, n = float(kend), float(ss), float(se), float(p0), float(delta), int(n)

end = _endogen(kend, ss, se, p0, delta, n, auswertung, regel)
_verdikt(ev.verdict_endogen(auswertung, delta, kend, end["grenz"], end["r2"], end["steigung"], end["verlust"], end["alt"], end["kosten"], n))
e = st.columns(4)
e[0].metric("R² (Anteil der Preisvarianz aus dem Signal)", "–" if end["r2"] is None else ev.zahl(end["r2"], 2))
e[1].metric("Grenzwert der Regressionssteigung", "–" if end["grenz"] is None else ev.mit_vorzeichen(end["grenz"]), help="Wohin die gewöhnliche Regression mit immer mehr Daten läuft. Wahr ist −1.")
e[2].metric("Verlust beim gewählten Preis", "–" if end["verlust"] is None else _p(end["verlust"], 2), help=f"Gegen den besten festen Preis; Median über {C.END_LIVE_LAEUFE} Wiederholungen.")
e[3].metric("Verlust beim alten Preis („nie ändern“)", _p(end["alt"], 2))
st.plotly_chart(V.build_endogen(end["punkte"], end["gerade"], end["preis"]), width="stretch", key="endogen_chart")
mehr = E.mehr_der_alten_regel(kend, ss, se, p0)      # ohne den Preisstoß: der gehört zum Versuch, nicht zur früheren Preissetzung
st.caption(
    f"Gezeigt ist eine Wiederholung (höchstens 600 Punkte). Kosten des Preisstoßes: {_p(end['kosten'], 2)} je Periode. Der frühere, auf das Signal reagierende Preis selbst erlöst bei diesen Einstellungen "
    f"(ohne Preisstoß) {ev.mit_vorzeichen(mehr)} % gegenüber dem besten festen Preis; „Verlust“ ist hier immer gegen den besten festen Preis gerechnet."
)

hilfen = {z["n"]: z for z in tabellen["hilfen"]}
st.markdown("**Was hilft?** (eingefroren: κ = 1, Signal 0,2, Schwankung 0,05, alter Preis 0,8; Median-Verlust über 1 000 Läufe, Standardregel)")
HILFEN = (("nur Regression", "–", "regression"), ("Preis nie ändern", "–", "nie_aendern"), ("geloster Stoß ±0,05, nur diese Variation auswerten", "0,25 %", "stoss_0.05"),
          ("geloster Stoß ±0,1, ebenso", "1,00 %", "stoss_0.1"), ("geloster Stoß ±0,1, aber gewöhnliche Regression", "1,00 %", "stoss_0.1_regression"),
          ("Signal mitgemessen, Zuverlässigkeit 0,9", "Messung", "signal_0.9"), ("Signal mitgemessen, Zuverlässigkeit 0,99", "Messung", "signal_0.99"))
_tabelle([{"Mittel": name, "Kosten je Periode": kosten, **{f"n = {k}": _p(hilfen[k][schluessel], 2) for k in (200, 1000, 5000)}} for name, kosten, schluessel in HILFEN])
st.markdown(
    f"Wird das Signal mitgemessen, kommt es auf die Messgüte an. **Zuverlässigkeit** ist der Anteil der Varianz der Messung, der vom wahren Signal kommt (Var(Signal) / Var(Messung)). "
    f"Bei Zuverlässigkeit 0,99 sind es bei 1 000 Beobachtungen {_p(hilfen[1000]['signal_0.99'], 2)} Verlust, bei 0,9 bleibt die Steigung bei {ev.zahl(hilfen[1000]['signal_0.9_steigung'], 2)} und der Verlust bei "
    f"{_p(hilfen[1000]['signal_0.9'], 0)} (Standardregel; der Preis läuft an die Obergrenze {ev.zahl(C.END_PREISGRENZEN[1], 1)}). Die vorsichtige Regel verliert bei 0,9 hier {_p(hilfen[1000]['signal_0.9_vorsichtig'], 2)}: "
    f"Ihre Grenze liegt bei diesen Einstellungen (Preis {ev.zahl(hilfen[1000]['signal_0.9_vorsichtig_preis'], 2)}) zufällig nahe am besten Preis 1. Güten dazwischen sind nicht gemessen. Ein gelostes ±δ wirkt hier wie ein "
    "Instrument (was ein Instrument verlangt, zeigt die Demo `instrumente-demo`)."
)
st.markdown("**Mehr Daten?** (Signal 0,2, Schwankung 0,05, alter Preis 0,8; Median-Verlust)")
_tabelle([{"κ": ev.zahl(z["kappa"], 2), "Beobachtungen": z["n"], "Läufe": z["laeufe"], "Standardregel": _p(z["standard"], 2), "vorsichtig": _p(z["vorsichtig"], 2),
           "steigende Gerade": _p(z["steigend"], 0)} for z in tabellen["menge"]])
raster = tabellen["end_raster"]
st.markdown("**Über 1 000 Zufallsaufgaben** (κ 0 bis 1,5, Signal 0,05 bis 0,4, Schwankung 0,01 bis 0,2, alter Preis 0,7 bis 1,3; Rauschen 0,05 bis 0,3)")
REGEL_NAMEN = {"standard": "Standardregel", "vorsichtig": "vorsichtig", "nie": "Preis nie ändern"}
links, rechts = st.columns(2)
links.markdown("Unendlich viele Daten:")
links.dataframe([{"Preisregel": REGEL_NAMEN[z["regel"]], "Median-Verlust": _p(z["median"], 2), "Aufgaben über 5 %": _p(z["ueber5"]), "über 20 %": _p(z["ueber20"])}
                 for z in raster["grenzwert"]], hide_index=True, width="stretch")
rechts.markdown("500 Beobachtungen, 100 Läufe je Aufgabe:")
NAMEN_ENDLICH = {"regression_standard": "Regression, Standardregel", "regression_vorsichtig": "Regression, vorsichtig", "stoss_fest": "Preisstoß ±0,05",
                 "stoss_abgestimmt": "Preisstoß abgestimmt", "nie": "Preis nie ändern"}
rechts.dataframe([{"Mittel": NAMEN_ENDLICH[z["name"]] + (f" (±{ev.zahl(z['delta'], 2)})" if z["name"] == "stoss_abgestimmt" else ""), "Median-Verlust": _p(z["median"], 2),
                   "Aufgaben über 5 %": _p(z["ueber5"]), "Mehrertrag im Minus": _p(z["im_minus"], 0)} for z in raster["endlich"]], hide_index=True, width="stretch")
st.caption(
    "„Median-Verlust“ ist der Median über die Aufgaben (bei endlichen Daten: je Aufgabe der Mittelwert über die Läufe). „Mehrertrag im Minus“: Über 5 000 Perioden bringt das Mittel nach Abzug der Stoßkosten weniger als „Preis nie ändern“. "
    "Die Stoßgröße wurde auf 300 getrennten Aufgaben gewählt."
)
st.markdown("**Wie oft steigt die Gerade?** Das hängt davon ab, welche Aufgaben man zulässt (κ jeweils gleichverteilt 0 bis 1,5, Signal und Schwankung gleichverteilt im Bereich; Grenzwert):")
_tabelle([{"Streuung des Signals": f"{ev.zahl(s[0], 2)} bis {ev.zahl(s[1], 2)}", "eigene Schwankung": f"{ev.zahl(f[0], 2)} bis {ev.zahl(f[1], 2)}", "steigende Gerade": _p(a, 0)}
          for s, f, a in _vorzeichen()])
logit, logit_alt = _logit()
with st.expander("Gegenprobe mit Logit-Nachfrage (Grenzwert)"):
    st.markdown(
        "Buchungswahrscheinlichkeit logistisch in 2 + Signal − 2·Preis (Signal-Streuung 0,5, eigene Schwankung 0,03, alter Preis im Mittel 1). Ohne Kopplung ist die geschätzte Steigung flacher als −2, "
        f"der Preis aber richtig. Zum Vergleich: Beim alten Preis 0,8 gingen {_p(logit_alt, 2)} verloren."
    )
    _tabelle([{"κ": ev.zahl(k, 2), "geschätzte Steigung (wahr −2)": ev.mit_vorzeichen(b), "Verlust Standardpreis": _p(v, 2), "Verlust beim alten Preis": _p(a, 2)} for k, b, v, a in logit])

st.markdown("---")

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was hier gilt, wenn sie nicht stimmt |
|---|---|
| Die Modellform ist richtig, nur zwei Zahlen sind unbekannt | Nicht gemessen. Aus der Literatur: Bei gleichbleibender Nachfrage kann schon eine Gerade als Modell, an die neuesten Daten angepasst und mit gezieltem Ausprobieren, unter einer Bedingung an die Nachfragekurve zum erlösbesten Preis führen (Besbes und Zeevi, Theorem 1). |
| Die Nachfrage bleibt gleich | Nicht gemessen. |
| Nichtbuchungen sind sichtbar | Nicht gemessen. Wer nur Buchungen sieht, kann eine Nichtbuchung nicht von einer ausgebliebenen Anfrage unterscheiden; ist die Anfragewahrscheinlichkeit unbekannt, muss sie mitgeschätzt werden. |
| Die Anfragewahrscheinlichkeit ist bekannt | Nicht gemessen. |
| Ein Anbieter | Zwei lernende Anbieter im Wettbewerb sind Thema der Demo `algorithmische-kollusion-demo`. |
| Experiment 4 ohne Bestandsgrenze und ohne laufende Schleife | Nicht gemessen, ob knapper Bestand auch dort hilft. |
| Gierig oder festes Abwechseln | Thompson Sampling, UCB und bayessche Regeln sind nicht gemessen. Das Lernen mit festen, unabhängigen Quoten zeigt die Demo `bandit-demo`. |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(ANNAHMEN_MARKDOWN)

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/preise-lernen-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist eine Abfahrt mit $C$ Slots, die immer wieder stattfindet; die Buchungswahrscheinlichkeit $q_{\alpha,\beta}(p)$ hängt vom Preis ab, ihre beiden Zahlen sind unbekannt. Gesucht ist vor jeder Abfahrt eine Preisregel, und gemessen wird, wie weit die gelernte Regel hinter der besten bei bekannter Nachfrage liegt.

| Symbol | Bedeutung |
|---|---|
| $C$, $T$, $\lambda$ | Slots je Abfahrt, Perioden je Abfahrt, Anfragewahrscheinlichkeit je Periode |
| $p$ | Preis |
| $q_{\alpha,\beta}(p)$ | Wahrscheinlichkeit, dass eine Anfrage zum Preis p bucht; α ist das Niveau, β die Preisempfindlichkeit |
| $n_p$, $k_p$ | Zahl der Anfragen und der Buchungen beim Preis p |
| $\hat q(p)$ | geschätzte Wahrscheinlichkeit, in einer Periode zum Preis p zu verkaufen |
| $V_t(x)$ | erwarteter Erlös mit t restlichen Perioden und x freien Slots, nach der Schätzung |
| $\kappa$ | Stärke des Experimentierens; in Experiment 4 dagegen die Stärke, mit der der alte Preis dem Signal folgte |
| $s$ | Nummer der Abfahrt; in Experiment 4 dagegen das unbeobachtete Nachfragesignal |
| $D$, $a$, $b$ | Experiment 4: Absatz, Niveau und Preiswirkung der linearen Nachfrage |
| $R^2$ | Experiment 4: Anteil der Preisvarianz, der vom Signal kommt |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/preise-lernen-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben:** Eine Abfahrt mit C Slots und T = 20 Perioden, je Periode mit Wahrscheinlichkeit λ = 0,8 eine Anfrage, 46 Preise von 0,5 bis 5,0. Die Anfrage bucht zum Preis p mit Wahrscheinlichkeit

$$q_{\alpha,\beta}(p) = \frac{1}{1 + e^{-(\alpha - \beta p)}}$$

α und β sind unbekannt.

**Schätzer** nach s Abfahrten, mit $n_p$ Anfragen und $k_p$ Buchungen beim Preis p:

$$(\hat\alpha, \hat\beta) = \arg\max_{\alpha, \beta} \; \sum_p \bigl[k_p \log q_{\alpha,\beta}(p) + (n_p - k_p)\log(1 - q_{\alpha,\beta}(p))\bigr] - \frac{\alpha^2 + (\beta - 0{,}5)^2}{2 \cdot 10^2}$$

mit $\alpha \in [-5, 12]$ und $\beta \in [0{,}05; 6]$.

**Gierige Preistabelle:** mit $\hat q(p) = \lambda\, q_{\hat\alpha,\hat\beta}(p)$, $V_0(x) = 0$, $V_t(0) = 0$ die Rekursion

$$V_t(x) = V_{t-1}(x) + \max_{p} \; \hat q(p)\,\bigl(p - (V_{t-1}(x) - V_{t-1}(x-1))\bigr)$$

**Ein Preis je Abfahrt:** $p \cdot \mathbb{E}[\min(C, X)]$ mit $X \sim \mathrm{Bin}(T, \hat q(p))$ maximieren. Bei C = T sind beide Regeln gleich.

**Erzwungenes Experimentieren:** in Abfahrt s alle Preise der Regel um $\pm\kappa\, s^{-1/4}$ verschieben (abwechselnd, gerundet auf 0,10).

**Experiment 4:** $D = a - b p + s + \varepsilon$ und $p = p_0 + \frac{\kappa}{2b} s + \eta$ (dazu beim Preisstoß $\pm\delta$). Für die Regression von D auf p gilt im Grenzwert vieler Daten

$$\frac{\mathrm{cov}(p, D)}{\mathrm{var}(p)} = -b\,\Bigl(1 - \frac{2 R^2}{\kappa}\Bigr), \qquad R^2 = \frac{(\kappa/2b)^2\sigma_s^2}{\mathrm{var}(p)}$$

(Standardrechnung zur ausgelassenen Variablen, hier selbst hergeleitet; für κ = 0 ist die Steigung −b). Die Gerade steigt, wenn $R^2 > \kappa/2$. Ein gelostes ±δ kostet je Periode $b\,\delta^2$.

**Literatur** (in Klammern: was davon gelesen wurde)
* A. den Boer, Dissertation, VU Amsterdam 2013, Proposition 3.1: Bei normalverteilter Nachfrage mit fester Streuung, linearer erwarteter Nachfrage, einem festen Preisintervall und ohne Bestandsgrenze konvergiert der gierige Preis mit **positiver**, womöglich sehr kleiner Wahrscheinlichkeit nicht zum optimalen (gelesen: Abschnitt 3.3.1).
* A. den Boer und B. Zwart, Management Science 60(3), 2014, 770–783: eine langsam schrumpfende Sperrzone um den bisherigen Durchschnittspreis macht das Verfahren für eine große Klasse von Nachfragemodellen stark konsistent, ohne Bestandsgrenze (gelesen: Abschnitte 1 und 3, Proposition 3 und Theorem 1). Diese Regel ist hier nicht nachgebaut: Die Demo verschiebt jede Abfahrt die ganze Regel abwechselnd um ±κ·s^(−1/4); die gemessenen Kosten gelten für diese Verschiebung.
* A. den Boer und B. Zwart, Dynamic pricing and learning with finite inventories, Operations Research 63(4), 2015, 965–978: Bei endlichem Bestand C, Saisons aus S Perioden mit 1 < C < S und richtiger Modellform erreicht gieriges Preissetzen **mit einer kleinen Änderung** (fehlt es an Preisstreuung, wird in bestimmten Zuständen vom gierigen Preis abgewichen) ein Regret von höchstens der Ordnung log² der Saisonzahl (gelesen: Einleitung und Abschnitt 3, Theorem 2). Diese Änderung ist hier nicht nachgebaut; die App zeigt die gierige Regel und eine eigene Verschiebung (Experiment 3).
* O. Besbes und A. Zeevi, On the (surprising) sufficiency of linear models for dynamic pricing with demand learning, Management Science 61(4), 2015, 723–739: Bei gleichbleibender Nachfrage führt ein Verfahren, das eine Gerade an die jeweils neuesten Daten anpasst und dabei in passend abgestimmtem Maß gezielt ausprobiert, unter einer Bedingung an die Nachfragekurve zum erlösbesten Preis, auch wenn die wahre Kurve keine Gerade ist (gelesen: Arbeitsfassung 2012-3, Abschnitte 1 bis 3, Theoreme 1 und 2).
* D. Bertsimas und N. Kallus, arXiv:1605.02347: Aus beobachteten Preisen und Absätzen allein ist der beste Preis im Allgemeinen nicht bestimmbar, auch wenn ein lineares Modell die Daten perfekt beschreibt (gelesen: Einleitung, Beispiel 1, Theorem 1).
        """
    )

sync_query_params({"c_slider": slots, "klasse_radio": klasse, "nstart_slider": nstart, "kappa_select": kappa, "alpha_slider": alpha, "beta_slider": beta,
                   "seed_input": seed, "e3c_radio": e3c, "e3kappa_radio": e3k, "kend_slider": kend, "se_slider": se, "ss_slider": ss, "p0_slider": p0,
                   "delta_slider": delta, "n_select": n, "auswertung_radio": auswertung, "regel_radio": regel})

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

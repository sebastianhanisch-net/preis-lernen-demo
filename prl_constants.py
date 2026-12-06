"""Konstanten: Modell, Regler-Grenzen, Setzungen, Messreihen-Einstellungen, Farben und Presets."""

import numpy as np

# --- Modell (erfundene Daten) -----------------------------------------------------------------------------------------------------------------
PREIS_MIN, PREIS_SCHRITT, PREIS_ANZAHL = 0.5, 0.1, 46
PREISE = np.round(PREIS_MIN + PREIS_SCHRITT * np.arange(PREIS_ANZAHL), 10)      # 0,5 bis 5,0
PERIODEN = 20                                            # T: Perioden je Abfahrt
LAM = 0.8                                                # Anfragewahrscheinlichkeit je Periode
ALPHA, BETA = 3.0, 1.0                                   # Basisfall der Logit-Zahlungsbereitschaft
OHNE_GRENZE = PERIODEN                                   # C = T: die Bestandsgrenze kann nie binden

# --- Schätzer: Logit-Maximum-Likelihood mit schwacher Normalstrafe und Klemmen -----------------------------------------------------------------
PRIOR_A, PRIOR_B, PRIOR_SD = 0.0, 0.5, 10.0
A_MIN, A_MAX = -5.0, 12.0
B_MIN, B_MAX = 0.05, 6.0

# --- Startphase -------------------------------------------------------------------------------------------------------------------------------
START_INDEX_MIN, START_INDEX_MAX = 9, 36                 # Preisstufen 9 bis 36: Preise 1,4 bis 4,1
SCHEMATA = ("unabhaengig", "verschieden")

# --- Regler -----------------------------------------------------------------------------------------------------------------------------------
C_MIN, C_MAX, DEFAULT_C = 1, PERIODEN, PERIODEN
KLASSEN = ("tabelle", "einpreis")
KLASSE_NAMEN = {"tabelle": "Preistabelle", "einpreis": "ein Preis je Abfahrt"}
NSTART_MIN, NSTART_MAX, DEFAULT_NSTART = 2, 20, 2
ALPHA_MIN, ALPHA_MAX, ALPHA_SCHRITT = 2.0, 4.0, 0.5      # mit den Beta-Grenzen liegt der beste Preis ohne Grenze zwischen 1,0 und 4,3
BETA_MIN, BETA_MAX, BETA_SCHRITT = 0.75, 2.0, 0.25
KAPPAS = (0.0, 0.25, 0.5, 1.0, 2.0)
KAPPA_STANDARD = 1.0
SEED_MAX, DEFAULT_SEED = 999999, 4
EXP3_C = (5, 20)

# --- Messungen --------------------------------------------------------------------------------------------------------------------------------
ABFAHRTEN = 400                                          # Horizont der App und der meisten Messreihen
ABFAHRTEN_LANG = 1600
LIVE_LAEUFE = 100
LAEUFE = 500
SCHWELLE_1, SCHWELLE_5 = 1.0, 5.0                        # „mehr als 1 % / 5 % unter der besten Regel derselben Klasse“
VERDIKT_SCHWELLE = 10.0                                  # Anteil, ab dem ein Verdikt von „bleiben hängen“ spricht

# --- Reiter Endogenität (lineares Modell D = a - b p + s + Rauschen) ---------------------------------------------------------------------------
END_A, END_B = 2.0, 1.0                                  # bester fester Preis 1, Erlös dort 1
END_RAUSCHEN = 0.1
END_PREISGRENZEN = (0.5, 1.5)                            # Setzung der Standardregel; der Verlust an der Obergrenze folgt daraus
END_KAPPA_MIN, END_KAPPA_MAX, DEFAULT_KAPPA_END = 0.0, 1.5, 0.05
END_SS_MIN, END_SS_MAX, DEFAULT_SS = 0.05, 0.4, 0.2
END_SE_MIN, END_SE_MAX, DEFAULT_SE = 0.01, 0.2, 0.05
END_P0_MIN, END_P0_MAX, DEFAULT_P0 = 0.7, 1.3, 0.8
END_DELTA_MIN, END_DELTA_MAX, DEFAULT_DELTA = 0.0, 0.2, 0.0
END_N = (50, 200, 500, 1000, 5000)
DEFAULT_N = 1000
AUSWERTUNGEN = ("alle", "stoss")
AUSWERTUNG_NAMEN = {"alle": "alle Preise (gewöhnliche Regression)", "stoss": "nur den gelosten Preisstoß"}
REGELN_END = ("standard", "vorsichtig")
REGEL_END_NAMEN = {"standard": "Standard (Preis aus der Geraden, 0,5 bis 1,5)", "vorsichtig": "vorsichtig (nur nahe am alten Preis)"}
END_LIVE_LAEUFE = 200
END_SEED = 9301

# --- Farben -----------------------------------------------------------------------------------------------------------------------------------
FARBE_WAHR = "#222222"
FARBE_SCHAETZUNG = "#c0504d"
FARBE_PREIS = "#4c78a8"
FARBE_BAND = "rgba(76,120,168,0.18)"
FARBE_1 = "#4c78a8"
FARBE_5 = "#e8853a"
FARBE_PUNKTE = "rgba(110,110,110,0.55)"

# --- Presets ----------------------------------------------------------------------------------------------------------------------------------
# Nicht genannte Einstellungen stehen auf dem Standard (prl_presets.SETTING_SPECS).
PRESETS = {
    "Ohne Grenze": {"c": 20},
    "Knapper Bestand": {"c": 5},
    "Ein Preis je Abfahrt": {"c": 5, "klasse": "einpreis"},
    "Lange Startphase": {"c": 20, "nstart": 20},
    "Experimentieren": {"c": 20, "kappa": 0.5},
    "Gekoppelter Preis": {"kappa_end": 1.0},
}
PRESET_HELP = {
    "Ohne Grenze": "20 Slots bei 20 Perioden: die Grenze bindet nie. 2 Startabfahrten, gieriges Preissetzen.",
    "Knapper Bestand": "5 Slots, Preistabelle: der Preis ändert sich während der Abfahrt.",
    "Ein Preis je Abfahrt": "5 Slots, aber je Abfahrt nur ein Preis.",
    "Lange Startphase": "Ohne Grenze mit 20 statt 2 Startabfahrten mit zufälligem Preis.",
    "Experimentieren": "Ohne Grenze, Preis abwechselnd um ±κ·s^(−1/4) verschoben, κ = 0,5 (auf getrennten Läufen gewählt).",
    "Gekoppelter Preis": "Stellt den Abschnitt zur Endogenität weiter unten ein: Der alte Preis hing an einem Signal, das die Auswertung nicht sieht (κ = 1).",
}
PRESET_ENDOGEN = "Gekoppelter Preis"

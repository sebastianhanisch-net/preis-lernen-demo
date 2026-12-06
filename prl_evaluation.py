"""Kennzahlen, Auswahl der Tabellenzeilen und die Verdikte (reine Funktionen: Zahlen hinein, (Art, Text) hinaus)."""

import json
import math
from pathlib import Path

import numpy as np

import prl_constants as C
import prl_endogen as E
import prl_politik as P
from prl_lernen import Fall, lernlauf

DATEI = Path(__file__).resolve().parent / "prl_tabellen.json"


# --- Zahlen schreiben ---------------------------------------------------------------------------------------------------------------------------

def zahl(x, stellen: int = 1) -> str:
    """Deutsche Schreibweise mit Dezimalkomma; eine gerundete Null ohne Minuszeichen."""
    x = float(x)
    if round(x, stellen) == 0:
        x = 0.0
    return f"{x:.{stellen}f}".replace(".", ",")


def mit_vorzeichen(x, stellen: int = 2) -> str:
    text = zahl(x, stellen)
    return text if text.startswith("-") or float(text.replace(",", ".")) == 0 else "+" + text


def lade_tabellen() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


# --- Welche eingefrorene Zeile passt zur Einstellung? --------------------------------------------------------------------------------------------

def ist_basis(alpha: float, beta: float) -> bool:
    return abs(alpha - C.ALPHA) < 1e-9 and abs(beta - C.BETA) < 1e-9


def zeile_start(tabellen: dict, nstart: int, alpha: float, beta: float):
    """Ohne Grenze, 500 Läufe: nur für den Basisfall und die gemessenen Startumfänge."""
    if not ist_basis(alpha, beta):
        return None
    return next((z for z in tabellen["start"] if z["nstart"] == nstart), None)


def zeile_bestand(tabellen: dict, slots: int, klasse: str, nstart: int, alpha: float, beta: float):
    """Bestandsraster, 500 Läufe: gemessen mit 2 Startabfahrten im Basisfall."""
    if not ist_basis(alpha, beta) or nstart != C.DEFAULT_NSTART:
        return None
    return tabellen["bestand" if klasse == "tabelle" else "einpreis"].get(str(slots))


def zeile_zwang(tabellen: dict, slots: int, kappa: float, nstart: int, alpha: float, beta: float):
    if not ist_basis(alpha, beta) or nstart != C.DEFAULT_NSTART:
        return None
    return next((z for z in tabellen["zwang"] if z["c"] == slots and abs(z["kappa"] - kappa) < 1e-9), None)


# --- Läufe ----------------------------------------------------------------------------------------------------------------------------------------

def einzellauf(fall: Fall, seed: int):
    """Der erste Lauf des Stapels mit diesem Zufalls-Seed, mit dem Verlauf je Abfahrt."""
    return lernlauf(fall, seed, 1, C.ABFAHRTEN, mit_verlauf=True)


def stapel_kennzahlen(e) -> dict:
    """Was die App aus einem Stapel von Läufen braucht (klein genug für den Cache)."""
    s = e.abfahrten
    kurve = [[k, e.anteil(k, C.SCHWELLE_1), e.anteil(k, C.SCHWELLE_5)] for k in range(e.fall.nstart, s + 1)]
    return {"u1": e.anteil(s, C.SCHWELLE_1), "u5": e.anteil(s, C.SCHWELLE_5), "regret": float(e.regret.mean()), "spanne": float(e.spanne.mean()),
            "laeufe": int(e.regret.size), "kurve": kurve, "regrets": e.regret.copy()}


def anteil_se(u: float, laeufe: int) -> float:
    """Standardfehler eines Anteils in Prozentpunkten."""
    return math.sqrt(max(u, 0.0) * max(100.0 - u, 0.0) / laeufe)


def optimum(fall: Fall) -> dict:
    """Beste Regel bei bekannter Nachfrage: erster Preis, Erlös, Erlös der Preistabelle und die im Mittel gebuchten Slots ohne Grenze."""
    q = P.verkaufswahrscheinlichkeit(fall.alpha, fall.beta)
    regel = P.beste_regel(q, fall.slots, fall.klasse)
    erster = int(regel[0] if regel.ndim == 1 else regel[0, 0, fall.slots - 1])
    erloes = float(P.bewerte(regel, q, fall.slots)[0])
    tabelle = float(P.bewerte(P.beste_regel(q, fall.slots, "tabelle"), q, fall.slots)[0])
    frei = P.beste_regel(q, C.OHNE_GRENZE, "tabelle")[0]
    return {"preis": float(C.PREISE[erster]), "erloes": erloes, "erloes_tabelle": tabelle, "abstand": 100.0 * (1.0 - erloes / tabelle),
            "preis_ohne_grenze": float(C.PREISE[frei]), "buchungen_ohne_grenze": float(C.PERIODEN * q[0, frei])}


def pruefe_lauf(e) -> str | None:
    """Unabhängige Plausibilitätsprüfung eines Einzellaufs; None, wenn alles passt."""
    if e.verlauf["verkauft"].max() > e.fall.slots:
        return "mehr Slots gebucht als vorhanden"
    if np.nanmin(e.verlust) < -1e-6 or e.verlauf["verlust_benutzt"].min() < -1e-6:
        return "eine Regel ist besser als die beste Regel bei bekannter Nachfrage"
    if (e.s > e.n).any():
        return "mehr Buchungen als Anfragen"
    return None


def endogen_live(kappa: float, ss: float, se: float, p0: float, delta: float, n: int, auswertung: str, regel: str, seed: int) -> dict:
    """200 Wiederholungen mit n Beobachtungen, dazu die Punkte und die Gerade der ersten Wiederholung."""
    p, d, _, stoss = E.daten(E.ziehe(seed, C.END_LIVE_LAEUFE, n), kappa, ss, se, p0, delta=delta)
    erg = {"alt": float(E.verlust(p0)), "kosten": E.stosskosten(delta), "grenz": E.grenzsteigung(kappa, ss, se, delta=delta),
           "r2": E.r_quadrat(kappa, ss, se, delta), "punkte": (p[0, :600].copy(), d[0, :600].copy())}
    if auswertung == "stoss" and delta <= 0:
        return {**erg, "steigung": None, "verlust": None, "steigend": None, "gerade": None, "preis": None}
    achse, steig, preis = E.auswerten(p, d, stoss, auswertung, regel)
    return {**erg, "steigung": float(np.median(steig)), "verlust": float(np.median(E.verlust(preis))), "steigend": float(100 * np.mean(steig >= 0)),
            "gerade": (float(achse[0]), float(steig[0])), "preis": float(preis[0])}


# --- Verdikte ---------------------------------------------------------------------------------------------------------------------------------------

def _nahe_schwelle(u: float, laeufe: int) -> str:
    se = anteil_se(u, laeufe)
    if se > 0 and abs(u - C.VERDIKT_SCHWELLE) <= 2 * se:
        return f" Der Anteil liegt innerhalb von zwei Standardfehlern an der Schwelle {zahl(C.VERDIKT_SCHWELLE, 0)} %; bei {laeufe} Läufen ist die Einordnung nicht sicher."
    return ""


def _regel_name(klasse: str, slots: int) -> str:
    if slots >= C.PERIODEN:
        return "dem besten Preis"
    return "der besten Preistabelle" if klasse == "tabelle" else "dem besten Einzelpreis"


def verdict_einzel(verlust: float, slots: int, klasse: str, abfahrten: int, kappa: float = 0.0):
    """Ein Lauf ist ein Lauf: nur sein Verlust, nie eine Quote."""
    art = "warning" if verlust > C.SCHWELLE_1 else "success"
    # die Wiederholungen der Experimente 1 und 2 rechnen gierig
    haeufigkeit = "Häufigkeiten mit Experimentieren zeigt Experiment 3." if kappa > 0 else "wie oft, zeigen die Wiederholungen unten."
    return art, (f"Dieser Lauf: Nach {abfahrten} Abfahrten liegt die geschätzte Regel **{zahl(verlust, 1)} %** unter {_regel_name(klasse, slots)}. "
                 f"Ein anderer Zufalls-Seed kann anders ausgehen{'. ' if kappa > 0 else '; '}{haeufigkeit}")


def verdict_haengen(u: float, f: float, regret: float, nstart: int, abfahrten: int, laeufe: int, quelle: str):
    """Experiment 1: ohne Bestandsgrenze."""
    if u >= C.VERDIKT_SCHWELLE:
        art = "warning"
        text = (f"Ohne Bestandsgrenze, {nstart} Startabfahrten: **{zahl(u)} %** der Läufe liegen nach {abfahrten} Abfahrten mehr als 1 % unter dem Erlös beim besten Preis "
                f"({zahl(f)} % mehr als 5 %); das Regret im Mittel ist {zahl(regret, 2)} %.")
    else:
        art = "success"
        text = (f"Ohne Bestandsgrenze, {nstart} Startabfahrten: Nach {abfahrten} Abfahrten liegen **{zahl(u)} %** der Läufe mehr als 1 % unter dem Erlös beim besten Preis "
                f"({zahl(f)} % mehr als 5 %); das Regret im Mittel ist {zahl(regret, 2)} %.")
    return art, text + f" ({laeufe} Läufe, {quelle}.)" + _nahe_schwelle(u, laeufe)


def verdict_bestand(slots: int, klasse: str, u: float, f: float, abstand: float, buchungen: float, nstart: int, abfahrten: int, laeufe: int, quelle: str):
    """Experiment 2: der Bestandsregler."""
    stand = f"({nstart} Startabfahrten, {abfahrten} Abfahrten, {laeufe} Läufe, {quelle}.)"
    if slots >= C.PERIODEN:
        art = "warning" if u >= C.VERDIKT_SCHWELLE else "info"
        return art, (f"Keine Bestandsgrenze (C = {slots} bei {C.PERIODEN} Perioden): Der Preis ändert sich innerhalb der Abfahrt nicht. **{zahl(u)} %** der Läufe liegen am Ende mehr als "
                     f"1 % unter dem besten Preis ({zahl(f)} % mehr als 5 %). {stand}") + _nahe_schwelle(u, laeufe)
    if klasse == "einpreis":
        art = "warning" if u >= C.VERDIKT_SCHWELLE else "success"
        return art, (f"Mit einem Preis je Abfahrt (C = {slots}) bleiben **{zahl(u)} %** der Läufe mehr als 1 % unter dem besten Einzelpreis ({zahl(f)} % mehr als 5 %). "
                     f"Dieser Bezug liegt selbst {zahl(abstand)} % unter der besten Preistabelle. {stand}") + _nahe_schwelle(u, laeufe)
    if u < C.VERDIKT_SCHWELLE:
        return "success", (f"Bestand und Preistabelle (C = {slots}): nur **{zahl(u)} %** der Läufe bleiben mehr als 1 % unter der besten Preistabelle hängen "
                           f"({zahl(f)} % mehr als 5 %). {stand}") + _nahe_schwelle(u, laeufe)
    return "warning", (f"Mit C = {slots} und Preistabelle bleiben **{zahl(u)} %** der Läufe mehr als 1 % unter der besten Preistabelle ({zahl(f)} % mehr als 5 %). "
                       f"Ohne Grenze würden beim besten Preis im Mittel {zahl(buchungen)} Slots je Abfahrt gebucht. {stand}") + _nahe_schwelle(u, laeufe)


def verdict_zwang(kappa: float, slots: int, spart: float, spart_se: float, u5_mit: float, u5_ohne: float, nstart: int, laeufe: int, quelle: str):
    """Experiment 3: gepaarte Differenz des Regrets, gierig minus Experimentieren (positiv: Experimentieren spart)."""
    wo = f"C = {slots}" + (" (keine Grenze)" if slots >= C.PERIODEN else "")
    stand = f"({wo}, Preistabelle, abwechselnd um ±κ·s^(−1/4) verschoben, {nstart} Startabfahrten, {C.ABFAHRTEN} Abfahrten, {laeufe} Läufe, {quelle}.)"
    if kappa == 0:
        return "info", f"κ = 0 ist die gierige Regel selbst: nichts zu vergleichen. {stand}"
    anteile = f" Läufe, die am Ende mehr als 5 % unter der besten Regel liegen: {zahl(u5_mit)} % mit, {zahl(u5_ohne)} % ohne Experimentieren."
    stellen = 3 if spart_se < 0.01 else 2          # sehr kleine Differenzen nicht als 0,00 zeigen
    if abs(spart) <= 2 * spart_se:
        return "info", (f"κ = {zahl(kappa, 2)}: **Kein belastbarer Unterschied** beim Regret bei dieser Wiederholungszahl (Differenz {mit_vorzeichen(spart, stellen)} Punkte, Standardfehler "
                        f"{zahl(spart_se, stellen)}).{anteile} {stand}")
    if spart > 0:
        return "success", (f"κ = {zahl(kappa, 2)}: Experimentieren **spart {zahl(spart, stellen)} Punkte** Regret (Standardfehler {zahl(spart_se, stellen)}).{anteile} {stand}")
    return "warning", (f"κ = {zahl(kappa, 2)}: Experimentieren **kostet {zahl(-spart, stellen)} Punkte** Regret (Standardfehler {zahl(spart_se, stellen)}).{anteile} {stand}")


def verdict_endogen(auswertung: str, delta: float, kappa: float, grenz, r2, steigung, verlust, alt: float, kosten: float, n: int):
    """Reiter Endogenität. Jedes Verdikt mit Preisverlust nennt den Verlust beim alten Preis dazu."""
    if auswertung == "stoss":
        if delta <= 0:
            return "warning", "Ohne Preisstoß (δ = 0) gibt es keine geloste Variation, die man allein auswerten könnte. Stellen Sie δ größer als 0 ein."
        text = (f"Nur den Stoß ausgewertet: Steigung **{zahl(steigung, 2)}** (wahr −1; Median über {C.END_LIVE_LAEUFE} Wiederholungen mit {n} Beobachtungen), Kosten {zahl(kosten, 2)} % je Periode. "
                f"Verlust {zahl(verlust, 2)} %, beim alten Preis {zahl(alt, 2)} %.")
        if verlust >= alt:
            return "warning", text + " Das ist hier **nicht besser als nichts ändern**."
        if kosten > alt - verlust:
            return "info", text + (" Während des Versuchs kostet der Stoß je Periode mehr, als der neue Preis je Periode einbringt; ob sich das lohnt, "
                                   "hängt daran, wie lange der Preis danach gilt.")
        return "success", text
    if grenz is None:
        return "warning", "Der Preis hat nicht geschwankt: Eine Regression ist nicht möglich."
    folge = f" Verlust {zahl(verlust, 2)} % (Median bei {n} Beobachtungen), beim alten Preis {zahl(alt, 2)} %."
    if grenz > 1e-9:
        return "warning", (f"**Die geschätzte Nachfrage steigt mit dem Preis** (Grenzwert bei vielen Daten; R² = {zahl(r2, 2)} > κ/2 = {zahl(kappa / 2, 3)}). Mehr Daten ändern daran nichts: Der Grenzwert der Steigung ist "
                           f"{mit_vorzeichen(grenz)} statt −1.") + folge
    if grenz <= -1 + 0.05:
        return ("success" if verlust <= alt else "info"), f"**Hier verzerrt die Kopplung kaum:** Der Grenzwert der Steigung ist {zahl(grenz, 2)} (wahr −1)." + folge
    return ("warning" if verlust > alt else "info"), f"**Die Kurve ist zu flach:** Grenzwert der Steigung {zahl(grenz, 2)} statt −1; mehr Daten ändern daran nichts." + folge

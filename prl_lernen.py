"""Das Lernen über wiederholte Abfahrten: simulieren, beobachten, schätzen, neu bepreisen.

Je Abfahrt s eines Laufs werden 1 + 2 T Zufallszahlen aus dem eigenen Strom des Laufs verbraucht: eine für den Startpreis, T für die Anfragen,
T für die Buchungsentscheidungen. Alle Regeln, Bestände und Experimentierstärken sehen damit dieselben Anfragen."""

from dataclasses import dataclass

import numpy as np

import prl_blockrng as rng
import prl_constants as C
import prl_politik as P
import prl_schaetzer as S

JE_ABFAHRT = 1 + 2 * C.PERIODEN


def abfahrt(regel: np.ndarray, slots: int, u_anfrage: np.ndarray, u_buchung: np.ndarray, p_kauf: np.ndarray):
    """Eine Abfahrt je Lauf. Beobachtet wird jede Anfrage, solange Slots frei sind, mit Buchung oder Nichtbuchung.

    u_anfrage, u_buchung: (R, T); p_kauf: wahre Buchungswahrscheinlichkeit je Preis, (R, K). Rückgabe dict mit den neuen Zählungen n, s (je (R, K)),
    dem Preisindex der ersten Periode, der Preisspanne (höchster minus niedrigster verlangter Preis über die Anfragen) und den gebuchten Slots."""
    laeufe, perioden = u_anfrage.shape
    zeile = np.arange(laeufe)
    n = np.zeros((laeufe, C.PREIS_ANZAHL))
    s = np.zeros((laeufe, C.PREIS_ANZAHL))
    x = np.full(laeufe, slots)
    tief = np.full(laeufe, C.PREIS_ANZAHL)
    hoch = np.full(laeufe, -1)
    erster = None
    for t in range(perioden):
        j = P.preis_jetzt(regel, t, x)
        if erster is None:
            erster = np.array(j)
        anfrage = (x > 0) & (u_anfrage[:, t] < C.LAM)
        buchung = anfrage & (u_buchung[:, t] < p_kauf[zeile, j])
        n[zeile, j] += anfrage
        s[zeile, j] += buchung
        x = x - buchung
        tief = np.where(anfrage, np.minimum(tief, j), tief)
        hoch = np.where(anfrage, np.maximum(hoch, j), hoch)
    spanne = np.where(hoch >= 0, (hoch - tief) * C.PREIS_SCHRITT, 0.0)
    return {"n": n, "s": s, "erster": erster, "spanne": spanne, "verkauft": slots - x, "tief": tief, "hoch": hoch}


@dataclass(frozen=True)
class Fall:
    """Eine Einstellung des Lernens. alpha und beta dürfen je Lauf verschieden sein (Tupel oder Array der Länge R)."""
    slots: int = C.DEFAULT_C
    klasse: str = "tabelle"
    nstart: int = C.DEFAULT_NSTART
    alpha: object = C.ALPHA
    beta: object = C.BETA
    kappa: float = 0.0
    schema: str = "unabhaengig"


@dataclass
class Ergebnis:
    fall: Fall
    abfahrten: int
    opt: np.ndarray            # (R,) bester erwarteter Erlös der Klasse unter den wahren Werten
    verlust: np.ndarray        # (S + 1, R) Verlust in % der nach s Abfahrten geschätzten Regel; NaN für s < nstart
    preis: np.ndarray          # (S + 1, R) Preisindex der geschätzten Regel nach s Abfahrten in der ersten Periode bei vollem Bestand; -1 für s < nstart
    regret: np.ndarray         # (R,) entgangener Erlös der benutzten Regeln in % von abfahrten * opt
    regret_bis: np.ndarray     # (S + 1, R) dasselbe nur über die ersten s Abfahrten; 0 für s = 0
    spanne: np.ndarray         # (R,) mittlere Preisspanne je Abfahrt
    a: np.ndarray              # (R,) letzte Schätzung
    b: np.ndarray
    n: np.ndarray              # (R, K) alle Anfragen je Preis
    s: np.ndarray              # (R, K) alle Buchungen je Preis
    verlauf: dict | None = None

    def anteil(self, s: int, schwelle: float) -> float:
        """Anteil der Läufe (in %), deren Regel nach s Abfahrten mehr als `schwelle` % unter der besten Regel der Klasse liegt."""
        return float(100.0 * np.mean(self.verlust[s] > schwelle))


def lernlauf(fall: Fall, seed: int, laeufe: int, abfahrten: int = C.ABFAHRTEN, mit_verlauf: bool = False, nur_lauf: int | None = None) -> Ergebnis:
    """`laeufe` unabhängige Läufe über `abfahrten` Abfahrten. `nur_lauf` rechnet genau den Lauf mit dieser Nummer (dann laeufe = 1)."""
    seeds = rng.lauf_seeds(seed, laeufe)
    if nur_lauf is not None:
        seeds = rng.lauf_seeds(seed, nur_lauf + 1)[nur_lauf:]
        laeufe = 1
    alpha = np.broadcast_to(np.asarray(fall.alpha, float), (laeufe,))
    beta = np.broadcast_to(np.asarray(fall.beta, float), (laeufe,))
    p_kauf = S.kaufwahrscheinlichkeit(C.PREISE, alpha[:, None], beta[:, None])
    q_wahr = C.LAM * p_kauf
    slots, klasse = fall.slots, fall.klasse
    opt = P.bewerte(P.beste_regel(q_wahr, slots, klasse), q_wahr, slots)
    a, b = S.startwert(laeufe)
    n = np.zeros((laeufe, C.PREIS_ANZAHL))
    s = np.zeros((laeufe, C.PREIS_ANZAHL))
    verlust = np.full((abfahrten + 1, laeufe), np.nan)
    preis = np.full((abfahrten + 1, laeufe), -1, dtype=np.int16)
    entgangen = np.zeros(laeufe)
    regret_bis = np.zeros((abfahrten + 1, laeufe))
    spanne = np.zeros(laeufe)
    verlauf = {k: np.zeros((abfahrten, laeufe)) for k in ("erster", "tief", "hoch", "verlust_benutzt", "verkauft")} if mit_verlauf else None
    erster_start = None
    for nr in range(abfahrten + 1):                      # nr = Zahl der schon beobachteten Abfahrten
        geschaetzt = wert = None
        if nr >= fall.nstart:
            a, b = S.schaetze(n, s, a, b)
            geschaetzt = P.beste_regel(P.verkaufswahrscheinlichkeit(a, b), slots, klasse)
            wert = P.bewerte(geschaetzt, q_wahr, slots)
            verlust[nr] = 100.0 * (1.0 - wert / opt)
            preis[nr] = geschaetzt if geschaetzt.ndim == 1 else geschaetzt[0, :, slots - 1]
        if nr == abfahrten:
            break
        u = rng.gleichverteilt(seeds, nr * JE_ABFAHRT, JE_ABFAHRT)
        if nr < fall.nstart:
            start = P.startpreise(u[:, 0])
            if fall.schema == "verschieden" and nr % 2:
                start = P.zweiter_startpreis(u[:, 0], erster_start)
            elif nr % 2 == 0:
                erster_start = start
            benutzt, wert_benutzt = start, P.bewerte(start, q_wahr, slots)
        else:
            stufen = P.experimentier_versatz(nr + 1, fall.kappa) if fall.kappa > 0 else 0
            benutzt = P.verschiebe(geschaetzt, stufen)
            wert_benutzt = wert if stufen == 0 else P.bewerte(benutzt, q_wahr, slots)
        entgangen += opt - wert_benutzt
        regret_bis[nr + 1] = 100.0 * entgangen / ((nr + 1) * opt)
        tag = abfahrt(benutzt, slots, u[:, 1:1 + C.PERIODEN], u[:, 1 + C.PERIODEN:], p_kauf)
        n += tag["n"]
        s += tag["s"]
        spanne += tag["spanne"]
        if mit_verlauf:
            verlauf["erster"][nr] = tag["erster"]
            verlauf["tief"][nr] = np.where(tag["hoch"] >= 0, tag["tief"], tag["erster"])
            verlauf["hoch"][nr] = np.where(tag["hoch"] >= 0, tag["hoch"], tag["erster"])
            verlauf["verlust_benutzt"][nr] = 100.0 * (1.0 - wert_benutzt / opt)
            verlauf["verkauft"][nr] = tag["verkauft"]
    return Ergebnis(fall, abfahrten, opt, verlust, preis, 100.0 * entgangen / (abfahrten * opt), regret_bis, spanne / abfahrten, a, b, n, s, verlauf)

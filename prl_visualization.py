"""Plotly-Abbildungen (alle Achsen gesperrt, damit Touch-Scrollen nicht am Diagramm hängen bleibt)."""

import numpy as np
import plotly.graph_objects as go

import prl_constants as C
import prl_schaetzer as S


def _layout(fig: go.Figure, x: str, y: str, hoehe: int = 330, legende: bool = True) -> go.Figure:
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), showlegend=legende,
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0))
    fig.update_xaxes(title_text=x, fixedrange=True)
    fig.update_yaxes(title_text=y, fixedrange=True)
    return fig


def build_preisverlauf(verlauf: dict, preis_best: float, nstart: int) -> go.Figure:
    """Preis zu Beginn jeder Abfahrt, dazu die Spanne der in dieser Abfahrt verlangten Preise."""
    x = np.arange(1, verlauf["erster"].shape[0] + 1)

    def preis(k):
        return np.round(C.PREISE[verlauf[k][:, 0].astype(int)], 2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=preis("hoch"), mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=preis("tief"), mode="lines", line=dict(width=0), fill="tonexty", fillcolor=C.FARBE_BAND, name="Preisspanne der Abfahrt", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=preis("erster"), mode="lines", line=dict(color=C.FARBE_PREIS, width=1.6), name="Preis zu Beginn der Abfahrt"))
    fig.add_hline(y=preis_best, line=dict(color=C.FARBE_WAHR, dash="dash", width=1.4))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=C.FARBE_WAHR, dash="dash"), name="erster Preis bei bekannter Nachfrage"))
    fig.add_vrect(x0=0.5, x1=nstart + 0.5, fillcolor="rgba(128,128,128,0.18)", line_width=0)
    return _layout(fig, "Abfahrt", "Preis")


def build_nachfragekurve(a: float, b: float, alpha: float, beta: float, n: np.ndarray, s: np.ndarray) -> go.Figure:
    """Wahre und geschätzte Buchungswahrscheinlichkeit, dazu die beobachteten Anteile je Preis (Fläche nach Zahl der Anfragen)."""
    x = np.round(C.PREISE, 2)
    gesehen = n > 0
    anteil = np.where(gesehen, s / np.where(gesehen, n, 1), 0.0)
    fig = go.Figure()
    groesse = 5 + 25 * np.sqrt(n[gesehen] / max(n.max(), 1))
    fig.add_trace(go.Scatter(x=x[gesehen], y=np.round(anteil[gesehen], 4), mode="markers", name="beobachteter Anteil je Preis",
                             marker=dict(size=np.round(groesse, 1), color=C.FARBE_PUNKTE), customdata=n[gesehen].astype(int),
                             hovertemplate="Preis %{x}: %{y:.0%} von %{customdata} Anfragen<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=np.round(S.kaufwahrscheinlichkeit(C.PREISE, alpha, beta), 4), mode="lines", name="wahre Kurve", line=dict(color=C.FARBE_WAHR)))
    fig.add_trace(go.Scatter(x=x, y=np.round(S.kaufwahrscheinlichkeit(C.PREISE, a, b), 4), mode="lines", name="geschätzte Kurve", line=dict(color=C.FARBE_SCHAETZUNG, dash="dot", width=3)))
    fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%")
    return _layout(fig, "Preis", "Buchungswahrscheinlichkeit")


def build_verlust(verlust: np.ndarray) -> go.Figure:
    """Verlust der nach s Abfahrten geschätzten Regel (ein Lauf)."""
    gueltig = ~np.isnan(verlust)
    x = np.nonzero(gueltig)[0]
    fig = go.Figure(go.Scatter(x=x, y=np.round(verlust[gueltig], 3), mode="lines", line=dict(color=C.FARBE_SCHAETZUNG), name="Verlust"))
    for schwelle in (C.SCHWELLE_1, C.SCHWELLE_5):
        fig.add_hline(y=schwelle, line=dict(color="rgba(128,128,128,0.7)", dash="dot", width=1), annotation_text=f"{schwelle:.0f} %", annotation_position="top right")
    oben = max(6.0, float(np.nanpercentile(verlust, 95)) * 1.2)
    fig.update_yaxes(range=[-0.2, oben])
    return _layout(fig, "beobachtete Abfahrten", "Verlust in %", hoehe=260, legende=False)


def build_anteile(kurve: list) -> go.Figure:
    """Anteil der Läufe über 1 % und über 5 % Verlust nach s Abfahrten."""
    x = [z[0] for z in kurve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=[round(z[1], 2) for z in kurve], mode="lines", name="mehr als 1 % darunter", line=dict(color=C.FARBE_1)))
    fig.add_trace(go.Scatter(x=x, y=[round(z[2], 2) for z in kurve], mode="lines", name="mehr als 5 % darunter", line=dict(color=C.FARBE_5)))
    fig.update_yaxes(rangemode="tozero")
    return _layout(fig, "beobachtete Abfahrten", "Anteil der Läufe in %", hoehe=300)


def build_bestandsraster(tabelle: dict, einpreis: dict, slots: int) -> go.Figure:
    """Eingefroren: Anteil über 1 % und 5 % nach 400 Abfahrten je Bestand und Klasse."""
    xs = sorted(int(k) for k in tabelle)
    fig = go.Figure()
    for name, daten, strich in (("Preistabelle", tabelle, "solid"), ("ein Preis", einpreis, "dot")):
        for i, schwelle, farbe in ((0, 1, C.FARBE_1), (1, 5, C.FARBE_5)):
            fig.add_trace(go.Scatter(x=xs, y=[daten[str(c)]["anteil"][str(C.ABFAHRTEN)][i] for c in xs], mode="lines+markers",
                                     name=f"{name}: über {schwelle} %", line=dict(color=farbe, dash=strich), marker=dict(size=5)))
    fig.add_vline(x=slots, line=dict(color="rgba(128,128,128,0.8)", dash="dash", width=1))
    fig.update_yaxes(rangemode="tozero")
    return _layout(fig, "Slots C (20 = keine Grenze)", "Anteil der Läufe in %", hoehe=340)


def build_kappa(zeilen: list, kappa: float) -> go.Figure:
    """Mittleres Regret je Stärke des Experimentierens."""
    namen = [f"{z['kappa']:g}".replace(".", ",") for z in zeilen]
    farben = [C.FARBE_SCHAETZUNG if abs(z["kappa"] - kappa) < 1e-9 else C.FARBE_PREIS for z in zeilen]
    fig = go.Figure(go.Bar(x=namen, y=[round(z["regret"], 3) for z in zeilen], marker_color=farben,
                           text=[f"{z['regret']:.2f}".replace(".", ",") for z in zeilen], textposition="outside", cliponaxis=False))
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[0, max(z["regret"] for z in zeilen) * 1.18])
    return _layout(fig, "Stärke κ (0 = gierig)", "Regret in %", hoehe=300, legende=False)


def build_endogen(punkte, gerade, preis) -> go.Figure:
    """Preisgeschichte (eine Wiederholung) mit wahrer und geschätzter Nachfragegerade."""
    p, d = punkte
    fig = go.Figure(go.Scatter(x=np.round(p, 3), y=np.round(d, 3), mode="markers", name="beobachtet", marker=dict(size=4, color=C.FARBE_PUNKTE)))
    x = np.linspace(min(0.4, float(p.min())), max(1.6, float(p.max())), 40)
    fig.add_trace(go.Scatter(x=np.round(x, 3), y=np.round(C.END_A - C.END_B * x, 3), mode="lines", name="wahre Nachfrage", line=dict(color=C.FARBE_WAHR)))
    if gerade is not None:
        fig.add_trace(go.Scatter(x=np.round(x, 3), y=np.round(gerade[0] + gerade[1] * x, 3), mode="lines", name="geschätzte Gerade",
                                 line=dict(color=C.FARBE_SCHAETZUNG, dash="dot", width=3)))
    if preis is not None:
        fig.add_vline(x=preis, line=dict(color=C.FARBE_SCHAETZUNG, dash="dash", width=1), annotation_text="gewählter Preis", annotation_position="top")
    return _layout(fig, "Preis", "Absatz", hoehe=360)

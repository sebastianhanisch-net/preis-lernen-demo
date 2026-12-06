"""Texte, die in App und README gleich lauten müssen (ein Test vergleicht sie)."""

ANNAHMEN_MARKDOWN = """
* **Erfundene Daten.** Containerslots, Zahlungsbereitschaft und Anfragen sind gesetzt; ein Anwendungsbeispiel, keine Beratung.
* **Die Modellform stimmt.** Die Buchungswahrscheinlichkeit ist logistisch im Preis, unbekannt sind nur zwei Zahlen. Eine falsche Modellform ist nicht gemessen.
* **Die Nachfrage bleibt gleich** über alle Abfahrten, und die Anfragewahrscheinlichkeit je Periode ist bekannt.
* **Nichtbuchungen sind sichtbar:** Solange Slots frei sind, wird jede Anfrage mit oder ohne Buchung beobachtet. Wer nur Buchungen sieht, hat ein anderes Problem.
* **Ein Anbieter,** ein Slot je Buchung, keine Stornos, keine wartenden Kunden.
* **Der Schätzer** hat eine schwache Normalstrafe und Schranken für beide Parameter. Beides wirkt vor allem in den ersten Abfahrten; andere Setzungen sind nicht gemessen.
* **Nicht gemessen:** Thompson Sampling, UCB, bayessche und andere Lernregeln. Gemessen sind gieriges Preissetzen und ein erzwungenes Abwechseln mit der Stärke κ·s^(−1/4).
* **Experiment 4** ist ein eigenes, lineares Modell ohne Bestandsgrenze und ohne laufendes Lernen. Die Grenzen 0,5 und 1,5 der Standardregel sind eine Setzung; der Verlust an der Obergrenze folgt aus ihr.
* **Anteile haben Zufallsfehler:** bei 100 Läufen bis 5 Prozentpunkte Standardfehler, bei 500 Läufen bis 2,2.
* **Plattform:** Zufallszahlen mit Normalverteilung und die Schätzung hängen in den letzten Rechenstellen von der Plattform ab; Häufigkeiten werden in den Tests deshalb mit Spielraum geprüft.
"""

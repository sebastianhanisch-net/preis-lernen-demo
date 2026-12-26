# Preis lernen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-preis-lernen-demo.streamlit.app/)**

Konzept-Demo zu Revenue Management und Preisen in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. In der Demo `dynamischer-preis-demo` ist die Nachfrage **bekannt**; hier muss sie aus den eigenen Buchungen **gelernt** werden. Verwandt: `bandit-demo` (feste, unabhängige Quoten statt einer Nachfragekurve), `instrumente-demo` (Instrumentvariablen), `tarif-demo` (bester Preis bei angenommener Preisempfindlichkeit). Repository: `github.com/sebastianhanisch-net/preis-lernen-demo`.

**Vehikel:** dieselbe Abfahrt mit Containerslots, immer wieder. Alle Daten sind erfunden; ein Anwendungsbeispiel, keine Beratung.

## Kernfrage

Wer seine Preise aus den eigenen Buchungen schätzt und jedes Mal den dafür besten Preis nimmt (**gieriges Preissetzen**): Wie oft bleibt er an einem falschen Preis hängen, was ändern knapper Bestand und erzwungenes Experimentieren, und was passiert, wenn alte Preise an etwas hingen, das die Auswertung nicht sieht?

Kurz, mit den Voraussetzungen aus den Befunden unten (Logit-Nachfrage mit α = 3 und β = 1, 20 Perioden, 2 Startabfahrten mit zufälligem Preis, 400 Abfahrten, 500 Läufe, sofern nichts anderes dabeisteht):

* **Ohne Bestandsgrenze** liegen am Ende 52,8 bis 57,8 % der Läufe (drei Zufalls-Seeds, zwei Startschemata) mehr als 1 % unter dem Erlös beim besten Preis, 12,2 bis 14,2 % mehr als 5 %. Nach 1 600 Abfahrten sind es mit Zufalls-Seed 9001 fast ebenso viele (53,6 gegen 54,0 %). Im Mittel kostet das wenig: Regret 2,4 bis 2,5 %. Mit 20 statt 2 Startabfahrten bleiben 16,4 % über 1 %.
* **Knapper Bestand mit Preistabelle** (Preis je Restzeit und freien Slots): Bei 1 bis 10 Slots liegen nach 400 Abfahrten höchstens 2,0 % der Läufe mehr als 1 % unter der besten Preistabelle. Nach 100 Abfahrten sind es bei 10 Slots noch 11,2 %. Mit **einem** Preis je Abfahrt hilft der knappe Bestand weniger: Über 1 % bleiben 32,2 bis 54,8 % der Läufe (C = 1 bis 20), über 5 % aber bei C = 1 bis 8 nur 1,4 bis 4,6 % statt 13,8 % ohne Grenze (jeweils gegen den besten Einzelpreis).
* **Erzwungenes Experimentieren** (jede Abfahrt die ganze Regel abwechselnd um ±κ·s^(−1/4) verschoben) ohne Grenze: Mit der auf getrennten Läufen gewählten Stärke κ = 0,5 sinkt das Regret von 2,46 auf 1,09 % und kein Lauf liegt mehr über 5 %; die Standardstärke κ = 1 spart nur 0,37 Punkte, κ = 2 kostet. Bei 5 Slots kostet Experimentieren ab κ = 0,15.
* **Endogenität** (eigenes lineares Modell): Hing der alte Preis an einem unbeobachteten Nachfragesignal, kann die geschätzte Nachfrage mit dem Preis **steigen**, und mehr Daten ändern daran nichts.

## Modell

**Hauptteil** (Experimente 1 bis 3):

* Eine Abfahrt hat T = 20 Perioden; je Periode kommt mit Wahrscheinlichkeit 0,8 eine Anfrage. Sie bucht zum Preis p mit der Wahrscheinlichkeit 1/(1 + e^(−(α − βp))). 46 Preise von 0,5 bis 5,0.
* C Slots, 1 bis 20. Bei C = 20 kann der Bestand nie ausgehen („ohne Grenze“). Beobachtet wird jede Anfrage, solange Slots frei sind, mit Buchung oder Nichtbuchung.
* Startphase: n Abfahrten mit einem zufällig gezogenen festen Preis zwischen 1,4 und 4,1 (28 Stufen). Danach vor jeder Abfahrt: **Maximum-Likelihood** für α und β aus allen bisherigen Beobachtungen (schwache Normalstrafe mit Mittel (0; 0,5) und Streuung 10, Schranken α in −5 bis 12, β in 0,05 bis 6), dann die beste Regel dieser Klasse für die Schätzung.
* **Verlust:** um wie viel Prozent die geschätzte Regel, bewertet mit den **wahren** Werten, unter der besten Regel **derselben Klasse** liegt. **Regret:** entgangener Erlös der benutzten Regeln über alle Abfahrten in Prozent des Erlöses dieser besten Regel.

**Experiment 4** (Endogenität): Absatz D = 2 − p + s + Rauschen (Streuung 0,1); bester fester Preis 1. s ist ein Nachfragesignal, das die Auswertung nicht sieht; der alte Preis war p = p₀ + κ·s/2 + eigene Schwankung. Standardregel: der Preis aus der geschätzten Geraden, begrenzt auf 0,5 bis 1,5 (steigende Gerade: 1,5). Vorsichtige Regel: nur im Bereich Mittelpreis ± 2 Standardabweichungen der Preisgeschichte (steigende Gerade: alter Mittelpreis).

## Methodik

| Regel | Was sie tut |
|---|---|
| gierig, Preistabelle | exakte Preis-DP für die Schätzung: ein Preis je Restzeit und freien Slots (`prl_preis_dp.py`, unveränderte Kopie aus `dynamischer-preis-demo`) |
| gierig, ein Preis je Abfahrt | der Preis, der den erwarteten Erlös maximiert (Binomialverteilung) |
| erzwungenes Experimentieren | die gierige Regel, abwechselnd um +κ·s^(−1/4) und −κ·s^(−1/4) verschoben (s: Nummer der Abfahrt), gerundet auf das Raster von 0,10 |
| gewöhnliche Regression / nur den Preisstoß auswerten | Experiment 4: Gerade durch alle Preise bzw. Steigung = cov(Stoß, Absatz) / cov(Stoß, Preis) |

Gegner bekommen dieselbe Klasse, dieselben Startdaten und dieselben Anfragen (gemeinsame Zufallszahlen je Lauf). Die Stärke κ wurde unter den Stärken über null auf 200 eigenen Läufen gewählt, die Größe des Preisstoßes auf 300 eigenen Aufgaben; gemessen wurde auf anderen.

**Vor den Messläufen festgelegte Kriterien:** „bleibt hängen“ nur, wenn der Anteil über 1 % nach 1 600 Abfahrten mindestens drei Viertel des Werts nach 100 ist; 20 Startabfahrten, die den Anteil mehr als halbieren, machen den Startumfang zu einer Pflichtangabe; „fast nie“ nur für Bestände mit höchstens 2 % über 1 %; beim Experimentieren „spart“ oder „kostet“ nur, wenn die gepaarte Differenz mehr als zwei Standardfehler beträgt.

## Befunde (gemessen, keine Behauptungen)

Die Messreihen sind in `prl_tabellen.json` eingefroren (Erzeuger `tools/prl_make_tables.py`, Prüfung mit `--check`).

### 1. Ohne Bestandsgrenze

| beobachtete Abfahrten | 20 | 100 | 400 | 1 600 |
|---|---|---|---|---|
| über 1 % | 55,8 % | 54,8 % | 54,0 % | 53,6 % |
| über 5 % | 15,0 % | 14,2 % | 13,8 % | 13,8 % |

Zwischen Abfahrt 400 und 1 600 blieb der Preis der geschätzten Regel in 98,8 % der Läufe derselbe.

| Startabfahrten | 2 | 5 | 10 | 20 |
|---|---|---|---|---|
| über 1 % | 54,0 % | 42,8 % | 31,2 % | 16,4 % |
| über 5 % | 13,8 % | 5,0 % | 2,0 % | 0,4 % |
| Regret | 2,46 % | 1,42 % | 1,07 % | 0,99 % |

**600 Zufallsnachfragen** (β 0,7 bis 2,5, α/β 1,5 bis 3,5; je ein Lauf, 300 Abfahrten): 40,2 % über 1 %, 7,8 % über 5 %; Regret im Mittel 2,00 %, im Median 0,99 %.

### 2. Knapper Bestand

| Slots C | 1 | 2 | 5 | 8 | 10 | 11 | 12 | 14 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Tabelle: über 1 % | 2,0 % | 0,2 % | 0,0 % | 0,0 % | 0,4 % | 2,6 % | 7,0 % | 32,2 % | 45,8 % | 54,0 % |
| Tabelle: Regret | 0,44 % | 0,38 % | 0,30 % | 0,37 % | 0,63 % | 0,65 % | 0,89 % | 1,53 % | 1,99 % | 2,46 % |
| ein Preis: über 1 % | 35,2 % | 33,6 % | 43,2 % | 47,2 % | 39,0 % | 40,0 % | 43,4 % | 42,4 % | 53,4 % | 54,0 % |
| ein Preis: über 5 % | 2,6 % | 1,4 % | 2,6 % | 3,0 % | 8,6 % | 10,0 % | 10,6 % | 12,2 % | 13,2 % | 13,8 % |

* Beim besten Preis des Rasters (2,6) würden ohne Grenze im Mittel 9,6 Slots je Abfahrt gebucht. In den drei gemessenen Nachfragen mit β = 1 bleiben es höchstens 2,0 %, solange C nicht über diesen Buchungen liegt (an den gemessenen C): Bei α = 2 (8,0 Buchungen) sind es bei 5 / 8 / 10 / 12 Slots 0,0 / 0,6 / 10,2 / 28,8 % über 1 %, bei α = 4 (11,0 Buchungen) bei 5 / 8 / 10 / 12 / 14 Slots 0,2 / 0,0 / 0,0 / 1,0 / 11,6 %.
* Mit flacherer Nachfrage (β = 0,75) gilt das nicht überall (je 500 Läufe, Zufalls-Seeds 9001 und 9002): Bei α = 4 (11,0 Buchungen) sind es bei 8 Slots 0,0 und 0,0 %, bei 10 Slots aber 11,2 und 12,0 % über 1 %; bei α = 2 (7,9 Buchungen) bei 1 Slot 8,4 und 11,6 %, bei 2 Slots 1,6 und 1,2 %.
* Andere Zufalls-Seeds (9002, 9003; C = 1, 2, 5, 8, 10): höchstens 1,2 % über 1 %.
* Zufallsnachfragen: Preistabelle bei C = 3 und 7 0,0 und 0,7 % über 1 %; ein Preis je Abfahrt 29,5 und 32,0 % (3,3 und 5,0 % über 5 %), ohne Grenze 40,2 % (7,8 %).
* Ein Preis je Abfahrt liegt schon bei bekannter Nachfrage unter der Preistabelle, bei 2 Slots am meisten (5,1 %); das zählt in seinen Anteilen nicht mit.
* Mit 5 Slots schwankt der Preis innerhalb einer Abfahrt im Mittel um 1,17 Preiseinheiten, ohne Grenze gar nicht. **Dass diese Schwankung die Ursache des Lernens ist, ist eine Deutung**, keine eigene Messung.

### 3. Erzwungenes Experimentieren

| κ | 0 | 0,25 | 0,5 | 1 | 2 |
|---|---|---|---|---|---|
| 20 Slots: Regret | 2,46 % | 1,18 % | 1,09 % | 2,10 % | 7,12 % |
| 20 Slots: über 5 % | 13,8 % | 0,2 % | 0,0 % | 0,0 % | 0,0 % |
| 5 Slots: Regret | 0,30 % | 0,44 % | 0,59 % | 1,52 % | 5,20 % |

* Gepaarte Differenz bei 20 Slots: κ = 0,5 spart 1,37 Punkte (Standardfehler 0,16), κ = 1 spart 0,37 (0,16, also nur knapp mehr als zwei Standardfehler), κ = 2 kostet 4,65.
* Auch mit κ = 0,5 haben nur 50,8 % der Läufe ein kleineres Regret als gierig; der Mittelwert sinkt, weil die hängenden Läufe viel gewinnen. Das ist eine Deutung der beiden Zahlen.
* Bei 5 Slots wurde auf den getrennten Läufen κ = 0,1 als beste Stärke über null gewählt (rein gierig lag auch dort noch davor; Verschiebung nur bis zur 16. Abfahrt). Auf den Messläufen ist der Unterschied zu gierig knapp nicht belastbar: Regret 0,30 gegen 0,30 %, Differenz −0,0040 Punkte (Ersparnis gegenüber gierig, negativ: κ = 0,1 hat das etwas höhere Regret), Standardfehler 0,0020, also knapp unter zwei Standardfehlern; 41,8 % der Läufe haben weniger Regret als gierig. Ab κ = 0,15 kostet das Experimentieren.

### 4. Endogenität

Grenzwert der Regressionssteigung bei vielen Daten (selbst hergeleitet, gegen Aufzählung und Simulation geprüft): **−b·(1 − 2R²/κ)**, R² = Anteil der Preisvarianz aus dem Signal. Bei Signalstreuung 0,2 und eigener Schwankung 0,05:

| κ | 0 | 0,05 | 0,1 | 0,25 | 0,5 | 1,0 | 1,5 |
|---|---|---|---|---|---|---|---|
| Steigung (wahr −1) | −1,00 | −0,60 | −0,23 | +0,60 | +1,00 | +0,60 | +0,20 |
| Verlust bei alten Preisen um 1 | 0,0 % | 10,7 % | 25,0 % | 25,0 % | 25,0 % | 25,0 % | 25,0 % |

Die 25 % folgen aus der gewählten Obergrenze 1,5. Der frühere, auf das Signal reagierende Preis selbst erlöst bei κ = 1 (Mittelpreis 1) 0,75 % **mehr** als der beste feste Preis.

* **Mehr Daten** (alter Preis 0,8): Ohne Kopplung fällt der Median-Verlust der Standardregel von 4,9 % (50 Beobachtungen) auf 0,03 % (10 000); mit κ = 1 bleibt er bei 25 %. Die vorsichtige Regel bleibt ohne Kopplung bei 1,0 % stehen, weil sie sich nicht weit genug vom alten Preis entfernen darf.
* **Was hilft** (κ = 1, alter Preis 0,8, 1 000 Läufe; Median-Verlust bei 200 / 1 000 / 5 000 Beobachtungen):

| Mittel | Kosten je Periode | Verlust % |
|---|---|---|
| nur Regression | – | 25,00 / 25,00 / 25,00 |
| Preis nie ändern | – | 4,00 / 4,00 / 4,00 |
| geloster Preisstoß ±0,05, nur diese Variation auswerten | 0,25 % | 1,46 / 0,32 / 0,06 |
| Stoß ±0,1, ebenso | 1,00 % | 0,38 / 0,08 / 0,01 |
| Stoß ±0,1, gewöhnliche Regression | 1,00 % | 25,00 / 25,00 / 25,00 |
| Signal mitgemessen, Zuverlässigkeit 0,9 | Messung | 25,00 / 25,00 / 25,00 |
| Signal mitgemessen, Zuverlässigkeit 0,99 | Messung | 0,46 / 0,25 / 0,25 |

  Die Verluste der Tabelle gelten für die Standardregel. **Zuverlässigkeit** ist der Anteil der Varianz der Messung, der vom wahren Signal kommt: Var(Signal) / Var(Messung). Bei 0,9 läuft der Preis der Standardregel an die Obergrenze 1,5 (ohne diese Obergrenze wäre er 1,8). Die vorsichtige Regel verliert bei 0,9 hier nur 0,05 / 0,06 / 0,06 %, weil ihre Grenze bei diesen Einstellungen (Preis 1,02) zufällig nahe am besten Preis 1 liegt.

* **Über 1 000 Zufallsaufgaben** (κ 0 bis 1,5, Signal 0,05 bis 0,4, Schwankung 0,01 bis 0,2, alter Preis 0,7 bis 1,3, Rauschen 0,05 bis 0,3; 500 Beobachtungen, 100 Läufe je Aufgabe; Median über die Aufgaben):

| Mittel | Median-Verlust | Aufgaben über 5 % | Mehrertrag im Minus |
|---|---|---|---|
| Preis nie ändern | 2,45 % | 26,2 % | – |
| Regression, Standardregel | 25,00 % | 79,6 % | 85,8 % |
| Regression, vorsichtig | 2,57 % | 33,3 % | 60,0 % |
| Preisstoß ±0,05 | 2,41 % | 7,0 % | 50,2 % |
| Preisstoß ±0,15 (abgestimmt) | 0,20 % | 0,0 % | 20,3 % |

  Der Stoß ±0,05 liegt beim Median etwa gleichauf mit „nichts ändern“ (2,41 gegen 2,45 %); erst der abgestimmte Stoß liegt klar darunter. „Mehrertrag im Minus“: Über 5 000 Perioden bringt das Mittel nach Abzug der Stoßkosten weniger als „Preis nie ändern“.
* **Vorsichtig bei unendlich vielen Daten:** Median 2,36 % gegen 2,45 % bei „nie ändern“; über 5 %: 32,0 gegen 26,2 % der Aufgaben, über 20 %: 6,5 gegen 0,0 %.
* **Wie oft steigt die Gerade?** Das hängt am zugelassenen Bereich (κ je gleichverteilt 0 bis 1,5; Gitterrechnung):

| Signalstreuung | eigene Schwankung | steigende Gerade |
|---|---|---|
| 0,05 bis 0,40 | 0,01 bis 0,20 | 45 % |
| 0,05 bis 0,20 | 0,01 bis 0,20 | 22 % |
| 0,05 bis 0,20 | 0,05 bis 0,30 | 4 % |
| 0,02 bis 0,10 | 0,05 bis 0,30 | 0 % |

  In der Stichprobe der 1 000 Aufgaben (erster Bereich) waren es 47,7 %.
* **Logit-Gegenprobe** (Grenzwert; Buchungswahrscheinlichkeit logistisch in 2 + Signal − 2·Preis, Signal-Streuung 0,5, eigene Schwankung 0,03, alter Preis im Mittel 1; diese Streuungen sind andere als oben, die Werte also nicht direkt vergleichbar): Bei κ = 0,05 ist die Steigung positiv (+1,26), der Verlust 16,2 %. Ohne Kopplung ist sie −1,89 statt −2 (gedämpft), der Preis trotzdem richtig. Die saubere Formel gilt nur linear.

## Ehrliche Grenzen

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

## Befunde und Korrekturen

Sechs naheliegende Erwartungen, die die Messung nicht oder nur eingeschränkt stützt (Basisfall α = 3, β = 1, 2 Startabfahrten, 400 Abfahrten, 500 Läufe, sofern nichts anderes dabeisteht):

* **„Mehr Daten richten es schon.“** Ohne Bestandsgrenze liegen nach 100 Abfahrten 54,8 % der Läufe mehr als 1 % unter dem Erlös beim besten Preis, nach 1 600 Abfahrten noch 53,6 %.
  Geholfen hat eine längere Startphase: mit 20 Startabfahrten sind es nach 400 Abfahrten 16,4 %.
* **„Wer so oft hängen bleibt, verliert viel Erlös.“** Das Regret ist ohne Grenze im Mittel 2,46 %; auf 600 Zufallsnachfragen (300 Abfahrten) im Median 0,99 %.
* **„Knapper Bestand löst das Problem.“** Gemessen gilt das für die Preistabelle bei β = 1 und Beständen, die nicht über den Buchungen ohne Grenze liegen. Mit einem Preis je Abfahrt bleiben
  über 1 % 32,2 bis 54,8 % der Läufe (über 5 % bei C = 1 bis 8 nur 1,4 bis 4,6 %; Regret dort 1,4 bis 1,6 statt 2,46 %). Mit β = 0,75 sind es auch mit Preistabelle bei α = 4 und 10 Slots
  11,2 und 12,0 % über 1 %.
* **„Experimentieren schadet nie, und mehr davon ist besser.“** Ohne Grenze kostet κ = 2 gegenüber gierig 4,65 Punkte Regret; bei 5 Slots kostet es ab κ = 0,15. Auch bei κ = 0,5 ohne Grenze
  haben nur 50,8 % der Läufe weniger Regret als gierig.
* **„Ein kleiner geloster Preisstoß ist immer besser als nichts ändern.“** Über 1 000 Zufallsaufgaben (500 Beobachtungen) liegt der Median-Verlust bei ±0,05 mit 2,41 % etwa gleichauf mit
  „Preis nie ändern“ (2,45 %), wenn auch weniger Aufgaben über 5 % liegen (7,0 gegen 26,2 %); in 50,2 % der Aufgaben bringt der Stoß über 5 000 Perioden nach Abzug seiner Kosten weniger als
  nichts ändern. Die auf getrennten Aufgaben gewählte Größe ±0,15 liegt beim Median klar darunter (0,20 %); auch dann sind es 20,3 % der Aufgaben im Minus.
* **„Vorsichtig nahe am alten Preis zu bleiben ist sicher.“** Bei unendlich vielen Daten liegt der Median-Verlust bei 2,36 % (nie ändern 2,45 %), über 5 % Verlust aber 32,0 gegen 26,2 % der
  Aufgaben und über 20 % 6,5 gegen 0,0 %.

## Verifikation

- **Kern an Mini-Instanzen** (`tests/test_algorithm.py`): jede Einheit, dazu die Handbeispiele (bester Preis ohne Grenze bei stetigem Preis 2,557 mit 9,7 Slots, auf dem Raster 2,6; gerade Linie 23/3 − (2/3)p; Steigung +0,6 bei vier Punkten; Stoßkosten b·δ²; Steigung −3/7 bei Zuverlässigkeit 0,9) und Zweig-Tests.
- **Orakel gegen die Definition** (`tests/test_oracle_preislernen.py`): Maximum-Likelihood gegen Maximierung auf feinem Raster; Preis-DP gegen Vollaufzählung; die ganze Lernschleife gegen eine Simulation einzelner Anfragen mit eigener Zufallsklasse; Grenzsteigung gegen die Momente einer aufgezählten Verteilung und gegen eine Simulation; Schätzer gegen `numpy`.
- **Kopie:** `prl_preis_dp.py` ist unverändert gegenüber der Preis-DP aus `dynamischer-preis-demo` (`tests/test_kopie.py`).
- **Randfälle, Verdikte** samt Schwellen, **Presets** (jedes zeigt, was sein Name sagt), **AppTest** (jedes Preset, jede Ansicht, Reglerränder), Layout, Footer, `modul_frisch`, Laufzeit-Importe.
- **Claims:** `tests/test_claims.py` liest die Messzahlen aus dieser README und hält sie gegen die richtig gerundeten Werte der eingefrorenen Messreihen; einen Teil der billigen Reihen rechnet er neu, von den teuren Stichproben (mit Toleranz). Alle Teile vollständig neu rechnet `tools/prl_make_tables.py --check`.

Zusammen 247 Tests.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `prl_preis_dp.py` | Preis-DP (Kopie) |
| `prl_politik.py` | Regeln für viele Läufe zugleich: Preistabelle, ein Preis, Bewertung, Experimentieren, Startpreise |
| `prl_schaetzer.py` | Logit-Maximum-Likelihood mit Strafe und Schranken |
| `prl_lernen.py` | die Lernschleife über Abfahrten |
| `prl_endogen.py` | Experiment 4: Grenzsteigung, Schätzer, Preisregeln, Simulation, Logit-Gegenprobe |
| `prl_raster.py` | die Messreihen |
| `prl_tabellen.json` | eingefrorene Messreihen |
| `tools/prl_make_tables.py` | Erzeuger, `--check` vergleicht neu gerechnete Werte mit Toleranz |
| `prl_evaluation.py` | Kennzahlen und Verdikte (reine Funktionen) |
| `prl_visualization.py` | Plotly-Abbildungen |
| `prl_constants.py`, `prl_presets.py`, `prl_layout.py`, `prl_texte.py` | Regler, Presets und Permalink, fester Kopf, gemeinsame Texte |
| `prl_rng.py`, `prl_blockrng.py` | SplitMix64, einzeln und in Blöcken |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit bzw. Tests |
| `tests/` | Testsuite |
| `.github/workflows/tests.yml`, `.streamlit/config.toml`, `.gitignore` | CI und Einstellungen |

## Literatur

In Klammern, was davon gelesen wurde.

* A. den Boer, Dissertation, VU Amsterdam 2013, Proposition 3.1: Bei normalverteilter Nachfrage mit fester Streuung, linearer erwarteter Nachfrage, einem festen Preisintervall und ohne Bestandsgrenze konvergiert der gierige Preis mit **positiver**, womöglich sehr kleiner Wahrscheinlichkeit nicht zum optimalen (gelesen: Abschnitt 3.3.1).
* A. den Boer und B. Zwart, Management Science 60(3), 2014, 770–783: eine langsam schrumpfende Sperrzone um den bisherigen Durchschnittspreis macht das Verfahren für eine große Klasse von Nachfragemodellen stark konsistent, ohne Bestandsgrenze (gelesen: Abschnitte 1 und 3, Proposition 3 und Theorem 1). Diese Regel ist hier nicht nachgebaut: Die Demo verschiebt jede Abfahrt die ganze Regel abwechselnd um ±κ·s^(−1/4); die gemessenen Kosten gelten für diese Verschiebung.
* A. den Boer und B. Zwart, Dynamic pricing and learning with finite inventories, Operations Research 63(4), 2015, 965–978: Bei endlichem Bestand C, Saisons aus S Perioden mit 1 < C < S und richtiger Modellform erreicht gieriges Preissetzen **mit einer kleinen Änderung** (fehlt es an Preisstreuung, wird in bestimmten Zuständen vom gierigen Preis abgewichen) ein Regret von höchstens der Ordnung log² der Saisonzahl (gelesen: Einleitung und Abschnitt 3, Theorem 2). Diese Änderung ist hier nicht nachgebaut; die App zeigt die gierige Regel und eine eigene Verschiebung (Experiment 3).
* O. Besbes und A. Zeevi, On the (surprising) sufficiency of linear models for dynamic pricing with demand learning, Management Science 61(4), 2015, 723–739: Bei gleichbleibender Nachfrage führt ein Verfahren, das eine Gerade an die jeweils neuesten Daten anpasst und dabei in passend abgestimmtem Maß gezielt ausprobiert, unter einer Bedingung an die Nachfragekurve zum erlösbesten Preis, auch wenn die wahre Kurve keine Gerade ist (gelesen: Arbeitsfassung 2012-3, Abschnitte 1 bis 3, Theoreme 1 und 2).
* D. Bertsimas und N. Kallus, arXiv:1605.02347: Aus beobachteten Preisen und Absätzen allein ist der beste Preis im Allgemeinen nicht bestimmbar, auch wenn ein lineares Modell die Daten perfekt beschreibt (gelesen: Einleitung, Beispiel 1, Theorem 1).

## Bewusst nicht umgesetzt

* Thompson Sampling, UCB und bayessche Lernregeln.
* Falsche Modellform, veränderliche Nachfrage, unbekannte Anfragewahrscheinlichkeit, nur sichtbare Buchungen.
* Wettbewerb: Thema der Demo `algorithmische-kollusion-demo`.
* Experiment 4 mit Bestandsgrenze oder als laufende Schleife.
* Preisleiter mit wenigen Stufen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).

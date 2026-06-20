# 🐟 Der Fischteich — Evolution zum Anfassen

Eine interaktive Simulation der **natürlichen Selektion** für den Biologieunterricht
(etwa 11. Klasse). Große Fische werden mit dem Netz gefangen, kleine vermehren sich –
und über die Generationen wird die Population im Schnitt kleiner.

**▶ Live ausprobieren:** https://manuhuth.github.io/fischteich/

Die Web-App läuft vollständig im Browser. Es ist **keine Installation und kein Server**
nötig – die Datei [`index.html`](index.html) ist eigenständig und funktioniert auch offline.

---

## Die App

Zwei Ansichten:

- **🎮 Spielen** – ein animierter Teich, Runde für Runde. Die größten Fische werden mit
  einem Netz gefangen, die Überlebenden vermehren sich, neuer Nachwuchs schlüpft.
  Mit Live-Statistik, Genpool-Anzeige und zwei mitlaufenden Diagrammen.
- **📊 Viele Populationen** – viele unabhängige Teiche auf einmal. Jeder verläuft zufällig,
  doch der Mittelwert zeigt denselben Trend.

Alle Einstellungen tragen erklärende Namen (keine Variablenkürzel). Vorne:
*Gefangene Fische pro Runde*, *Anzahl der Runden* und *Zufalls-Startwert*; alles Weitere
(*Fische im Teich*, *Gene pro Fisch*, *Chips pro Farbe*, *Vermehrungsmodus*,
*Anzahl der Durchläufe*) steckt in den erweiterten Einstellungen.

---

## So funktioniert das Modell

- Jeder Fisch trägt mehrere **Gene**. Jedes Gen hat zwei Farben mit je einer Zahl:
  Gen 1 → `1` & `2`, Gen 2 → `3` & `4`, Gen 3 → `5` & `6`, …
- Die **Größe** eines Fisches ist die **Summe seiner Zahlen**.
- Der **Genpool** startet mit gleich vielen Spielsteinen (Chips) jeder Farbe. Beim Ziehen
  werden Chips entnommen (**ohne Zurücklegen**).
- Pro Runde: Größen berechnen → die größten Fische **fangen** → die Überlebenden geben ihre
  Farben zurück in den Genpool (**Vermehrung**) → den Teich wieder auffüllen.
- **Vermehrungsmodus:** *Überlebende bleiben* (nur der gefangene Anteil wird ersetzt) oder
  *Ganz neue Generation* (der ganze Teich wird durch Nachwuchs ersetzt).

Weil kleine Fische öfter überleben, werden ihre kleinen Zahlen mit der Zeit häufiger –
das ist natürliche Selektion.

---

## Python-Simulation

Dasselbe Modell als Python-Skript, inklusive aller Diagramme und Analysen.

**Voraussetzungen:** Python 3, `numpy`, `matplotlib`.

```bash
# Ein Durchlauf mit Übersichts-Abbildung
python3 fische_sim.py

# Mehrere Durchläufe mitteln + Analyse über die Anzahl der Gene
python3 fische_sim.py --analysis --seeds 500

# Modus, Parameter und Startwert frei wählbar
python3 fische_sim.py --mode nonoverlapping --N 12 --q 6 --R 4 --k 3 --chips 12 --seed 1
```

Die fertige Publikations-Abbildung (vier Teilplots, deutsch):

```bash
python3 -c "from fische_sim import plot_publication; plot_publication(300)"
```

---

## Abbildungen

Erzeugte Grafiken liegen im Ordner [`figures/`](figures/).

![Publikations-Abbildung](figures/fische_publikation.png)

*Wie sich Größe und Vererbung über vier Generationen entwickeln – verglichen für drei und
zwei Gene pro Fisch (300 Simulationsläufe).*

---

## Dateien

| Datei | Inhalt |
|---|---|
| `index.html` | Die eigenständige Web-App (zugleich die GitHub-Pages-Seite) |
| `fische_sim.py` | Simulation, Diagramme und Analysen in Python |
| `fische_core_test.mjs` | Test der JavaScript-Kernlogik (läuft mit Node oder JavaScriptCore) |
| `figures/` | Erzeugte Grafiken (PNG, PDF) |

---

## Lizenz

[MIT](LICENSE) – frei verwendbar, auch im Unterricht.

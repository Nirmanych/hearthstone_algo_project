# Hearthstone Deck Portfolio Optimization under a Crafting Budget (SUKP)

**CSDS5103 Optimization and Algorithms — Final Project**

This project formulates Hearthstone deck selection under a crafting dust budget as the **Set-Union Knapsack Problem (SUKP)**. Because crafted cards are reused across all selected decks, the objective pays for the **union** of missing card copies rather than the sum of standalone deck costs:

$$\max \sum_{d \in \mathcal{D}} W_d x_d \quad (+ \lambda z \text{ in Conquest mode})$$

Two modes are supported:
- **Standard mode:** Select up to $K$ decks maximizing total portfolio winrate $\sum W_d x_d$ within dust budget $B$.
- **Conquest mode:** Select exactly $K$ decks (with optional `unique_classes` constraint) maximizing $\sum W_d x_d + \lambda z$, where $z$ is the lineup's worst average matchup across opponent archetypes.

---

## Team & Roles

| Member | ID | Contributions |
| :--- | :--- | :--- |
| **Beremkulov Alan** | `26MD0606` | MILP model (`src/solvers/milp.py`), LP relaxation & shadow prices (`src/solvers/lp.py`), Conquest formulation |
| **Salimova Aizhan** | `26MD0273` | Brute Force (`src/solvers/brute_force.py`), Branch & Bound (`src/solvers/bnb.py`), exact cross-verification tests |
| **Amrin Nursultan** | `26MD0218` | Data pipeline & 55-deck matchup dataset (`src/data/`), Greedy baseline (`greedy.py`), Simulated Annealing (`sa.py`), Streamlit UI (`app/`), reproducible benchmarks (`experiments/`) |

---

## Repository Structure

```text
.
├── app/                     # Interactive Streamlit dashboard (EN/RU, matchup heatmap, comparison)
│   ├── app.py
│   ├── hs_ui.py
│   ├── i18n.py
│   └── assets/classes/icons/
├── data/
│   ├── raw/                 # decks.json, decks_initial.json, decks.example.json
│   └── processed/           # meta_snapshot.json (55 decks, 395 cards, 244 shared, 55×55 matchups)
├── experiments/
│   ├── run_benchmarks.py    # Reproducible benchmark suite (Standard, Conquest, Zipf scaling)
│   └── results/             # CSV tables, Plotly HTML charts, and SUMMARY.md
├── src/
│   ├── core/                # schema.py (Instance contract), validator.py (Solution auditor)
│   ├── data/                # deckstrings.py, hearthstonejson.py, parser.py, generator.py
│   └── solvers/             # milp.py, lp.py, brute_force.py, bnb.py, greedy.py, sa.py
├── tests/                   # 99 pytest unit tests (208 subtests)
├── SPEC.md                  # Data & solver JSON contract
├── TEAM_PLAN.md             # Team task breakdown
├── run_ui.bat               # One-click Windows launcher for the Streamlit UI
└── requirements.txt         # Pinned dependencies
```

---

## Installation (Python 3.10+)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

---

## Running the Project

### 1. Launch the Interactive Streamlit Dashboard

On Windows, you can double-click `run_ui.bat` or run:
```powershell
.\.venv\Scripts\streamlit.exe run app/app.py
```

On macOS / Linux:
```bash
./.venv/bin/streamlit run app/app.py
```

### 2. Reproduce Benchmark Tables & Figures

Run the full benchmark suite (real 55-deck Standard meta, real 55-deck Conquest Pareto trade-off, and compact synthetic Zipf scalability stress test):

```powershell
.\.venv\Scripts\python.exe -m experiments.run_benchmarks --seeds 5 --time-limit 3.0
```

Outputs are written to `experiments/results/`:
- `SUMMARY.md` — aggregated Markdown tables ready for the report
- `real_standard.csv`, `real_conquest.csv`, `synthetic_scaling.csv`
- `fig1_real_standard.html`, `fig2_conquest_pareto.html`, `fig3_scaling.html`

For a fast smoke run (~11 seconds):
```powershell
.\.venv\Scripts\python.exe -m experiments.run_benchmarks --quick --seeds 1 --time-limit 2.0
```

### 3. Run the Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
All 99 tests (208 subtests) validate schema compliance, solver optimality/cross-checks, Conquest constraints, UI rendering, and benchmark outputs.

### 4. Rebuild Data or Generate Synthetic Instances

Rebuild `data/processed/meta_snapshot.json` from `data/raw/decks.json` (downloads `cards.collectible.json` from HearthstoneJSON automatically):
```powershell
.\.venv\Scripts\python.exe -m src.data.parser --download-cards --own-core --notes "Standard meta snapshot"
```

Generate a synthetic Zipf SUKP instance for stress testing:
```powershell
.\.venv\Scripts\python.exe -m src.data.generator --num-decks 40 --num-cards 250 --profile mid --budget 8000 --seed 42
```

---

## Key Documentation

- [SPEC.md](SPEC.md) — Authoritative `Instance` and `Solution` JSON contracts and solver interface.
- [TEAM_PLAN.md](TEAM_PLAN.md) — Role breakdown and milestones across all three team members.
- [experiments/results/SUMMARY.md](experiments/results/SUMMARY.md) — Aggregated benchmark results (Standard, Conquest, scalability, player profiles).

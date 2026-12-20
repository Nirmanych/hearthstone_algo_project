# AGENTS.md — Codebase Navigation & Playbooks

Read [SPEC.md](SPEC.md) for the authoritative JSON contracts (`Instance` and `Solution`) and [TEAM_PLAN.md](TEAM_PLAN.md) for project milestones. This file maps the codebase, shared helpers, extension points, and invariants so you can ship features or fix bugs without scanning unrelated modules.

---

## 1. Environment & Commands

Python 3.10+ inside `.venv/`. Always run commands from the repository root using the virtual environment interpreter:

- **Run full test suite (pytest + unittest compatible):**
  - Windows PowerShell: `& ".\.venv\Scripts\python.exe" -m pytest -q`
  - POSIX / bash: `./.venv/bin/python -m pytest -q`
- **Launch Streamlit UI:** `& ".\.venv\Scripts\streamlit.exe" run app/app.py`
- **Rebuild real meta snapshot:** `& ".\.venv\Scripts\python.exe" -m src.data.parser --download-cards --own-core --notes "Standard meta snapshot"`
- **Generate synthetic SUKP instance:** `& ".\.venv\Scripts\python.exe" -m src.data.generator --num-decks 25 --num-cards 250 --profile mid --budget 6400 --seed 42`

Dependencies are pinned in `requirements.txt` (`streamlit`, `plotly`, `numpy`, `pandas`, `scipy`, `pytest`). Do not add new third-party dependencies unless explicitly requested.

---

## 2. Module Map & Reusable Building Blocks

Do not re-implement domain math or validation that already exists. Import these tested helpers:

### Core Contracts (`src/core/`)
- `src/core/schema.py` — Input `Instance` contract & I/O:
  - `load_instance(path)`, `save_instance(instance, path)`
  - `validate_instance(instance) -> list[str]`, `assert_valid_instance(instance)`
  - `compute_dust_cost(rarity, card_set)`, `compute_card_cap(rarity)`, `RARITY_DUST_COST`, `RARITY_CAP`
- `src/core/validator.py` — Output `Solution` auditor & minimal crafting calculator:
  - `minimal_crafted_cards(instance, selected_decks) -> dict[str, int]` — computes exact `{card_id: missing_copies}` (> 0 only) across the union of `selected_decks`.
  - `validate_solution(instance, solution) -> list[str]`, `assert_valid_solution(instance, solution)`

### Data Pipeline (`src/data/`)
- `src/data/deckstrings.py` — Pure-Python Blizzard Base64 varint decoder/encoder (`decode_deckstring`, `encode_deckstring`, `extract_deckstring`), including sideboards.
- `src/data/hearthstonejson.py` — Downloads and normalizes `data/raw/cards.collectible.json` into `CardCatalog` (`load_card_catalog`, `download_cards_json`).
- `src/data/parser.py` — CLI & `build_instance()` combining `data/raw/decks.json` + `CardCatalog` into `data/processed/meta_snapshot.json` (25 real decks, 271 cards, 119 shared cards).
- `src/data/generator.py` — CLI & `generate_instance(...)` creating synthetic SUKP instances with Zipf card popularity (`zipf_alpha=1.15`), cost-correlated winrates, player profiles (`beginner`/`mid`/`veteran`), and optional `with_matchups=True` for Conquest mode.

### Solvers (`src/solvers/`)
Every solver exposes `solve(instance: dict, time_limit: float | None = None, seed: int | None = None) -> dict`.
- `src/solvers/milp.py` — Exact MILP via `scipy.optimize.milp` (HiGHS). **Also hosts shared SUKP model/objective helpers:**
  - `assemble_solution(instance, *, solver, status, selected, started, upper_bound, extra)` — builds a compliant `Solution` dict, computes `minimal_crafted_cards`, `total_dust`, `total_winrate`, `runtime_sec`, `standalone_dust`, and `dust_saved_by_sharing`.
  - `paid_needs(deck, cards, owned)`, `missing_dust(deck, cards, owned)`
  - `objective_value(instance, selected)` — handles both `standard` ($\sum W_d$) and `conquest` ($\sum W_d + \lambda z$), plus `worst_matchup(instance, selected)` and `conquest_settings(player)`.
  - `build_model(instance, formulation="copies"|"counts", prune=True) -> SukpModel`
- `src/solvers/lp.py` — LP relaxation via `scipy.optimize.linprog` (HiGHS). Exposes `solve()`, `solve_relaxation(instance, fixed=..., model=...) -> LpRelaxation` (reusable in B&B nodes!), `round_relaxation()`, and `dive()`. Reports `upper_bound`, `extra["shadow_price_dust"]`, and `extra["shadow_price_deck_slot"]`.
- `src/solvers/greedy.py` — Fast baseline using a lazy min-heap (`heapq`) with version counters and a `card_to_decks` reverse index to recompute marginal dust only for affected decks.
- `src/solvers/brute_force.py` — Exact combination enumeration up to `max_decks`; exports `_set_cost(instance, deck_ids)`.
- `src/solvers/bnb.py` — Custom DFS Branch & Bound sorting affordable candidates by descending winrate and pruning via top-$r$ remaining winrate bound.

### Streamlit Dashboard (`app/`)
- `app/app.py` — Main dashboard (4 tabs: Portfolio, Budget Curve, Dataset Explorer, Solver Comparison).
  - `discover_solvers()` dynamically imports `src.solvers.{greedy, milp, lp, brute_force, bnb, sa, ga}` — **new `sa.py` or `ga.py` modules appear in the UI automatically!**
  - `_format_solver_details(row)` formats `extra` diagnostics in the Comparison table.
- `app/hs_ui.py` — Custom HTML/CSS rendering for Hearthstone/HSReplay-style deck cards, shared-card badges, crafting lists, and CDN card hover previews (`load_card_visual_index`, `render_deck_html`, `render_crafting_list_html`).
- `app/i18n.py` — Bilingual dictionary `TRANSLATIONS["ru" | "en"]` and helper `t(lang, key, **kwargs)`.

---

## 3.Solver Capability Matrix

| Module | `status` values | `upper_bound` | Supports `mode == "conquest"`? | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `milp.py` | `"optimal"`, `"infeasible"`, `"timeout"` | HiGHS dual bound | **Yes** (exact `== K` + `lambda * z`) | Default `"copies"` formulation gives tighter LP relaxation than `"counts"`. |
| `lp.py` | `"optimal"` (if gap=0), `"feasible"`, `"infeasible"`, `"timeout"` | Root LP optimum | **Yes** | Runs both `round_relaxation` and `dive`, returning the better valid integer plan. |
| `greedy.py` | `"feasible"`, `"infeasible"` (Conquest `< K`), `"timeout"` | `None` | **Partial** (checks `len == K`, ignores `matchups` / `lambda * z`) | Deterministic (`seed` ignored). |
| `brute_force.py` | `"optimal"`, `"timeout"` | `best_wr` if optimal | **No** (`standard` mode only) | Tie-breaks equal winrate by lower `total_dust`. |
| `bnb.py` | `"optimal"`, `"timeout"` | `best_wr` if optimal | **No** (`standard` mode only) | Tie-breaks equal winrate by lower `total_dust`. |
| `sa.py` / `ga.py` *(planned)* | `"feasible"`, `"infeasible"` (Conquest), `"timeout"` | `None` | Optional (check `player["mode"]`) | Must use local RNG `random.Random(seed)`. |

---

## 4. Playbooks for Common Tasks

### A. Adding a New Solver (e.g., `src/solvers/sa.py` or `src/solvers/ga.py`)
1. Create `src/solvers/<name>.py` implementing:
   ```python
   def solve(
       instance: dict[str, Any],
       time_limit: float | None = None,
       seed: int | None = None,
   ) -> dict[str, Any]:
   ```
2. **Use local RNG only:** `rng = random.Random(seed)` (never `random.seed()`).
3. **Never mutate `instance`.** Measure `runtime_sec` strictly with `time.perf_counter()`.
4. Reuse `assemble_solution` (from `src/solvers/milp.py`) or `minimal_crafted_cards` (from `src/core/validator.py`) so `crafted_cards`, `total_dust`, `standalone_dust`, and `dust_saved_by_sharing` always satisfy `SPEC.md`.
5. Heuristics cannot prove optimality on their own: set `status="feasible"` (or `"timeout"` when `time_limit` expires; `"infeasible"` if `mode == "conquest"` and no $K$-deck lineup fits `budget`) and `upper_bound=None`.
6. **UI Integration:** `app/app.py` (`discover_solvers`, `SOLVER_LABELS`, `SHORT_SOLVER_LABELS`) already pre-registers `"sa"` and `"ga"`. If you add custom diagnostic keys to `extra` (e.g., `"iterations"`, `"accepted_moves"`, `"generations"`), optionally add a 2-line formatter in `_format_solver_details()` in `app/app.py`.
7. Add `tests/test_<name>.py` verifying: schema validity via `assert_valid_solution`, seed determinism (`solve(inst, seed=7) == solve(inst, seed=7)`), non-mutation of `instance`, `time_limit` handling, and quality on `_make_pdf_sharing_instance()` (from `tests/test_greedy.py`) + `meta_snapshot.json`.

### B. Adding Benchmarks & Plots (`experiments/`)
1. Place benchmark scripts in `experiments/` using relative `pathlib.Path` paths anchored at `Path(__file__).resolve().parents[1]`.
2. Deep-copy instances (`copy.deepcopy(base_instance)`) when sweeping `player["budget"]` or `player["max_decks"]`.
3. Compute optimality gap against `milp.solve()` (`total_winrate`) on tractable instances, or against `lp.solve()["upper_bound"]` on large instances. Validate every solver run with `assert_valid_solution`.

### C. Modifying the Streamlit UI (`app/`)
1. Any new user-facing string **must** be added to **both** `"ru"` and `"en"` dictionaries in `app/i18n.py` and accessed via `t(lang, "key")`.
2. Keep `@st.cache_data` functions pure; pass immutable `dataset_key` tuples and `copy.deepcopy` before invoking solvers.
3. Update or add UI helper unit tests in `tests/test_hs_ui.py`.

---

## 5. Critical Invariants & Gotchas (Read Before Debugging!)

1. **Real snapshot default budget (`3200` vs `3540`):** In `data/processed/meta_snapshot.json`, default `player["budget"]` is `3200`, while the cheapest single deck (with `CORE` cards owned) costs **`3540` dust**. Returning `selected_decks = []` and `total_winrate = 0.0` at budget `3200` is **expected and optimal**, not a bug! Override `inst["player"]["budget"]` (e.g., `5000`, `10000`, `15000`, `20000`) in tests and benchmarks.
2. **String Card IDs everywhere:** JSON keys in `instance["cards"]`, `deck["cards"]`, `player["owned_cards"]`, and `solution["crafted_cards"]` are always `str` (e.g., `"69566"`), never `int`.
3. **Positive-only `crafted_cards`:** `solution["crafted_cards"]` must omit any card with `0` crafted copies (`count > 0` strictly), and `count <= cards[cid]["cap"] - owned.get(cid, 0)`.
4. **Winrate vs Objective in Conquest:** `solution["total_winrate"]` is **always** $\sum_{d \in S} W_d$ (checked by `validator.py` within `1e-9`), even in Conquest mode where the optimization objective is $\sum_{d \in S} W_d + \lambda z$. Store the full Conquest objective and `worst_matchup` inside `solution["extra"]` (as `milp.py` and `lp.py` do).
5. **No absolute paths & no input mutation:** Tests explicitly check `inst_Copy == inst_Before` after `solve(inst)` and enforce relative `Path` usage.

---

## 6. Pre-Completion Verification Checklist

Before finishing any code change:
1. Run `assert_valid_solution(instance, solution)` on every modified/new solver across edge cases (`budget = 0`, `max_decks = None`, `meta_snapshot.json` at `budget = 12000`, synthetic Zipf instances).
2. Run `& ".\.venv\Scripts\python.exe" -m pytest -q` and ensure 100% of tests pass.

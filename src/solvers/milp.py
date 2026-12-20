"""Exact MILP solver for the deck-portfolio Set-Union Knapsack Problem (SUKP).

The model is the one from the project description, solved with
``scipy.optimize.milp`` (HiGHS branch-and-cut). Notation:

* ``x_d`` in {0, 1}: deck ``d`` is selected, ``W_d`` is its winrate;
* deck ``d`` needs ``r[d, c]`` copies of card ``c``, the player owns ``o_c``;
* one crafted copy of ``c`` costs ``p_c`` dust, ``B`` is the dust budget,
  ``K`` is ``player["max_decks"]``.

Copy-level form (``formulation="copies"``, the default)
-------------------------------------------------------
Every copy that may have to be crafted is a separate SUKP element:
``y[c, k] = 1`` means "craft the k-th missing copy of card c" (k = 1, 2).
Deck ``d`` uses the elements ``(c, k)`` with ``k <= r[d, c] - o_c``::

    max   sum_d W_d x_d                       (+ lambda * z in Conquest)
    s.t.  x_d <= y[c, k]                      for every element (c, k) of deck d
          sum_(c, k) p_c y[c, k] <= B         dust budget
          sum_d x_d <= K                      standard mode  (== K in Conquest)
          x, y binary

``y_c = sum_k y[c, k]`` is the integer crafted count of the textbook model
``o_c + y_c >= r[d, c] * x_d`` (``formulation="counts"`` builds that form
literally). Both forms have the same integer optimum, but the LP relaxation
of the copy-level form is never weaker and often tighter, which helps HiGHS
here and the upper bound in ``lp.py``.

Conquest (``player["mode"] == "conquest"``)
-------------------------------------------
Exactly ``K`` decks. A continuous ``z`` may not exceed the lineup's average
winrate against any opponent archetype ``a``::

    K * z <= sum_d M[d, a] x_d     for every archetype a

and the objective gains ``+ lambda * z``, so ``z`` is the worst average
matchup of the lineup. A missing ``M[d, a]`` falls back to ``W_d``.

Preprocessing (keeps every integer-feasible plan)
-------------------------------------------------
* cards with ``dust_cost == 0`` never touch the budget, so they get no ``y``;
* a deck whose own missing cards already cost more than ``B`` can never be
  selected, so it gets no column (``x_d = 0``); this also tightens the LP.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array, csr_array

from src.core.validator import minimal_crafted_cards

SOLVER_NAME = "milp"
FORMULATIONS: tuple[str, ...] = ("copies", "counts")
DEFAULT_FORMULATION = "copies"

# A binary x_d returned by HiGHS counts as 1 when it is above this threshold.
SELECTION_THRESHOLD = 0.5


@dataclass(frozen=True, eq=False)
class SukpModel:
    """SUKP model in matrix form, shared by ``milp.py`` and ``lp.py``.

    The variable vector is ``v = [x (decks), y (crafting units), z (optional)]``
    and the problem is ``min c @ v`` (the winrate objective with its sign
    flipped) subject to ``a_ub @ v <= b_ub``, ``a_eq @ v == b_eq`` and
    ``lower <= v <= upper``.
    """

    formulation: str
    mode: str
    max_decks: int | None
    conquest_lambda: float
    deck_ids: tuple[str, ...]
    pruned_deck_ids: tuple[str, ...]
    units: tuple[tuple[str, int], ...]
    archetypes: tuple[str, ...]
    c: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    integrality: np.ndarray
    a_ub: csr_array
    b_ub: np.ndarray
    a_eq: csr_array | None
    b_eq: np.ndarray | None
    budget_row: int
    cardinality_row: int | None
    z_index: int | None

    @property
    def num_decks(self) -> int:
        """Number of deck columns ``x`` (decks that survived preprocessing)."""
        return len(self.deck_ids)

    @property
    def num_variables(self) -> int:
        """Total number of variables ``x``, ``y`` and ``z``."""
        return int(self.c.size)

    @property
    def num_integer_variables(self) -> int:
        """Number of variables declared integer in the MILP."""
        return int(np.count_nonzero(self.integrality))

    @property
    def num_constraints(self) -> int:
        """Total number of linear rows (inequalities and equalities)."""
        eq_rows = 0 if self.a_eq is None else int(self.a_eq.shape[0])
        return int(self.a_ub.shape[0]) + eq_rows

    @property
    def cardinality_is_equality(self) -> bool:
        """True in Conquest, where ``sum x == K`` lives in ``a_eq``."""
        return self.mode == "conquest"

    def constraints(self) -> list[LinearConstraint]:
        """Return the rows as ``scipy.optimize.LinearConstraint`` objects."""
        rows = [LinearConstraint(self.a_ub, -np.inf, self.b_ub)]
        if self.a_eq is not None and self.b_eq is not None:
            rows.append(LinearConstraint(self.a_eq, self.b_eq, self.b_eq))
        return rows

    def stats(self) -> dict[str, Any]:
        """Model size summary for ``Solution["extra"]``."""
        return {
            "formulation": self.formulation,
            "num_variables": self.num_variables,
            "num_integer_variables": self.num_integer_variables,
            "num_constraints": self.num_constraints,
            "decks_in_model": self.num_decks,
            "decks_pruned": len(self.pruned_deck_ids),
        }


# ---------------------------------------------------------------------------
# Helpers shared with lp.py
# ---------------------------------------------------------------------------


def paid_needs(
    deck: Mapping[str, Any],
    cards: Mapping[str, Mapping[str, Any]],
    owned: Mapping[str, int],
) -> dict[str, int]:
    """Return ``{card_id: missing copies}`` for the paid cards a deck still lacks."""
    needs: dict[str, int] = {}
    for cid, req in deck["cards"].items():
        missing = int(req) - int(owned.get(cid, 0))
        if missing > 0 and int(cards[cid]["dust_cost"]) > 0:
            needs[cid] = missing
    return needs


def missing_dust(
    deck: Mapping[str, Any],
    cards: Mapping[str, Mapping[str, Any]],
    owned: Mapping[str, int],
) -> int:
    """Dust needed to complete a deck given the copies in ``owned``.

    With the player's collection this is the deck's stand-alone price; with
    the collection plus already crafted copies it is the marginal price.
    """
    return sum(
        int(cards[cid]["dust_cost"]) * missing
        for cid, missing in paid_needs(deck, cards, owned).items()
    )


def conquest_settings(player: Mapping[str, Any]) -> tuple[bool, float]:
    """Return ``(is_conquest, lambda)``; lambda only matters in Conquest mode."""
    is_conquest = player["mode"] == "conquest"
    if not is_conquest:
        return False, 0.0
    lam = float(player.get("conquest_lambda") or 0.0)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f"player['conquest_lambda'] must be a finite number >= 0, got {lam!r}")
    return True, lam


def unique_classes_enabled(player: Mapping[str, Any]) -> bool:
    """Return True when at most one deck per card_class may be selected."""
    return bool(player.get("unique_classes", False))


def archetypes_of(matchups: Any) -> tuple[str, ...]:
    """Sorted union of opponent archetypes over all matchup rows."""
    if not isinstance(matchups, Mapping):
        return ()
    found: set[str] = set()
    for row in matchups.values():
        if isinstance(row, Mapping):
            found.update(str(arch) for arch in row)
    return tuple(sorted(found))


def matchup_value(instance: Mapping[str, Any], deck: Mapping[str, Any], archetype: str) -> float:
    """``M[d, a]``, or the deck winrate when the matchup is not given."""
    matchups = instance.get("matchups") or {}
    row = matchups.get(deck["id"]) or {}
    return float(row.get(archetype, deck["winrate"]))


def worst_matchup(instance: Mapping[str, Any], selected: Sequence[str]) -> float | None:
    """Lowest average winrate of the lineup against a single opponent archetype."""
    archetypes = archetypes_of(instance.get("matchups"))
    if not archetypes or not selected:
        return None
    decks_by_id = {deck["id"]: deck for deck in instance["decks"]}
    lineup = [decks_by_id[did] for did in selected]
    return min(
        sum(matchup_value(instance, deck, arch) for deck in lineup) / len(lineup)
        for arch in archetypes
    )


def objective_value(instance: Mapping[str, Any], selected: Sequence[str]) -> float:
    """Model objective of a plan: total winrate, plus ``lambda * z`` in Conquest."""
    decks_by_id = {deck["id"]: deck for deck in instance["decks"]}
    total = sum(float(decks_by_id[did]["winrate"]) for did in selected)
    is_conquest, lam = conquest_settings(instance["player"])
    if is_conquest and lam > 0.0:
        worst = worst_matchup(instance, selected)
        if worst is not None:
            total += lam * worst
    return total


def finite_or_none(value: Any) -> float | None:
    """Convert solver numbers to ``float``; ``None`` for missing/inf/nan."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def assemble_solution(
    instance: Mapping[str, Any],
    *,
    solver: str,
    status: str,
    selected: Iterable[str],
    started: float,
    upper_bound: float | None,
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a SPEC.md ``Solution`` dict from a set of selected deck ids.

    Crafted cards are the minimal ones for the chosen decks, so ``total_dust``
    never exceeds what the model paid for. ``runtime_sec`` is measured here,
    after all post-processing, with ``time.perf_counter()``.
    """
    cards = instance["cards"]
    owned = instance["player"]["owned_cards"]
    order = {deck["id"]: idx for idx, deck in enumerate(instance["decks"])}
    decks_by_id = {deck["id"]: deck for deck in instance["decks"]}

    chosen = sorted(set(selected), key=order.__getitem__)
    crafted = minimal_crafted_cards(instance, chosen) if chosen else {}
    total_dust = sum(int(cards[cid]["dust_cost"]) * int(cnt) for cid, cnt in crafted.items())
    total_winrate = float(sum(float(decks_by_id[did]["winrate"]) for did in chosen))
    alone = sum(missing_dust(decks_by_id[did], cards, owned) for did in chosen)

    full_extra = dict(extra)
    full_extra["standalone_dust"] = int(alone)
    full_extra["dust_saved_by_sharing"] = int(alone - total_dust)

    return {
        "solver": solver,
        "status": status,
        "selected_decks": chosen,
        "crafted_cards": crafted,
        "total_winrate": total_winrate,
        "total_dust": int(total_dust),
        "runtime_sec": time.perf_counter() - started,
        "upper_bound": None if upper_bound is None else float(upper_bound),
        "extra": full_extra,
    }


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def build_model(
    instance: Mapping[str, Any],
    *,
    formulation: str = DEFAULT_FORMULATION,
    prune: bool = True,
) -> SukpModel:
    """Build the SUKP MILP of the module docstring in sparse matrix form.

    ``formulation`` is ``"copies"`` (binary ``y`` per missing copy, default) or
    ``"counts"`` (one integer ``y_c`` per card, the textbook form). With
    ``prune=False`` decks that cannot be afforded alone keep their column.
    The instance is only read, never modified.
    """
    if formulation not in FORMULATIONS:
        raise ValueError(f"formulation must be one of {FORMULATIONS}, got {formulation!r}")

    cards = instance["cards"]
    player = instance["player"]
    owned = player["owned_cards"]
    budget = int(player["budget"])
    mode = str(player["mode"])
    raw_max = player["max_decks"]
    max_decks = None if raw_max is None else int(raw_max)
    is_conquest, lam = conquest_settings(player)
    if is_conquest and (max_decks is None or max_decks < 1):
        raise ValueError(f"Conquest mode needs an integer max_decks >= 1, got {raw_max!r}")

    # 1. Deck columns x_d (decks that are affordable on their own).
    deck_ids: list[str] = []
    winrates: list[float] = []
    deck_needs: list[dict[str, int]] = []
    decks_in_model: list[Mapping[str, Any]] = []
    pruned: list[str] = []
    for deck in instance["decks"]:
        needs = paid_needs(deck, cards, owned)
        cost = sum(int(cards[cid]["dust_cost"]) * n for cid, n in needs.items())
        if prune and cost > budget:
            pruned.append(deck["id"])
            continue
        deck_ids.append(deck["id"])
        winrates.append(float(deck["winrate"]))
        deck_needs.append(needs)
        decks_in_model.append(deck)
    n_x = len(deck_ids)

    # 2. Crafting columns y: one per missing copy ("copies") or per card ("counts").
    max_missing: dict[str, int] = {}
    for needs in deck_needs:
        for cid, missing in needs.items():
            max_missing[cid] = max(max_missing.get(cid, 0), missing)

    units: list[tuple[str, int]] = []
    unit_col: dict[tuple[str, int], int] = {}
    for cid, top in max_missing.items():
        levels = range(1, top + 1) if formulation == "copies" else (0,)
        for level in levels:
            unit_col[(cid, level)] = n_x + len(units)
            units.append((cid, level))

    # 3. Optional Conquest variable z (only when it can change the optimum).
    archetypes = archetypes_of(instance.get("matchups")) if is_conquest and lam > 0.0 else ()
    use_z = bool(archetypes)
    n_vars = n_x + len(units) + (1 if use_z else 0)
    z_index = n_vars - 1 if use_z else None

    c = np.zeros(n_vars)
    c[:n_x] = -np.asarray(winrates, dtype=float)
    lower = np.zeros(n_vars)
    upper = np.ones(n_vars)
    integrality = np.ones(n_vars, dtype=np.int8)
    if formulation == "counts":
        for (cid, _level), col in unit_col.items():
            upper[col] = float(max_missing[cid])
    if z_index is not None:
        c[z_index] = -lam
        integrality[z_index] = 0

    # 4. Inequality rows a_ub @ v <= b_ub, stored as sparse triplets.
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []

    def add_row(entries: Iterable[tuple[int, float]], bound: float) -> int:
        row_idx = len(rhs)
        for col, coef in entries:
            rows.append(row_idx)
            cols.append(col)
            vals.append(coef)
        rhs.append(bound)
        return row_idx

    # Coverage: a selected deck needs every element it uses.
    for i, needs in enumerate(deck_needs):
        for cid, missing in needs.items():
            if formulation == "copies":
                for level in range(1, missing + 1):
                    add_row(((i, 1.0), (unit_col[(cid, level)], -1.0)), 0.0)
            else:
                add_row(((i, float(missing)), (unit_col[(cid, 0)], -1.0)), 0.0)

    # Budget: each crafted copy is paid once, however many decks use it.
    budget_row = add_row(
        ((col, float(cards[cid]["dust_cost"])) for (cid, _level), col in unit_col.items()),
        float(budget),
    )

    # Number of decks: <= K in standard mode, == K (separate row) in Conquest.
    cardinality_row: int | None = None
    a_eq: csr_array | None = None
    b_eq: np.ndarray | None = None
    if is_conquest:
        assert max_decks is not None
        a_eq = coo_array(
            (np.ones(n_x), (np.zeros(n_x, dtype=np.int64), np.arange(n_x, dtype=np.int64))),
            shape=(1, n_vars),
        ).tocsr()
        b_eq = np.array([float(max_decks)])
        cardinality_row = 0
    elif max_decks is not None:
        cardinality_row = add_row(((i, 1.0) for i in range(n_x)), float(max_decks))

    # Conquest robustness: K * z <= sum_d M[d, a] x_d for every archetype a.
    if z_index is not None:
        assert max_decks is not None
        for arch in archetypes:
            entries = [(z_index, float(max_decks))]
            for i, deck in enumerate(decks_in_model):
                value = matchup_value(instance, deck, arch)
                if value != 0.0:
                    entries.append((i, -value))
            add_row(entries, 0.0)

    # Unique classes: at most one deck per card_class.
    if unique_classes_enabled(player):
        class_groups: dict[str, list[int]] = {}
        for i, deck in enumerate(decks_in_model):
            cls = str(deck["card_class"])
            class_groups.setdefault(cls, []).append(i)
        for indices in class_groups.values():
            if len(indices) >= 2:
                add_row(((i, 1.0) for i in indices), 1.0)

    a_ub = coo_array(
        (np.asarray(vals, dtype=float), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
        shape=(len(rhs), n_vars),
    ).tocsr()

    return SukpModel(
        formulation=formulation,
        mode=mode,
        max_decks=max_decks,
        conquest_lambda=lam,
        deck_ids=tuple(deck_ids),
        pruned_deck_ids=tuple(pruned),
        units=tuple(units),
        archetypes=archetypes,
        c=c,
        lower=lower,
        upper=upper,
        integrality=integrality,
        a_ub=a_ub,
        b_ub=np.asarray(rhs, dtype=float),
        a_eq=a_eq,
        b_eq=b_eq,
        budget_row=budget_row,
        cardinality_row=cardinality_row,
        z_index=z_index,
    )


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


def _conquest_extra(instance: Mapping[str, Any], model: SukpModel, selected: Sequence[str]) -> dict[str, Any]:
    if model.mode != "conquest":
        return {}
    return {
        "conquest_lambda": model.conquest_lambda,
        "worst_matchup": worst_matchup(instance, selected),
    }


def solve_milp(
    instance: dict[str, Any],
    *,
    time_limit: float | None = None,
    formulation: str = DEFAULT_FORMULATION,
    prune: bool = True,
) -> dict[str, Any]:
    """Solve the SUKP exactly with HiGHS; ``solve`` is this with the defaults.

    Status mapping: proven optimum -> ``"optimal"``; time limit with an
    incumbent -> ``"timeout"`` with that plan; time limit without one ->
    ``"timeout"`` with an empty plan; no plan with exactly ``K`` decks in
    Conquest -> ``"infeasible"``. ``upper_bound`` is HiGHS's dual bound on the
    objective (``sum W_d x_d + lambda * z``).
    """
    started = time.perf_counter()
    model = build_model(instance, formulation=formulation, prune=prune)
    extra: dict[str, Any] = model.stats()

    def finish(status: str, selected: Sequence[str], bound: float | None) -> dict[str, Any]:
        extra.update(_conquest_extra(instance, model, selected))
        extra["objective"] = None if status == "infeasible" else objective_value(instance, selected)
        return assemble_solution(
            instance,
            solver=SOLVER_NAME,
            status=status,
            selected=selected,
            started=started,
            upper_bound=bound,
            extra=extra,
        )

    if model.num_decks == 0:
        # Nothing is affordable: empty plan is optimal, Conquest has no K decks.
        if model.mode == "conquest":
            extra["message"] = "No deck fits into the budget, so no lineup of exactly K decks exists."
            return finish("infeasible", [], None)
        extra["message"] = "No deck fits into the budget; the empty plan is optimal."
        return finish("optimal", [], 0.0)

    options: dict[str, Any] = {"mip_rel_gap": 0.0, "presolve": True}
    if time_limit is not None:
        remaining = float(time_limit) - (time.perf_counter() - started)
        if remaining <= 0.0:
            extra["message"] = "Time limit reached before the solver started."
            return finish("timeout", [], None)
        options["time_limit"] = remaining

    res = milp(
        c=model.c,
        integrality=model.integrality,
        bounds=Bounds(model.lower, model.upper),
        constraints=model.constraints(),
        options=options,
    )
    extra["message"] = str(res.message)
    extra["mip_node_count"] = int(getattr(res, "mip_node_count", 0) or 0)
    extra["mip_gap"] = finite_or_none(getattr(res, "mip_gap", None))

    dual = finite_or_none(getattr(res, "mip_dual_bound", None))
    bound = None if dual is None else -dual  # we minimised -objective

    if res.status == 2:
        return finish("infeasible", [], None)
    if res.status not in (0, 1):
        raise RuntimeError(f"HiGHS failed on the SUKP model (status {res.status}): {res.message}")

    selected: list[str] = []
    if res.x is not None:
        x = np.asarray(res.x[: model.num_decks])
        selected = [did for did, val in zip(model.deck_ids, x) if val > SELECTION_THRESHOLD]

    if res.status == 0:
        objective = objective_value(instance, selected)
        bound = objective if bound is None else max(bound, objective)
        return finish("optimal", selected, bound)

    # status 1: time/node limit; keep the incumbent if HiGHS found one.
    if bound is not None:
        bound = max(bound, objective_value(instance, selected))
    return finish("timeout", selected, bound)


def solve(
    instance: dict[str, Any],
    time_limit: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Exact reference solver: the SUKP MILP solved by ``scipy.optimize.milp``.

    Works for both modes: standard (at most ``K`` decks) and Conquest
    (exactly ``K`` decks plus ``conquest_lambda * z`` for the worst matchup).
    HiGHS is deterministic, so ``seed`` is accepted for the common signature
    and ignored. The input instance is never modified.
    """
    del seed  # HiGHS branch-and-cut is deterministic.
    return solve_milp(instance, time_limit=time_limit)


if __name__ == "__main__":
    import copy
    from pathlib import Path

    from src.core.schema import load_instance
    from src.core.validator import assert_valid_solution
    from src.data.generator import generate_instance

    project_root = Path(__file__).resolve().parents[2]
    meta = load_instance(project_root / "data" / "processed" / "meta_snapshot.json")
    print("MILP на реальном снимке меты (K = 3):")
    for budget in (3200, 5000, 10000, 15000, 20000):
        inst = copy.deepcopy(meta)
        inst["player"]["budget"] = budget
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        print(
            f"  бюджет {budget:>5}: {sol['status']}, винрейт {sol['total_winrate']:.3f}, "
            f"пыль {sol['total_dust']}, колоды {sol['selected_decks']}, "
            f"{sol['runtime_sec'] * 1000:.1f} мс"
        )

    print("Conquest (синтетика, K = 3, ровно 3 колоды):")
    for lam in (0.0, 1.0, 3.0):
        inst = generate_instance(
            num_decks=20, num_cards=220, budget=9000, max_decks=3,
            profile="mid", seed=6, with_matchups=True, conquest_lambda=lam,
        )
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        worst = sol["extra"].get("worst_matchup")
        worst_text = "-" if worst is None else f"{worst:.3f}"
        print(
            f"  lambda = {lam}: {sol['status']}, колоды {sol['selected_decks']}, "
            f"винрейт {sol['total_winrate']:.3f}, худший матчап {worst_text}"
        )

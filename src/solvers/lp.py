"""LP relaxation of the SUKP model: upper bound and shadow price of dust.

Dropping integrality from the MILP of ``milp.py`` (``0 <= x_d, y <= 1``) lets
the solver take "a fraction of a deck". Every integer plan stays feasible,
so the LP optimum, found by ``scipy.optimize.linprog`` (HiGHS), is an upper
bound on the best achievable objective. It is returned as ``upper_bound``.

Shadow price of dust
--------------------
It is the dual value of the budget row ``sum_(c, k) p_c y[c, k] <= B``.
``linprog`` minimises ``-objective`` and reports
``ineqlin.marginals = d(min value) / dB <= 0``, so::

    shadow_price_dust = -marginal = d(LP bound) / dB     (winrate per 1 dust)

It tells how much the bound grows for every extra unit of dust and is 0 when
the budget is not the scarce resource (for example when ``K`` binds first).
The dual of ``sum_d x_d <= K`` is reported the same way as
``extra["shadow_price_deck_slot"]`` (winrate per one more allowed deck).

Integer plan
------------
``solve`` also turns the fractional optimum into a valid plan so that its
output passes ``assert_valid_solution``. Two plans are built and the better
one is returned:

* rounding: decks go in decreasing order of ``x*_d`` and each one is taken
  if its still missing cards fit into the rest of the budget;
* diving: the largest fractional ``x*_d`` is fixed to 1 (or to 0 if that is
  infeasible) and the LP is solved again, until its optimum is integral.

If the plan reaches the bound, it is provably optimal (status
``"optimal"``); otherwise the status is ``"feasible"``. The bound and the
shadow price always come from the first (root) LP.

``solve_relaxation`` exposes the raw LP with decks fixed to 0 or 1, which is
exactly the bound a Branch and Bound node needs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog

from src.core.validator import minimal_crafted_cards
from src.solvers.milp import (
    DEFAULT_FORMULATION,
    SukpModel,
    assemble_solution,
    build_model,
    conquest_settings,
    missing_dust,
    objective_value,
    unique_classes_enabled,
    worst_matchup,
)

SOLVER_NAME = "lp"

# A rounded plan this close to the LP bound is reported as proven optimal.
OPTIMALITY_TOL = 1e-7
# x*_d strictly between these margins counts as a fractional deck.
FRACTIONAL_TOL = 1e-6
# Upper limit on extra LP solves spent by the diving heuristic.
MAX_DIVE_SOLVES = 50


@dataclass(frozen=True, eq=False)
class LpRelaxation:
    """Result of one LP relaxation solve.

    ``bound`` is the LP optimum of ``sum W_d x_d (+ lambda * z)``, an upper
    bound for the MILP with the same fixings. ``deck_values`` has ``x*_d``
    for every deck of the instance (0.0 for decks outside the model).
    """

    status: str
    bound: float | None
    deck_values: dict[str, float]
    shadow_price_dust: float | None
    shadow_price_deck_slot: float | None
    z_value: float | None
    message: str
    runtime_sec: float
    model: SukpModel


def _clean_dual(value: float, *, nonnegative: bool) -> float:
    """Remove ``-0.0`` and solver round-off from a dual value.

    The dual of a ``<=`` row of a maximisation is >= 0 in exact arithmetic,
    so a slightly negative value from HiGHS (tolerance noise) becomes 0.0.
    """
    number = float(value) + 0.0
    if nonnegative:
        number = max(number, 0.0)
    return 0.0 if abs(number) < 1e-12 else number


def solve_relaxation(
    instance: Mapping[str, Any],
    *,
    fixed: Mapping[str, int] | None = None,
    time_limit: float | None = None,
    formulation: str = DEFAULT_FORMULATION,
    prune: bool = True,
    model: SukpModel | None = None,
) -> LpRelaxation:
    """Solve the LP relaxation of the SUKP model.

    ``fixed`` maps deck ids to 0 (deck excluded) or 1 (deck included), as in a
    Branch and Bound node. Pass a ``model`` from ``build_model`` to reuse it
    across many calls. Fixing a deck that does not fit into the budget even
    alone to 1 makes the relaxation infeasible. Status is ``"optimal"``,
    ``"infeasible"`` or ``"timeout"``.
    """
    started = time.perf_counter()
    if model is None:
        model = build_model(instance, formulation=formulation, prune=prune)

    def result(
        status: str,
        *,
        bound: float | None = None,
        x: Sequence[float] | None = None,
        dust: float | None = None,
        slot: float | None = None,
        z: float | None = None,
        message: str = "",
    ) -> LpRelaxation:
        values = {deck["id"]: 0.0 for deck in instance["decks"]}
        if x is not None:
            for did, val in zip(model.deck_ids, x):
                values[did] = min(1.0, max(0.0, float(val)))
        return LpRelaxation(
            status=status,
            bound=bound,
            deck_values=values,
            shadow_price_dust=dust,
            shadow_price_deck_slot=slot,
            z_value=z,
            message=message,
            runtime_sec=time.perf_counter() - started,
            model=model,
        )

    lower = model.lower.copy()
    upper = model.upper.copy()
    column = {did: idx for idx, did in enumerate(model.deck_ids)}
    known = {deck["id"] for deck in instance["decks"]}
    for did, value in (fixed or {}).items():
        if did not in known:
            raise KeyError(f"Unknown deck id {did!r}")
        if value not in (0, 1):
            raise ValueError(f"fixed[{did!r}] must be 0 or 1, got {value!r}")
        if did in column:
            lower[column[did]] = upper[column[did]] = float(value)
        elif value == 1:
            return result(
                "infeasible",
                message=f"Deck {did!r} is fixed to 1 but does not fit into the budget alone.",
            )

    if model.num_decks == 0:
        if model.cardinality_is_equality:
            return result("infeasible", message="No deck fits into the budget, so no K-deck lineup exists.")
        slot = None if model.cardinality_row is None else 0.0
        return result("optimal", bound=0.0, dust=0.0, slot=slot, message="No deck fits into the budget.")

    options: dict[str, Any] = {"presolve": True}
    if time_limit is not None:
        remaining = float(time_limit) - (time.perf_counter() - started)
        if remaining <= 0.0:
            return result("timeout", message="Time limit reached before the LP solver started.")
        options["time_limit"] = remaining

    res = linprog(
        model.c,
        A_ub=model.a_ub,
        b_ub=model.b_ub,
        A_eq=model.a_eq,
        b_eq=model.b_eq,
        bounds=np.column_stack((lower, upper)),
        method="highs",
        options=options,
    )
    if res.status == 2:
        return result("infeasible", message=str(res.message))
    if res.status == 1:
        return result("timeout", message=str(res.message))
    if res.status != 0:
        raise RuntimeError(f"HiGHS failed on the LP relaxation (status {res.status}): {res.message}")

    # linprog minimised -objective: flip the sign of the value and of the duals.
    dust = _clean_dual(-res.ineqlin.marginals[model.budget_row], nonnegative=True)
    slot: float | None = None
    if model.cardinality_row is not None:
        if model.cardinality_is_equality:
            slot = _clean_dual(-res.eqlin.marginals[model.cardinality_row], nonnegative=False)
        else:
            slot = _clean_dual(-res.ineqlin.marginals[model.cardinality_row], nonnegative=True)
    z = None if model.z_index is None else float(res.x[model.z_index])
    return result(
        "optimal",
        bound=-float(res.fun),
        x=res.x[: model.num_decks],
        dust=dust,
        slot=slot,
        z=z,
        message=str(res.message),
    )


# ---------------------------------------------------------------------------
# Rounding the fractional optimum into a valid plan
# ---------------------------------------------------------------------------


def _add_deck(deck: Mapping[str, Any], have: dict[str, int]) -> None:
    for cid, req in deck["cards"].items():
        if int(req) > have.get(cid, 0):
            have[cid] = int(req)


def _fill_in_order(
    instance: Mapping[str, Any],
    ordered: Sequence[Mapping[str, Any]],
    limit: int | None,
) -> list[str]:
    """Take decks in the given order while their missing cards fit the budget.

    The order is swept again while something was added, because a deck that
    did not fit earlier can become cheaper once later decks crafted its cards.
    """
    cards = instance["cards"]
    player = instance["player"]
    have = {cid: int(cnt) for cid, cnt in player["owned_cards"].items()}
    remaining = int(player["budget"])
    enforce_unique = unique_classes_enabled(player)
    used_classes: set[str] = set()
    chosen: list[str] = []
    chosen_set: set[str] = set()

    added = True
    while added and (limit is None or len(chosen) < limit):
        added = False
        for deck in ordered:
            if limit is not None and len(chosen) >= limit:
                break
            if deck["id"] in chosen_set:
                continue
            cls = str(deck["card_class"])
            if enforce_unique and cls in used_classes:
                continue
            cost = missing_dust(deck, cards, have)
            if cost <= remaining:
                chosen.append(deck["id"])
                chosen_set.add(deck["id"])
                if enforce_unique:
                    used_classes.add(cls)
                remaining -= cost
                _add_deck(deck, have)
                added = True
    return chosen


def _fill_cheapest_first(
    instance: Mapping[str, Any],
    decks: Sequence[Mapping[str, Any]],
    deck_values: Mapping[str, float],
    limit: int,
) -> list[str]:
    """Feasibility fallback for Conquest: always add the cheapest next deck."""
    cards = instance["cards"]
    player = instance["player"]
    have = {cid: int(cnt) for cid, cnt in player["owned_cards"].items()}
    remaining = int(player["budget"])
    enforce_unique = unique_classes_enabled(player)
    used_classes: set[str] = set()
    index = {deck["id"]: idx for idx, deck in enumerate(instance["decks"])}
    pool = list(decks)
    chosen: list[str] = []

    while len(chosen) < limit:
        best: tuple[tuple[float, float, float, int], Mapping[str, Any], int] | None = None
        for deck in pool:
            cls = str(deck["card_class"])
            if enforce_unique and cls in used_classes:
                continue
            cost = missing_dust(deck, cards, have)
            if cost > remaining:
                continue
            key = (
                float(cost),
                -deck_values.get(deck["id"], 0.0),
                -float(deck["winrate"]),
                index[deck["id"]],
            )
            if best is None or key < best[0]:
                best = (key, deck, cost)
        if best is None:
            break
        _key, deck, cost = best
        chosen.append(deck["id"])
        if enforce_unique:
            used_classes.add(str(deck["card_class"]))
        remaining -= cost
        _add_deck(deck, have)
        pool.remove(deck)
    return chosen


def _density(instance: Mapping[str, Any]) -> dict[str, float]:
    """Winrate per dust of each deck alone (``inf`` for decks that are free).

    The LP optimum often gives many decks the same ``x*_d``; among those the
    LP is indifferent, and, as in the fractional knapsack, denser decks are
    the natural ones to take first.
    """
    cards = instance["cards"]
    owned = instance["player"]["owned_cards"]
    density: dict[str, float] = {}
    for deck in instance["decks"]:
        cost = missing_dust(deck, cards, owned)
        density[deck["id"]] = math.inf if cost == 0 else float(deck["winrate"]) / cost
    return density


def _lp_priority(value: float) -> float:
    """``x*_d`` rounded so that solver noise does not break ties between decks."""
    return round(float(value), 9)


def round_relaxation(
    instance: Mapping[str, Any],
    deck_values: Mapping[str, float],
    *,
    first: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Turn fractional ``x*`` into a valid integer selection.

    Decks listed in ``first`` (a plan that is already feasible) are taken
    first; the rest are tried in decreasing ``x*_d`` (ties: higher winrate per
    dust, then instance order). In Conquest, if this does not reach exactly
    ``K`` decks, a cheapest-first fill is tried. Returns
    ``(deck ids, method name)``; in Conquest the list can be shorter than
    ``K`` when both attempts fail.
    """
    cards = instance["cards"]
    player = instance["player"]
    owned = player["owned_cards"]
    budget = int(player["budget"])
    raw_max = player["max_decks"]
    limit = None if raw_max is None else int(raw_max)
    is_conquest, _lam = conquest_settings(player)

    index = {deck["id"]: idx for idx, deck in enumerate(instance["decks"])}
    decks_by_id = {deck["id"]: deck for deck in instance["decks"]}
    density = _density(instance)
    head = [decks_by_id[did] for did in first]
    head_ids = set(first)
    affordable = [deck for deck in instance["decks"] if missing_dust(deck, cards, owned) <= budget]

    tail = sorted(
        (deck for deck in affordable if deck["id"] not in head_ids),
        key=lambda deck: (
            -_lp_priority(deck_values.get(deck["id"], 0.0)),
            -density[deck["id"]],
            index[deck["id"]],
        ),
    )
    chosen = _fill_in_order(instance, head + tail, limit)
    if not is_conquest or limit is None or len(chosen) == limit:
        return chosen, "lp_order"
    return _fill_cheapest_first(instance, affordable, deck_values, limit), "cheapest_first"


def dive(
    instance: Mapping[str, Any],
    root: LpRelaxation,
    *,
    deadline: float | None = None,
    max_solves: int = MAX_DIVE_SOLVES,
) -> tuple[list[str], int]:
    """LP diving: fix the largest fractional ``x*_d`` to 1 (or 0) and re-solve.

    Each step fixes one more deck, so the dive stops after at most one step
    per deck: when the LP optimum becomes integral, when both fixings fail,
    or when ``max_solves`` / the deadline is reached. The last LP solution is
    then rounded with the decks fixed to 1 taken first (for an integral
    optimum this is exactly its plan). Fixing to 1 is skipped without an LP
    solve when the decks fixed to 1 plus this one do not fit into the budget.
    Returns ``(plan, number of extra LP solves)``.
    """
    if root.status != "optimal":
        raise ValueError(f"Diving needs an optimal root relaxation, got status {root.status!r}")
    model = root.model
    cards = instance["cards"]
    budget = int(instance["player"]["budget"])
    density = _density(instance)
    index = {deck["id"]: idx for idx, deck in enumerate(instance["decks"])}
    fixed: dict[str, int] = {}
    relax = root
    solves = 0

    def ones() -> list[str]:
        return [did for did, val in fixed.items() if val == 1]

    def fits_with(did: str) -> bool:
        lineup = ones() + [did]
        if model.max_decks is not None and len(lineup) > model.max_decks:
            return False
        crafted = minimal_crafted_cards(instance, lineup)
        return sum(int(cards[cid]["dust_cost"]) * n for cid, n in crafted.items()) <= budget

    def out_of_time() -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    while solves < max_solves and not out_of_time():
        fractional = [
            did
            for did, val in relax.deck_values.items()
            if did not in fixed and FRACTIONAL_TOL < val < 1.0 - FRACTIONAL_TOL
        ]
        if not fractional:
            break
        pick = max(
            fractional,
            key=lambda did: (_lp_priority(relax.deck_values[did]), density[did], -index[did]),
        )
        next_relax: LpRelaxation | None = None
        for value in (1, 0) if fits_with(pick) else (0,):
            if solves >= max_solves or out_of_time():
                break
            remaining = None if deadline is None else deadline - time.perf_counter()
            trial = solve_relaxation(instance, fixed={**fixed, pick: value}, model=model, time_limit=remaining)
            solves += 1
            if trial.status == "optimal":
                fixed[pick] = value
                next_relax = trial
                break
        if next_relax is None:
            break
        relax = next_relax

    plan, _method = round_relaxation(instance, relax.deck_values, first=ones())
    return plan, solves


# ---------------------------------------------------------------------------
# Solver with the common SPEC.md signature
# ---------------------------------------------------------------------------


def solve(
    instance: dict[str, Any],
    time_limit: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """LP relaxation solver: upper bound, shadow price of dust and a rounded plan.

    ``upper_bound`` is the LP optimum, ``extra["shadow_price_dust"]`` the dual
    value of the budget, ``extra["lp_deck_values"]`` the fractional ``x*``.
    The returned plan is LP-rounded and always valid. HiGHS is deterministic,
    so ``seed`` is ignored. The input instance is never modified.
    """
    del seed  # The LP and the rounding are deterministic.
    started = time.perf_counter()
    relax = solve_relaxation(instance, time_limit=time_limit)
    model = relax.model

    extra: dict[str, Any] = model.stats()
    extra.update(
        {
            "lp_status": relax.status,
            "lp_objective": relax.bound,
            "shadow_price_dust": relax.shadow_price_dust,
            "shadow_price_deck_slot": relax.shadow_price_deck_slot,
            "lp_deck_values": {
                did: round(val, 6) for did, val in relax.deck_values.items() if val > 1e-9
            },
            "fractional_decks": sum(
                1 for val in relax.deck_values.values() if FRACTIONAL_TOL < val < 1.0 - FRACTIONAL_TOL
            ),
            "message": relax.message,
        }
    )
    if model.mode == "conquest":
        extra["conquest_lambda"] = model.conquest_lambda
        extra["lp_worst_matchup"] = relax.z_value

    def finish(status: str, selected: Sequence[str], bound: float | None) -> dict[str, Any]:
        return assemble_solution(
            instance,
            solver=SOLVER_NAME,
            status=status,
            selected=selected,
            started=started,
            upper_bound=bound,
            extra=extra,
        )

    extra["root_lp_sec"] = relax.runtime_sec
    if relax.status == "infeasible":
        extra["proven_infeasible"] = True
        return finish("infeasible", [], None)
    if relax.status == "timeout" or relax.bound is None:
        return finish("timeout", [], None)

    # Two ways to get an integer plan from the LP; the better one is returned.
    rounded, rounded_method = round_relaxation(instance, relax.deck_values)
    plans: list[tuple[str, list[str]]] = [(rounded_method, rounded)]
    deadline = None if time_limit is None else started + float(time_limit)
    dived, extra_solves = dive(instance, relax, deadline=deadline)
    extra["lp_solves"] = 1 + extra_solves
    plans.append(("lp_diving", dived))

    if model.mode == "conquest":
        plans = [(name, plan) for name, plan in plans if len(plan) == model.max_decks]
    if not plans:
        # The LP is feasible but no integer K-deck lineup was found from it;
        # like greedy, report "infeasible" without claiming a proof.
        extra["proven_infeasible"] = False
        extra["reason"] = "LP rounding found no lineup of exactly K decks within the budget"
        return finish("infeasible", [], None)

    method, selected = max(plans, key=lambda item: objective_value(instance, item[1]))
    extra["rounding"] = method
    objective = objective_value(instance, selected)
    bound = max(relax.bound, objective)
    extra["objective"] = objective
    extra["gap_to_bound"] = bound - objective
    if model.mode == "conquest":
        extra["worst_matchup"] = worst_matchup(instance, selected)
    tol = OPTIMALITY_TOL * max(1.0, abs(relax.bound))
    status = "optimal" if objective >= relax.bound - tol else "feasible"
    return finish(status, selected, bound)


if __name__ == "__main__":
    import copy
    from pathlib import Path

    from src.core.schema import load_instance
    from src.core.validator import assert_valid_solution
    from src.solvers.milp import solve as milp_solve

    project_root = Path(__file__).resolve().parents[2]
    meta = load_instance(project_root / "data" / "processed" / "meta_snapshot.json")
    print("LP-релаксация на реальном снимке меты (K = 3):")
    for budget in (3200, 5000, 10000, 15000, 20000, 40000):
        inst = copy.deepcopy(meta)
        inst["player"]["budget"] = budget
        lp_sol = solve(inst)
        exact = milp_solve(inst)
        assert_valid_solution(inst, lp_sol)
        price = lp_sol["extra"]["shadow_price_dust"]
        print(
            f"  бюджет {budget:>5}: LP-граница {lp_sol['upper_bound']:.3f}, "
            f"MILP {exact['total_winrate']:.3f}, план из LP {lp_sol['total_winrate']:.3f} "
            f"({lp_sol['status']}, {lp_sol['extra']['rounding']}), "
            f"теневая цена пыли {price:.3e} (+1000 пыли ~ +{1000 * price:.3f} к границе)"
        )

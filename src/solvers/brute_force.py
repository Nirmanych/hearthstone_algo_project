"""Brute-force solver for the Hearthstone SUKP problem."""

from __future__ import annotations

import math
import time
from itertools import combinations
from typing import Any

from src.core.validator import assert_valid_solution, minimal_crafted_cards
from src.solvers.milp import (
    assemble_solution,
    conquest_settings,
    objective_value,
    unique_classes_enabled,
    worst_matchup,
)


def _set_cost(instance: dict[str, Any], deck_ids: list[str]) -> tuple[int, dict[str, int]]:
    crafted = minimal_crafted_cards(instance, deck_ids)
    cost = 0
    for card_id, qty in crafted.items():
        cost += instance["cards"][card_id]["dust_cost"] * qty
    return cost, crafted


def solve(
    instance: dict[str, Any],
    time_limit: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    del seed  # Exact enumeration is deterministic.
    t0 = time.perf_counter()
    player = instance["player"]
    budget = int(player["budget"])
    raw_max_k = player["max_decks"]
    is_conquest, lam = conquest_settings(player)
    enforce_unique = unique_classes_enabled(player)
    max_k = len(instance["decks"]) if raw_max_k is None else int(raw_max_k)

    class_by_id = {str(deck["id"]): str(deck["card_class"]) for deck in instance["decks"]}
    candidates: list[str] = []
    for deck in instance["decks"]:
        cost, _ = _set_cost(instance, [deck["id"]])
        if cost <= budget:
            candidates.append(str(deck["id"]))

    def _finish(
        status: str,
        selected: list[str],
        upper_bound: float | None,
        subsets_checked: int,
    ) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "subsets_checked": subsets_checked,
            "candidates": len(candidates),
            "objective": None if status == "infeasible" else objective_value(instance, selected),
        }
        if is_conquest:
            extra["conquest_lambda"] = lam
            extra["worst_matchup"] = worst_matchup(instance, selected) if selected else None
        return assemble_solution(
            instance,
            solver="brute_force",
            status=status,
            selected=selected,
            started=t0,
            upper_bound=upper_bound,
            extra=extra,
        )

    if is_conquest:
        distinct_classes = len({class_by_id[did] for did in candidates})
        if len(candidates) < max_k or (enforce_unique and distinct_classes < max_k):
            return _finish("infeasible", [], None, 0)
        k_range = (max_k,)
    else:
        k_range = tuple(range(1, min(max_k, len(candidates)) + 1))

    found_feasible = not is_conquest
    best_ids: list[str] = []
    best_obj = -math.inf if is_conquest else 0.0
    best_dust = 0
    checked = 0
    timed_out = False

    for k in k_range:
        for combo in combinations(candidates, k):
            checked += 1

            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                timed_out = True
                break

            if enforce_unique and len({class_by_id[d] for d in combo}) != k:
                continue

            cost, _crafted = _set_cost(instance, list(combo))
            if cost > budget:
                continue

            obj = objective_value(instance, combo)
            if (
                not found_feasible
                or obj > best_obj + 1e-12
                or (abs(obj - best_obj) <= 1e-12 and cost < best_dust)
            ):
                found_feasible = True
                best_ids = list(combo)
                best_obj = obj
                best_dust = cost

        if timed_out:
            break

    if timed_out:
        return _finish("timeout", best_ids if found_feasible else [], None, checked)
    if is_conquest and not found_feasible:
        return _finish("infeasible", [], None, checked)
    return _finish("optimal", best_ids, best_obj, checked)


if __name__ == "__main__":
    import copy
    from pathlib import Path

    from src.core.schema import load_instance
    from src.solvers.greedy import solve as greedy_solve
    from tests.test_greedy import _make_pdf_sharing_instance

    instance = _make_pdf_sharing_instance()
    result = solve(instance)
    assert_valid_solution(instance, result)
    print("Пример:", result["selected_decks"], result["total_dust"])

    project_root = Path(__file__).resolve().parents[2]
    meta = load_instance(project_root / "data" / "processed" / "meta_snapshot.json")
    for budget in (3200, 5000, 10000, 20000):
        inst = copy.deepcopy(meta)
        inst["player"]["budget"] = budget

        bf = solve(inst)
        gr = greedy_solve(inst)
        assert_valid_solution(inst, bf)

        print(
            f"Бюджет {budget}: "
            f"перебор {bf['total_winrate']:.3f} ({bf['total_dust']} пыли), "
            f"жадный {gr['total_winrate']:.3f}, "
            f"наборов {bf['extra']['subsets_checked']}, "
            f"время {bf['runtime_sec']:.3f} с"
        )

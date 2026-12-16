"""Brute-force solver for the Hearthstone SUKP problem."""

from __future__ import annotations

import time
from itertools import combinations
from typing import Any

from src.core.validator import minimal_crafted_cards, assert_valid_solution


def _set_cost(instance: dict[str, Any], deck_ids: list[str]) -> tuple[int, dict[str, int]]:
    crafted = minimal_crafted_cards(instance, deck_ids)
    cost = 0
    for card_id, qty in crafted.items():
        cost += instance["cards"][card_id]["dust_cost"] * qty
    return cost, crafted


def solve(instance: dict[str, Any], time_limit: float | None = None, seed: int | None = None, ) -> dict[str, Any]:
    t0 = time.perf_counter()
    budget = instance["player"]["budget"]
    raw_max_k = instance["player"]["max_decks"]
    max_k = len(instance["decks"]) if raw_max_k is None else raw_max_k
    winrate_by_id = {deck["id"]: deck["winrate"] for deck in instance["decks"]}

    candidates = []
    for deck in instance["decks"]:
        cost, _ = _set_cost(instance, [deck["id"]])
        if cost <= budget:
            candidates.append(deck["id"])

    best_ids = []
    best_wr = 0.0
    best_dust = 0
    best_crafted = {}
    checked = 0
    timed_out = False

    for k in range(1, max_k + 1):
        for combo in combinations(candidates, k):
            checked += 1

            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                timed_out = True
                break

            cost, crafted = _set_cost(instance, list(combo))
            if cost > budget:
                continue

            wr = sum(winrate_by_id[d] for d in combo)
            if wr > best_wr + 1e-12 or (abs(wr - best_wr) <= 1e-12 and cost < best_dust):
                best_ids = list(combo)
                best_wr = wr
                best_dust = cost
                best_crafted = crafted

        if timed_out:
            break

    status = "timeout" if timed_out else "optimal"
    return {
        "solver": "brute_force",
        "status": status,
        "selected_decks": best_ids,
        "crafted_cards": best_crafted,
        "total_winrate": best_wr,
        "total_dust": best_dust,
        "runtime_sec": time.perf_counter() - t0,
        "upper_bound": best_wr if status == "optimal" else None,
        "extra": {"subsets_checked": checked, "candidates": len(candidates)},
    }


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

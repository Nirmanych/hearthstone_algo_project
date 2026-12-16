"""Branch and Bound solver for the Hearthstone SUKP problem."""

from __future__ import annotations

import time
from typing import Any

from src.solvers.brute_force import _set_cost


def solve(instance: dict[str, Any], time_limit: float | None = None, seed: int | None = None) -> dict[str, Any]:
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

    candidates.sort(key=lambda d: winrate_by_id[d], reverse=True)

    best_ids = []
    best_wr = 0.0
    best_dust = 0
    best_crafted = {}
    timed_out = False
    nodes = 0
    pruned = 0

    def dfs(i, chosen, chosen_wr):
        nonlocal best_ids, best_wr, best_dust, best_crafted, nodes, timed_out, pruned

        if timed_out:
            return

        nodes += 1

        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            timed_out = True
            return

        cost, crafted = _set_cost(instance, chosen)
        if chosen_wr > best_wr + 1e-12 or (abs(chosen_wr - best_wr) <= 1e-12 and cost < best_dust):
            best_ids = list(chosen)
            best_wr = chosen_wr
            best_dust = cost
            best_crafted = crafted

        if i == len(candidates) or len(chosen) == max_k:
            return

        r = max_k - len(chosen)
        bound = chosen_wr + sum(winrate_by_id[d] for d in candidates[i:i + r])
        if bound < best_wr - 1e-12:
            pruned += 1
            return

        new_chosen = chosen + [candidates[i]]
        new_cost, _ = _set_cost(instance, new_chosen)
        if new_cost <= budget:
            dfs(i + 1, new_chosen, chosen_wr + winrate_by_id[candidates[i]])

        dfs(i + 1, chosen, chosen_wr)

    dfs(0, [], 0.0)

    status = "timeout" if timed_out else "optimal"
    return {
        "solver": "bnb",
        "status": status,
        "selected_decks": best_ids,
        "crafted_cards": best_crafted,
        "total_winrate": best_wr,
        "total_dust": best_dust,
        "runtime_sec": time.perf_counter() - t0,
        "upper_bound": best_wr if status == "optimal" else None,
        "extra": {"nodes_visited": nodes, "candidates": len(candidates), "nodes_pruned": pruned},
    }


if __name__ == "__main__":
    import copy
    from pathlib import Path

    from src.core.schema import load_instance
    from src.core.validator import assert_valid_solution
    from src.solvers.brute_force import solve as bf_solve
    from tests.test_greedy import _make_pdf_sharing_instance

    instance = _make_pdf_sharing_instance()
    result = solve(instance)
    assert_valid_solution(instance, result)
    print("Пример:", result["selected_decks"], result["total_dust"], result["extra"])

    project_root = Path(__file__).resolve().parents[2]
    meta = load_instance(project_root / "data" / "processed" / "meta_snapshot.json")
    for budget in (3200, 5000, 10000, 20000):
        inst = copy.deepcopy(meta)
        inst["player"]["budget"] = budget

        bb = solve(inst)
        bf = bf_solve(inst)
        assert_valid_solution(inst, bb)

        same = abs(bb["total_winrate"] - bf["total_winrate"]) < 1e-9
        print(
            f"Бюджет {budget}: "
            f"B&B {bb['total_winrate']:.3f}, перебор {bf['total_winrate']:.3f}, "
            f"совпадает: {same}, "
            f"узлов B&B {bb['extra']['nodes_visited']}, "
            f"отсечено {bb['extra']['nodes_pruned']}, "
            f"наборов перебора {bf['extra']['subsets_checked']}, "
            f"время B&B {bb['runtime_sec']:.3f} с"
        )

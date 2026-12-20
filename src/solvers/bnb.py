"""Branch and Bound solver for the Hearthstone SUKP problem."""

from __future__ import annotations

import math
import time
from typing import Any

from src.solvers.brute_force import _set_cost
from src.solvers.milp import (
    archetypes_of,
    assemble_solution,
    conquest_settings,
    matchup_value,
    objective_value,
    unique_classes_enabled,
    worst_matchup,
)


def solve(
    instance: dict[str, Any],
    time_limit: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    del seed  # DFS Branch & Bound is deterministic.
    t0 = time.perf_counter()
    player = instance["player"]
    budget = int(player["budget"])
    raw_max_k = player["max_decks"]
    is_conquest, lam = conquest_settings(player)
    enforce_unique = unique_classes_enabled(player)
    max_k = len(instance["decks"]) if raw_max_k is None else int(raw_max_k)

    decks_by_id = {str(deck["id"]): deck for deck in instance["decks"]}
    winrate_by_id = {did: float(deck["winrate"]) for did, deck in decks_by_id.items()}
    class_by_id = {did: str(deck["card_class"]) for did, deck in decks_by_id.items()}

    candidates: list[str] = []
    for deck in instance["decks"]:
        cost, _ = _set_cost(instance, [deck["id"]])
        if cost <= budget:
            candidates.append(str(deck["id"]))

    candidates.sort(key=lambda d: winrate_by_id[d], reverse=True)
    n_cand = len(candidates)

    archetypes = archetypes_of(instance.get("matchups")) if (is_conquest and lam > 0.0) else ()
    n_arch = len(archetypes)
    m_vecs: list[tuple[float, ...]] = []
    suffix_max_m: list[tuple[float, ...]] = []
    if n_arch > 0:
        for did in candidates:
            deck = decks_by_id[did]
            m_vecs.append(tuple(matchup_value(instance, deck, arch) for arch in archetypes))
        suffix_max_m = [tuple(0.0 for _ in range(n_arch)) for _ in range(n_cand + 1)]
        for i in range(n_cand - 1, -1, -1):
            suffix_max_m[i] = tuple(
                max(m_vecs[i][a], suffix_max_m[i + 1][a]) for a in range(n_arch)
            )

    def _finish(
        status: str,
        selected: list[str],
        upper_bound: float | None,
        nodes_visited: int,
        nodes_pruned: int,
    ) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "nodes_visited": nodes_visited,
            "candidates": n_cand,
            "nodes_pruned": nodes_pruned,
            "objective": None if status == "infeasible" else objective_value(instance, selected),
        }
        if is_conquest:
            extra["conquest_lambda"] = lam
            extra["worst_matchup"] = worst_matchup(instance, selected) if selected else None
        return assemble_solution(
            instance,
            solver="bnb",
            status=status,
            selected=selected,
            started=t0,
            upper_bound=upper_bound,
            extra=extra,
        )

    if is_conquest:
        distinct_classes = len({class_by_id[did] for did in candidates})
        if n_cand < max_k or (enforce_unique and distinct_classes < max_k):
            return _finish("infeasible", [], None, 0, 0)

    found_feasible = not is_conquest
    best_ids: list[str] = []
    best_obj = -math.inf if is_conquest else 0.0
    best_dust = 0
    timed_out = False
    nodes = 0
    pruned = 0

    def _winrate_upper_bound(i: int, r: int, used_classes: frozenset[str]) -> tuple[float, int]:
        if not enforce_unique:
            picked = candidates[i : i + r]
            return sum(winrate_by_id[d] for d in picked), len(picked)
        total = 0.0
        taken = 0
        seen: set[str] = set()
        for j in range(i, n_cand):
            did = candidates[j]
            cls = class_by_id[did]
            if cls in used_classes or cls in seen:
                continue
            seen.add(cls)
            total += winrate_by_id[did]
            taken += 1
            if taken == r:
                break
        return total, taken

    def dfs(
        i: int,
        chosen: list[str],
        chosen_wr: float,
        used_classes: frozenset[str],
        chosen_m_sums: tuple[float, ...],
    ) -> None:
        nonlocal found_feasible, best_ids, best_obj, best_dust, nodes, timed_out, pruned

        if timed_out:
            return

        nodes += 1

        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            timed_out = True
            return

        if not is_conquest:
            cost, _ = _set_cost(instance, chosen)
            if chosen_wr > best_obj + 1e-12 or (
                abs(chosen_wr - best_obj) <= 1e-12 and cost < best_dust
            ):
                best_ids = list(chosen)
                best_obj = chosen_wr
                best_dust = cost
        elif len(chosen) == max_k:
            cost, _ = _set_cost(instance, chosen)
            obj = chosen_wr
            if n_arch > 0:
                obj += lam * min(s / max_k for s in chosen_m_sums)
            if (
                not found_feasible
                or obj > best_obj + 1e-12
                or (abs(obj - best_obj) <= 1e-12 and cost < best_dust)
            ):
                found_feasible = True
                best_ids = list(chosen)
                best_obj = obj
                best_dust = cost
            return

        r = max_k - len(chosen)
        if r == 0 or i == n_cand:
            return

        if is_conquest and (n_cand - i) < r:
            pruned += 1
            return

        wr_add, wr_count = _winrate_upper_bound(i, r, used_classes)
        if is_conquest and wr_count < r:
            pruned += 1
            return

        bound = chosen_wr + wr_add
        if n_arch > 0:
            z_upper = min(
                (chosen_m_sums[a] + r * suffix_max_m[i][a]) / max_k for a in range(n_arch)
            )
            bound += lam * z_upper

        if found_feasible and bound < best_obj - 1e-12:
            pruned += 1
            return

        did = candidates[i]
        cls = class_by_id[did]
        if not enforce_unique or cls not in used_classes:
            new_chosen = chosen + [did]
            new_cost, _ = _set_cost(instance, new_chosen)
            if new_cost <= budget:
                new_classes = used_classes | {cls} if enforce_unique else used_classes
                new_m_sums = (
                    tuple(chosen_m_sums[a] + m_vecs[i][a] for a in range(n_arch))
                    if n_arch > 0
                    else ()
                )
                dfs(i + 1, new_chosen, chosen_wr + winrate_by_id[did], new_classes, new_m_sums)

        dfs(i + 1, chosen, chosen_wr, used_classes, chosen_m_sums)

    init_m_sums = tuple(0.0 for _ in range(n_arch)) if n_arch > 0 else ()
    dfs(0, [], 0.0, frozenset(), init_m_sums)

    if timed_out:
        return _finish("timeout", best_ids if found_feasible else [], None, nodes, pruned)
    if is_conquest and not found_feasible:
        return _finish("infeasible", [], None, nodes, pruned)
    return _finish("optimal", best_ids, best_obj, nodes, pruned)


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

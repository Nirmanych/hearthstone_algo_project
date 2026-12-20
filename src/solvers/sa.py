"""Simulated Annealing (SA) metaheuristic solver for the Hearthstone SUKP problem."""

from __future__ import annotations

import math
import random
import time
from typing import Any

from src.solvers.greedy import solve as greedy_solve
from src.solvers.milp import (
    archetypes_of,
    assemble_solution,
    conquest_settings,
    matchup_value,
    objective_value,
    paid_needs,
    unique_classes_enabled,
    worst_matchup,
)

SOLVER_NAME = "sa"


def solve(
    instance: dict[str, Any],
    time_limit: float | None = None,
    seed: int | None = None,
    *,
    max_iterations: int = 5000,
    t_start: float = 0.25,
    t_end: float = 1e-4,
    stagnation_limit: int = 800,
) -> dict[str, Any]:
    """Solve SUKP (standard or Conquest, with optional unique_classes) using Simulated Annealing."""
    t0 = time.perf_counter()
    rng = random.Random(seed)

    player = instance["player"]
    cards = instance["cards"]
    owned = player["owned_cards"]
    budget = int(player["budget"])
    raw_max_k = player["max_decks"]
    is_conquest, lam = conquest_settings(player)
    enforce_unique = unique_classes_enabled(player)
    max_k = len(instance["decks"]) if raw_max_k is None else int(raw_max_k)
    archetypes = archetypes_of(instance.get("matchups")) if (is_conquest and lam > 0.0) else ()
    n_arch = len(archetypes)

    def _finish(
        status: str,
        selected_ids: list[str],
        *,
        iterations: int = 0,
        accepted_moves: int = 0,
        improvements: int = 0,
        initial_objective: float = 0.0,
    ) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "iterations": iterations,
            "accepted_moves": accepted_moves,
            "improvements": improvements,
            "initial_objective": initial_objective,
            "objective": None if status == "infeasible" else objective_value(instance, selected_ids),
            "seed": seed,
        }
        if is_conquest:
            extra["conquest_lambda"] = lam
            extra["worst_matchup"] = worst_matchup(instance, selected_ids) if selected_ids else None
        return assemble_solution(
            instance,
            solver=SOLVER_NAME,
            status=status,
            selected=selected_ids,
            started=t0,
            upper_bound=None,
            extra=extra,
        )

    if time_limit is not None and time_limit <= 0.0:
        return _finish("timeout", [])

    # Precompute compact structures for individually affordable decks.
    cand_ids: list[str] = []
    cand_winrates: list[float] = []
    cand_classes: list[str] = []
    cand_paid: list[list[tuple[str, int, int]]] = []
    cand_m_vecs: list[tuple[float, ...]] = []
    id_to_idx: dict[str, int] = {}

    for deck in instance["decks"]:
        needs = paid_needs(deck, cards, owned)
        cost = sum(int(cards[cid]["dust_cost"]) * n for cid, n in needs.items())
        if cost > budget:
            continue
        idx = len(cand_ids)
        did = str(deck["id"])
        id_to_idx[did] = idx
        cand_ids.append(did)
        cand_winrates.append(float(deck["winrate"]))
        cand_classes.append(str(deck["card_class"]))
        cand_paid.append([(cid, n, int(cards[cid]["dust_cost"])) for cid, n in needs.items()])
        if n_arch > 0:
            cand_m_vecs.append(tuple(matchup_value(instance, deck, arch) for arch in archetypes))

    n_cand = len(cand_ids)
    all_indices = list(range(n_cand))

    def eval_subset(indices: set[int]) -> tuple[int, float]:
        """Compute exact union dust cost and objective for a candidate index set."""
        if not indices:
            return 0, 0.0
        max_need: dict[str, int] = {}
        unit_cost: dict[str, int] = {}
        total_wr = 0.0
        for idx in indices:
            total_wr += cand_winrates[idx]
            for cid, missing, dust in cand_paid[idx]:
                if missing > max_need.get(cid, 0):
                    max_need[cid] = missing
                    unit_cost[cid] = dust
        total_dust = sum(unit_cost[cid] * qty for cid, qty in max_need.items())
        if n_arch > 0:
            k_len = len(indices)
            worst = min(
                sum(cand_m_vecs[idx][a] for idx in indices) / k_len for a in range(n_arch)
            )
            return total_dust, total_wr + lam * worst
        return total_dust, total_wr

    def _classes_of(indices: set[int]) -> set[str]:
        return {cand_classes[idx] for idx in indices}

    def _random_feasible_conquest() -> set[int] | None:
        """Randomized cheapest-first construction for Conquest feasibility fallback."""
        for _ in range(20):
            chosen: set[int] = set()
            used_cls: set[str] = set()
            order = list(all_indices)
            rng.shuffle(order)
            while len(chosen) < max_k:
                affordable_next: list[tuple[int, int]] = []
                for idx in order:
                    if idx in chosen:
                        continue
                    if enforce_unique and cand_classes[idx] in used_cls:
                        continue
                    cost, _ = eval_subset(chosen | {idx})
                    if cost <= budget:
                        affordable_next.append((cost, idx))
                if not affordable_next:
                    break
                affordable_next.sort(key=lambda pair: pair[0])
                top_n = min(3, len(affordable_next))
                _c, pick = affordable_next[rng.randrange(top_n)]
                chosen.add(pick)
                if enforce_unique:
                    used_cls.add(cand_classes[pick])
            if len(chosen) == max_k:
                return chosen
        return None

    # Early exit when no decks are affordable.
    if n_cand == 0 or (is_conquest and n_cand < max_k):
        if is_conquest:
            return _finish("infeasible", [])
        return _finish("feasible", [])
    if is_conquest and enforce_unique and len(set(cand_classes)) < max_k:
        return _finish("infeasible", [])

    # Build initial feasible solution from greedy.
    rem_time = None if time_limit is None else max(0.0, time_limit - (time.perf_counter() - t0))
    init_sol = greedy_solve(instance, time_limit=rem_time)
    cur_set: set[int] = {
        id_to_idx[did] for did in init_sol["selected_decks"] if did in id_to_idx
    }

    if is_conquest and len(cur_set) != max_k:
        fallback_set = _random_feasible_conquest()
        if fallback_set is None:
            return _finish("infeasible", [])
        cur_set = fallback_set

    cur_cost, cur_obj = eval_subset(cur_set)
    best_set = set(cur_set)
    best_cost = cur_cost
    best_obj = cur_obj
    initial_obj = cur_obj

    def _pick_valid_add(base: set[int], base_classes: set[str]) -> int | None:
        pool = [
            idx
            for idx in all_indices
            if idx not in base and (not enforce_unique or cand_classes[idx] not in base_classes)
        ]
        return rng.choice(pool) if pool else None

    def _propose_neighbor() -> set[int] | None:
        cand = set(cur_set)
        used_cls = _classes_of(cand) if enforce_unique else set()
        added: set[int] = set()

        if is_conquest:
            if max_k >= 2 and n_cand >= max_k + 2 and rng.random() < 0.25:
                removed = rng.sample(sorted(cand), 2)
                for u in removed:
                    cand.remove(u)
                    if enforce_unique:
                        used_cls.discard(cand_classes[u])
                for _ in range(2):
                    v = _pick_valid_add(cand, used_cls)
                    if v is None:
                        return None
                    cand.add(v)
                    if enforce_unique:
                        used_cls.add(cand_classes[v])
            else:
                u = rng.choice(sorted(cand))
                cand.remove(u)
                if enforce_unique:
                    used_cls.discard(cand_classes[u])
                v = _pick_valid_add(cand, used_cls)
                if v is None or v == u:
                    return None
                cand.add(v)
            return cand

        # Standard mode: add / remove / 1-for-1 / 1-for-2 / 2-for-1 moves.
        r = rng.random()
        if r < 0.25 and len(cand) < max_k:
            v = _pick_valid_add(cand, used_cls)
            if v is not None:
                cand.add(v)
                added.add(v)
        elif r < 0.45 and len(cand) > 0:
            u = rng.choice(sorted(cand))
            cand.remove(u)
        elif r < 0.80 and len(cand) > 0:
            u = rng.choice(sorted(cand))
            cand.remove(u)
            if enforce_unique:
                used_cls.discard(cand_classes[u])
            v = _pick_valid_add(cand, used_cls)
            if v is not None:
                cand.add(v)
                added.add(v)
        elif len(cand) >= 1:
            if len(cand) >= 2 and rng.random() < 0.5:
                # 2-for-1 swap
                for u in rng.sample(sorted(cand), 2):
                    cand.remove(u)
                    if enforce_unique:
                        used_cls.discard(cand_classes[u])
                v = _pick_valid_add(cand, used_cls)
                if v is not None:
                    cand.add(v)
                    added.add(v)
            else:
                # 1-for-2 swap (respecting max_k)
                u = rng.choice(sorted(cand))
                cand.remove(u)
                if enforce_unique:
                    used_cls.discard(cand_classes[u])
                for _ in range(2):
                    if len(cand) >= max_k:
                        break
                    v = _pick_valid_add(cand, used_cls)
                    if v is None:
                        break
                    cand.add(v)
                    added.add(v)
                    if enforce_unique:
                        used_cls.add(cand_classes[v])

        # Repair budget in Standard mode by dropping random non-newly-added decks.
        cost, _ = eval_subset(cand)
        while cost > budget and cand:
            removable = [idx for idx in cand if idx not in added]
            if not removable:
                removable = list(cand)
            drop = rng.choice(removable)
            cand.remove(drop)
            cost, _ = eval_subset(cand)
        return cand

    # Main SA loop.
    iterations = 0
    accepted_moves = 0
    improvements = 0
    since_improvement = 0
    timed_out = False
    cool_ratio = t_end / t_start if t_start > 0.0 and t_end > 0.0 else 0.0
    denom = max(1, max_iterations - 1)

    for step in range(max_iterations):
        if time_limit is not None and (step & 31) == 0:
            if (time.perf_counter() - t0) >= time_limit:
                timed_out = True
                break

        iterations += 1
        temp = t_start * (cool_ratio ** (step / denom)) if cool_ratio > 0.0 else 0.0

        cand = _propose_neighbor()
        if cand is None or cand == cur_set:
            since_improvement += 1
            continue

        cand_cost, cand_obj = eval_subset(cand)
        if cand_cost > budget:
            since_improvement += 1
            continue

        delta = cand_obj - cur_obj
        accept = (
            delta > 1e-12
            or (abs(delta) <= 1e-12 and cand_cost <= cur_cost)
            or (temp > 0.0 and rng.random() < math.exp(delta / max(temp, 1e-12)))
        )
        if accept:
            cur_set = cand
            cur_cost = cand_cost
            cur_obj = cand_obj
            accepted_moves += 1

        if (
            cand_obj > best_obj + 1e-12
            or (abs(cand_obj - best_obj) <= 1e-12 and cand_cost < best_cost)
        ):
            best_set = set(cand)
            best_cost = cand_cost
            best_obj = cand_obj
            improvements += 1
            since_improvement = 0
        else:
            since_improvement += 1

        if since_improvement >= stagnation_limit:
            cur_set = set(best_set)
            cur_cost = best_cost
            cur_obj = best_obj
            since_improvement = 0

    best_ids = [cand_ids[idx] for idx in sorted(best_set)]
    return _finish(
        "timeout" if timed_out else "feasible",
        best_ids,
        iterations=iterations,
        accepted_moves=accepted_moves,
        improvements=improvements,
        initial_objective=initial_obj,
    )

"""Greedy priority-queue solver for the Hearthstone SUKP problem."""

from __future__ import annotations

import heapq
import math
import time
from typing import Any

from src.solvers.milp import (
    archetypes_of,
    assemble_solution,
    conquest_settings,
    objective_value,
    unique_classes_enabled,
    worst_matchup,
)


def _marginal_dust(
    deck_cards: dict[str, int],
    available: dict[str, int],
    cards_meta: dict[str, dict[str, Any]],
) -> int:
    """Compute remaining dust needed to complete deck_cards given available copies."""
    cost = 0
    for cid, req in deck_cards.items():
        need = int(req) - int(available.get(cid, 0))
        if need > 0:
            cost += int(cards_meta[cid]["dust_cost"]) * need
    return cost


def _priority_key(
    winrate: float,
    marginal_dust: int,
    deck_id: str,
    version: int,
) -> tuple[float, float, int, str, int]:
    """Return min-heap tuple prioritizing max winrate per marginal dust."""
    score = math.inf if marginal_dust == 0 else winrate / marginal_dust
    return (-score, -winrate, marginal_dust, deck_id, version)


def _cheapest_first_conquest(
    decks_by_id: dict[str, dict[str, Any]],
    cards_meta: dict[str, dict[str, Any]],
    owned_initial: dict[str, int],
    budget: int,
    max_decks: int,
    enforce_unique: bool,
) -> list[str]:
    """Feasibility fallback for Conquest: pick cheapest marginal deck at each step."""
    available = dict(owned_initial)
    remaining = budget
    used_classes: set[str] = set()
    chosen: list[str] = []
    chosen_set: set[str] = set()

    while len(chosen) < max_decks:
        best_key: tuple[int, float, str] | None = None
        best_id: str | None = None
        best_cost = 0
        for did, deck in decks_by_id.items():
            if did in chosen_set:
                continue
            cls = str(deck["card_class"])
            if enforce_unique and cls in used_classes:
                continue
            cost = _marginal_dust(deck["cards"], available, cards_meta)
            if cost > remaining:
                continue
            key = (cost, -float(deck["winrate"]), did)
            if best_key is None or key < best_key:
                best_key = key
                best_id = did
                best_cost = cost
        if best_id is None:
            break
        chosen.append(best_id)
        chosen_set.add(best_id)
        if enforce_unique:
            used_classes.add(str(decks_by_id[best_id]["card_class"]))
        remaining -= best_cost
        for cid, req in decks_by_id[best_id]["cards"].items():
            req_int = int(req)
            if req_int > int(available.get(cid, 0)):
                available[cid] = req_int
    return chosen


def solve(
    instance: dict[str, Any],
    time_limit: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Select decks greedily, supporting unique_classes and Conquest matchups."""
    del seed  # Greedy selection is deterministic.
    t0 = time.perf_counter()

    cards_meta: dict[str, dict[str, Any]] = instance["cards"]
    decks: list[dict[str, Any]] = instance["decks"]
    player: dict[str, Any] = instance["player"]

    owned_initial: dict[str, int] = {
        str(cid): int(cnt) for cid, cnt in player["owned_cards"].items()
    }
    available: dict[str, int] = dict(owned_initial)

    remaining_budget = int(player["budget"])
    max_decks: int | None = player["max_decks"]
    is_conquest, lam = conquest_settings(player)
    enforce_unique = unique_classes_enabled(player)
    archetypes = archetypes_of(instance.get("matchups")) if (is_conquest and lam > 0.0) else ()
    use_conquest_obj = bool(is_conquest and lam > 0.0 and archetypes)

    decks_by_id: dict[str, dict[str, Any]] = {}
    card_to_decks: dict[str, list[str]] = {}
    for deck in decks:
        did = str(deck["id"])
        decks_by_id[did] = deck
        for cid in deck["cards"]:
            card_to_decks.setdefault(str(cid), []).append(did)

    selected_decks: list[str] = []
    selected_set: set[str] = set()
    used_classes: set[str] = set()
    heap_pops = 0
    recomputations = 0
    timed_out = False

    if not use_conquest_obj:
        # Path A: fast incremental lazy min-heap by winrate / marginal_dust.
        version: dict[str, int] = {did: 0 for did in decks_by_id}
        heap: list[tuple[float, float, int, str, int]] = []

        for deck in decks:
            did = str(deck["id"])
            wr = float(deck["winrate"])
            m_dust = _marginal_dust(deck["cards"], available, cards_meta)
            if m_dust <= remaining_budget:
                heapq.heappush(heap, _priority_key(wr, m_dust, did, 0))

        while heap and (max_decks is None or len(selected_decks) < max_decks):
            if time_limit is not None and (time.perf_counter() - t0) >= time_limit:
                timed_out = True
                break

            _neg_score, _neg_wr, _est_dust, did, ver = heapq.heappop(heap)
            heap_pops += 1

            if did in selected_set or ver != version[did]:
                continue

            deck = decks_by_id[did]
            cls = str(deck["card_class"])
            if enforce_unique and cls in used_classes:
                continue

            actual_dust = _marginal_dust(deck["cards"], available, cards_meta)
            if actual_dust > remaining_budget:
                continue

            selected_decks.append(did)
            selected_set.add(did)
            if enforce_unique:
                used_classes.add(cls)
            remaining_budget -= actual_dust

            changed_cards: list[str] = []
            for cid, req in deck["cards"].items():
                req_int = int(req)
                have = int(available.get(cid, 0))
                if req_int > have:
                    available[cid] = req_int
                    changed_cards.append(cid)

            affected_decks: set[str] = set()
            for cid in changed_cards:
                for other_id in card_to_decks.get(cid, ()):
                    if other_id not in selected_set:
                        if enforce_unique and str(decks_by_id[other_id]["card_class"]) in used_classes:
                            continue
                        affected_decks.add(other_id)

            for other_id in affected_decks:
                recomputations += 1
                other_deck = decks_by_id[other_id]
                new_dust = _marginal_dust(other_deck["cards"], available, cards_meta)
                version[other_id] += 1
                if new_dust <= remaining_budget:
                    heapq.heappush(
                        heap,
                        _priority_key(
                            float(other_deck["winrate"]),
                            new_dust,
                            other_id,
                            version[other_id],
                        ),
                    )
    else:
        # Path B: Conquest greedy selection by marginal Conquest objective gain per dust.
        current_obj = 0.0
        while max_decks is None or len(selected_decks) < max_decks:
            if time_limit is not None and (time.perf_counter() - t0) >= time_limit:
                timed_out = True
                break

            best_key: tuple[float, float, int, str] | None = None
            best_id: str | None = None
            best_cost = 0
            best_obj = current_obj

            for did, deck in decks_by_id.items():
                if did in selected_set:
                    continue
                cls = str(deck["card_class"])
                if enforce_unique and cls in used_classes:
                    continue
                cost = _marginal_dust(deck["cards"], available, cards_meta)
                if cost > remaining_budget:
                    continue
                cand_obj = objective_value(instance, selected_decks + [did])
                delta_obj = cand_obj - current_obj
                score = math.inf if cost == 0 else delta_obj / cost
                key = (-score, -delta_obj, cost, did)
                recomputations += 1
                if best_key is None or key < best_key:
                    best_key = key
                    best_id = did
                    best_cost = cost
                    best_obj = cand_obj

            if best_id is None:
                break

            selected_decks.append(best_id)
            selected_set.add(best_id)
            if enforce_unique:
                used_classes.add(str(decks_by_id[best_id]["card_class"]))
            remaining_budget -= best_cost
            current_obj = best_obj
            for cid, req in decks_by_id[best_id]["cards"].items():
                req_int = int(req)
                if req_int > int(available.get(cid, 0)):
                    available[cid] = req_int

    fallback_used = False
    if (
        not timed_out
        and is_conquest
        and max_decks is not None
        and len(selected_decks) != max_decks
    ):
        fallback = _cheapest_first_conquest(
            decks_by_id,
            cards_meta,
            owned_initial,
            int(player["budget"]),
            max_decks,
            enforce_unique,
        )
        if len(fallback) == max_decks:
            selected_decks = fallback
            fallback_used = True
        else:
            return assemble_solution(
                instance,
                solver="greedy",
                status="infeasible",
                selected=[],
                started=t0,
                upper_bound=None,
                extra={
                    "heap_pops": heap_pops,
                    "recomputations": recomputations,
                    "conquest_lambda": lam,
                    "worst_matchup": None,
                    "objective": None,
                    "reason": "Insufficient budget to select exact K decks in conquest mode",
                },
            )

    extra: dict[str, Any] = {
        "heap_pops": heap_pops,
        "recomputations": recomputations,
        "objective": objective_value(instance, selected_decks) if selected_decks else 0.0,
    }
    if fallback_used:
        extra["fallback"] = "cheapest_first"
    if is_conquest:
        extra["conquest_lambda"] = lam
        extra["worst_matchup"] = worst_matchup(instance, selected_decks) if selected_decks else None

    return assemble_solution(
        instance,
        solver="greedy",
        status="timeout" if timed_out else "feasible",
        selected=selected_decks,
        started=t0,
        upper_bound=None,
        extra=extra,
    )

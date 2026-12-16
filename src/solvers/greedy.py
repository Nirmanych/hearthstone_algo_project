"""Greedy priority-queue solver for the Hearthstone SUKP problem."""

from __future__ import annotations

import heapq
import math
import time
from typing import Any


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


def solve(
    instance: dict[str, Any],
    time_limit: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Select decks greedily using an incremental priority queue with lazy updates."""
    del seed  # Greedy selection is deterministic.
    t0 = time.perf_counter()

    cards_meta: dict[str, dict[str, Any]] = instance["cards"]
    decks: list[dict[str, Any]] = instance["decks"]
    player: dict[str, Any] = instance["player"]

    owned_initial: dict[str, int] = {
        str(cid): int(cnt) for cid, cnt in player["owned_cards"].items()
    }
    available: dict[str, int] = dict(owned_initial)
    crafted: dict[str, int] = {}

    remaining_budget = int(player["budget"])
    max_decks: int | None = player["max_decks"]
    mode = str(player["mode"])

    decks_by_id: dict[str, dict[str, Any]] = {}
    card_to_decks: dict[str, list[str]] = {}
    for deck in decks:
        did = str(deck["id"])
        decks_by_id[did] = deck
        for cid in deck["cards"]:
            card_to_decks.setdefault(str(cid), []).append(did)

    version: dict[str, int] = {did: 0 for did in decks_by_id}
    heap: list[tuple[float, float, int, str, int]] = []

    for deck in decks:
        did = str(deck["id"])
        wr = float(deck["winrate"])
        m_dust = _marginal_dust(deck["cards"], available, cards_meta)
        if m_dust <= remaining_budget:
            heapq.heappush(heap, _priority_key(wr, m_dust, did, 0))

    selected_decks: list[str] = []
    selected_set: set[str] = set()
    total_dust = 0
    total_winrate = 0.0
    heap_pops = 0
    recomputations = 0
    timed_out = False

    while heap and (max_decks is None or len(selected_decks) < max_decks):
        if time_limit is not None and (time.perf_counter() - t0) >= time_limit:
            timed_out = True
            break

        _neg_score, _neg_wr, _est_dust, did, ver = heapq.heappop(heap)
        heap_pops += 1

        if did in selected_set or ver != version[did]:
            continue

        deck = decks_by_id[did]
        actual_dust = _marginal_dust(deck["cards"], available, cards_meta)
        if actual_dust > remaining_budget:
            continue

        selected_decks.append(did)
        selected_set.add(did)
        total_dust += actual_dust
        remaining_budget -= actual_dust
        total_winrate += float(deck["winrate"])

        changed_cards: list[str] = []
        for cid, req in deck["cards"].items():
            req_int = int(req)
            have = int(available.get(cid, 0))
            if req_int > have:
                delta = req_int - have
                available[cid] = req_int
                crafted[cid] = crafted.get(cid, 0) + delta
                changed_cards.append(cid)

        affected_decks: set[str] = set()
        for cid in changed_cards:
            for other_id in card_to_decks.get(cid, ()):
                if other_id not in selected_set:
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

    if mode == "conquest" and max_decks is not None and len(selected_decks) != max_decks:
        return {
            "solver": "greedy",
            "status": "infeasible",
            "selected_decks": [],
            "crafted_cards": {},
            "total_winrate": 0.0,
            "total_dust": 0,
            "runtime_sec": time.perf_counter() - t0,
            "upper_bound": None,
            "extra": {
                "heap_pops": heap_pops,
                "recomputations": recomputations,
                "dust_saved_by_sharing": 0,
                "reason": "Insufficient budget to select exact K decks in conquest mode",
            },
        }

    standalone_dust = sum(
        _marginal_dust(decks_by_id[did]["cards"], owned_initial, cards_meta)
        for did in selected_decks
    )
    crafted_clean = {cid: cnt for cid, cnt in crafted.items() if cnt > 0}

    return {
        "solver": "greedy",
        "status": "timeout" if timed_out else "feasible",
        "selected_decks": selected_decks,
        "crafted_cards": crafted_clean,
        "total_winrate": total_winrate,
        "total_dust": total_dust,
        "runtime_sec": time.perf_counter() - t0,
        "upper_bound": None,
        "extra": {
            "heap_pops": heap_pops,
            "recomputations": recomputations,
            "standalone_dust": standalone_dust,
            "dust_saved_by_sharing": standalone_dust - total_dust,
        },
    }

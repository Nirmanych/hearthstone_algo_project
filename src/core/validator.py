"""Solution validator matching SPEC.md Sections 2 and 3.2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.core.schema import _is_int, _is_number

VALID_STATUSES = frozenset({"optimal", "feasible", "infeasible", "timeout"})
REQUIRED_SOLUTION_KEYS = (
    "solver",
    "status",
    "selected_decks",
    "crafted_cards",
    "total_winrate",
    "total_dust",
    "runtime_sec",
    "upper_bound",
    "extra",
)
WINRATE_TOL = 1e-9


def minimal_crafted_cards(
    instance: dict[str, Any],
    selected_decks: Sequence[str],
) -> dict[str, int]:
    """Compute minimal positive crafted_cards needed to cover selected_decks."""
    decks_by_id = {deck["id"]: deck for deck in instance["decks"]}
    owned = instance["player"]["owned_cards"]

    required: dict[str, int] = {}
    for deck_id in selected_decks:
        if deck_id not in decks_by_id:
            raise KeyError(f"Unknown deck id {deck_id!r}")
        for cid, count in decks_by_id[deck_id]["cards"].items():
            if count > required.get(cid, 0):
                required[cid] = count

    crafted: dict[str, int] = {}
    for cid, req in required.items():
        need = req - int(owned.get(cid, 0))
        if need > 0:
            crafted[cid] = need
    return crafted


def validate_solution(instance: dict[str, Any], solution: dict[str, Any]) -> list[str]:
    """Validate a solver Solution dict against an Instance dict without mutating inputs."""
    errors: list[str] = []
    if not isinstance(solution, dict):
        return ["Solution root must be a dict"]

    for key in REQUIRED_SOLUTION_KEYS:
        if key not in solution:
            errors.append(f"Solution is missing required key {key!r}")

    solver = solution.get("solver")
    if not isinstance(solver, str) or not solver.strip():
        errors.append(f"solution['solver'] must be a non-empty str, got {solver!r}")

    status = solution.get("status")
    if not isinstance(status, str) or status not in VALID_STATUSES:
        errors.append(
            f"solution['status'] must be one of {sorted(VALID_STATUSES)}, got {status!r}"
        )

    runtime_sec = solution.get("runtime_sec")
    if not _is_number(runtime_sec) or float(runtime_sec) < 0.0:
        errors.append(
            f"solution['runtime_sec'] must be a finite number >= 0, got {runtime_sec!r}"
        )

    upper_bound = solution.get("upper_bound")
    if upper_bound is not None and not _is_number(upper_bound):
        errors.append(
            f"solution['upper_bound'] must be None or a finite number, got {upper_bound!r}"
        )

    extra = solution.get("extra")
    if not isinstance(extra, dict):
        errors.append(f"solution['extra'] must be a dict, got {type(extra).__name__}")

    selected_decks = solution.get("selected_decks")
    if not isinstance(selected_decks, list):
        errors.append("solution['selected_decks'] must be a list")

    crafted_cards = solution.get("crafted_cards")
    if not isinstance(crafted_cards, dict):
        errors.append("solution['crafted_cards'] must be a dict")

    total_dust = solution.get("total_dust")
    if not _is_int(total_dust) or total_dust < 0:
        errors.append(f"solution['total_dust'] must be an int >= 0, got {total_dust!r}")

    total_winrate = solution.get("total_winrate")
    if not _is_number(total_winrate):
        errors.append(
            f"solution['total_winrate'] must be a finite number, got {total_winrate!r}"
        )

    if not isinstance(selected_decks, list) or not isinstance(crafted_cards, dict):
        return errors

    if status == "infeasible" or (
        status == "timeout" and len(selected_decks) == 0 and len(crafted_cards) == 0
    ):
        if selected_decks:
            errors.append(f"solution['selected_decks'] must be empty when status={status!r}")
        if crafted_cards:
            errors.append(f"solution['crafted_cards'] must be empty when status={status!r}")
        if _is_int(total_dust) and total_dust != 0:
            errors.append(f"solution['total_dust'] must be 0 when status={status!r}, got {total_dust}")
        if _is_number(total_winrate) and abs(float(total_winrate)) > WINRATE_TOL:
            errors.append(
                f"solution['total_winrate'] must be 0.0 when status={status!r}, got {total_winrate}"
            )
        return errors

    cards = instance["cards"]
    decks_by_id = {deck["id"]: deck for deck in instance["decks"]}
    player = instance["player"]
    owned = player["owned_cards"]
    budget = player["budget"]
    max_decks = player["max_decks"]
    mode = player["mode"]

    seen_decks: set[str] = set()
    valid_selected: list[str] = []
    for deck_id in selected_decks:
        if not isinstance(deck_id, str) or deck_id not in decks_by_id:
            errors.append(f"Unknown deck id in selected_decks: {deck_id!r}")
            continue
        if deck_id in seen_decks:
            errors.append(f"Duplicate deck id in selected_decks: {deck_id!r}")
            continue
        seen_decks.add(deck_id)
        valid_selected.append(deck_id)

    if mode == "conquest":
        if len(selected_decks) != max_decks:
            errors.append(
                f"Conquest mode requires exactly {max_decks} deck(s), got {len(selected_decks)}"
            )
    elif max_decks is not None and len(selected_decks) > max_decks:
        errors.append(
            f"Selected {len(selected_decks)} deck(s), exceeding max_decks={max_decks}"
        )

    if player.get("unique_classes", False):
        seen_classes: dict[str, str] = {}
        for deck_id in valid_selected:
            cls = str(decks_by_id[deck_id]["card_class"])
            if cls in seen_classes:
                errors.append(
                    f"unique_classes enabled: duplicate class {cls!r} for decks "
                    f"{seen_classes[cls]!r} and {deck_id!r}"
                )
            else:
                seen_classes[cls] = deck_id

    computed_dust = 0
    validated_crafted: dict[str, int] = {}
    for cid, count in crafted_cards.items():
        if not isinstance(cid, str) or cid not in cards:
            errors.append(f"Unknown card id in crafted_cards: {cid!r}")
            continue
        if not _is_int(count) or count <= 0:
            errors.append(
                f"crafted_cards[{cid!r}] must be an int > 0 per SPEC.md, got {count!r}"
            )
            continue
        cap = int(cards[cid]["cap"])
        own_cnt = int(owned.get(cid, 0))
        max_craftable = cap - own_cnt
        if count > max_craftable:
            errors.append(
                f"crafted_cards[{cid!r}]={count} exceeds cap - owned ({cap} - {own_cnt} = {max_craftable})"
            )
        validated_crafted[cid] = count
        computed_dust += int(cards[cid]["dust_cost"]) * count

    for deck_id in valid_selected:
        deck = decks_by_id[deck_id]
        for cid, req in deck["cards"].items():
            available = int(owned.get(cid, 0)) + validated_crafted.get(cid, 0)
            if available < req:
                errors.append(
                    f"Deck {deck_id!r} requires {req} copy/copies of card {cid!r}, "
                    f"but owned + crafted = {available}"
                )

    if _is_int(total_dust):
        if total_dust != computed_dust:
            errors.append(
                f"solution['total_dust']={total_dust} does not match "
                f"sum(dust_cost * crafted)={computed_dust}"
            )
        if total_dust > budget:
            errors.append(f"total_dust={total_dust} exceeds player budget={budget}")

    computed_winrate = sum(float(decks_by_id[did]["winrate"]) for did in valid_selected)
    if _is_number(total_winrate):
        if abs(float(total_winrate) - computed_winrate) > WINRATE_TOL:
            errors.append(
                f"solution['total_winrate']={total_winrate} does not match "
                f"sum(winrate)={computed_winrate}"
            )
        if (
            upper_bound is not None
            and _is_number(upper_bound)
            and status in ("optimal", "feasible")
            and float(total_winrate) > float(upper_bound) + 1e-6
        ):
            errors.append(
                f"solution['total_winrate']={total_winrate} exceeds upper_bound={upper_bound}"
            )

    return errors


def assert_valid_solution(instance: dict[str, Any], solution: dict[str, Any]) -> None:
    """Raise ValueError if Solution violates SPEC.md constraints for Instance."""
    errors = validate_solution(instance, solution)
    if errors:
        formatted = "\n - ".join(errors)
        raise ValueError(f"Invalid SPEC.md Solution ({len(errors)} error(s)):\n - {formatted}")

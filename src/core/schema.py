"""Shared SPEC.md schema constants, validation, and JSON I/O utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

RARITY_DUST_COST: dict[str, int] = {
    "FREE": 0,
    "COMMON": 40,
    "RARE": 100,
    "EPIC": 400,
    "LEGENDARY": 1600,
}

RARITY_CAP: dict[str, int] = {
    "FREE": 2,
    "COMMON": 2,
    "RARE": 2,
    "EPIC": 2,
    "LEGENDARY": 1,
}

REQUIRED_TOP_LEVEL_KEYS = ("meta", "cards", "decks", "player", "matchups")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def compute_dust_cost(rarity: str, card_set: str) -> int:
    """Return crafting dust cost per SPEC.md rule 3."""
    if rarity not in RARITY_DUST_COST:
        raise ValueError(f"Unknown card rarity: {rarity!r}")
    if rarity == "FREE" or card_set == "CORE":
        return 0
    return RARITY_DUST_COST[rarity]


def compute_card_cap(rarity: str) -> int:
    """Return deck copy cap per SPEC.md rule 3 (1 for LEGENDARY, 2 otherwise)."""
    if rarity not in RARITY_CAP:
        raise ValueError(f"Unknown card rarity: {rarity!r}")
    return 1 if rarity == "LEGENDARY" else 2


def _validate_cards(cards: Any, errors: list[str]) -> dict[str, dict[str, Any]]:
    if not isinstance(cards, dict):
        errors.append("'cards' must be a dict mapping str card IDs to card objects")
        return {}

    valid_cards: dict[str, dict[str, Any]] = {}
    for cid, card in cards.items():
        if not isinstance(cid, str) or not cid:
            errors.append(f"Card key {cid!r} must be a non-empty str")
            continue
        if not isinstance(card, dict):
            errors.append(f"cards[{cid!r}] must be a dict")
            continue

        for req_field in ("name", "rarity", "card_class", "set", "dust_cost", "cap"):
            if req_field not in card:
                errors.append(f"cards[{cid!r}] is missing required field {req_field!r}")

        name = card.get("name")
        if name is not None and not isinstance(name, str):
            errors.append(f"cards[{cid!r}]['name'] must be str")

        rarity = card.get("rarity")
        card_set = card.get("set")
        card_class = card.get("card_class")
        if card_class is not None and not isinstance(card_class, str):
            errors.append(f"cards[{cid!r}]['card_class'] must be str")
        if card_set is not None and not isinstance(card_set, str):
            errors.append(f"cards[{cid!r}]['set'] must be str")

        if not isinstance(rarity, str) or rarity not in RARITY_DUST_COST:
            errors.append(
                f"cards[{cid!r}]['rarity'] must be one of {sorted(RARITY_DUST_COST)}, got {rarity!r}"
            )
            continue

        if isinstance(card_set, str):
            expected_dust = compute_dust_cost(rarity, card_set)
            dust_cost = card.get("dust_cost")
            if not _is_int(dust_cost) or dust_cost != expected_dust:
                errors.append(
                    f"cards[{cid!r}]['dust_cost'] must be {expected_dust} for "
                    f"rarity={rarity!r}, set={card_set!r}, got {dust_cost!r}"
                )

        expected_cap = compute_card_cap(rarity)
        cap = card.get("cap")
        if not _is_int(cap) or cap != expected_cap:
            errors.append(
                f"cards[{cid!r}]['cap'] must be {expected_cap} for rarity={rarity!r}, got {cap!r}"
            )

        valid_cards[cid] = card

    return valid_cards


def _validate_decks(
    decks: Any,
    cards: dict[str, dict[str, Any]],
    errors: list[str],
) -> set[str]:
    if not isinstance(decks, list):
        errors.append("'decks' must be a list")
        return set()

    seen_ids: set[str] = set()
    for idx, deck in enumerate(decks):
        prefix = f"decks[{idx}]"
        if not isinstance(deck, dict):
            errors.append(f"{prefix} must be a dict")
            continue

        for req_field in ("id", "name", "card_class", "winrate", "deckstring", "cards"):
            if req_field not in deck:
                errors.append(f"{prefix} is missing required field {req_field!r}")

        deck_id = deck.get("id")
        if not isinstance(deck_id, str) or not deck_id:
            errors.append(f"{prefix}['id'] must be a non-empty str")
        elif deck_id in seen_ids:
            errors.append(f"Duplicate deck id {deck_id!r}")
        else:
            seen_ids.add(deck_id)

        for str_field in ("name", "card_class", "deckstring"):
            val = deck.get(str_field)
            if val is not None and not isinstance(val, str):
                errors.append(f"{prefix}[{str_field!r}] must be str")

        winrate = deck.get("winrate")
        if not _is_number(winrate) or not (0.0 <= float(winrate) <= 1.0):
            errors.append(f"{prefix}['winrate'] must be a float in [0.0, 1.0], got {winrate!r}")

        deck_cards = deck.get("cards")
        if not isinstance(deck_cards, dict):
            errors.append(f"{prefix}['cards'] must be a dict")
            continue

        for cid, count in deck_cards.items():
            if not isinstance(cid, str) or not cid:
                errors.append(f"{prefix}['cards'] contains non-str/empty key {cid!r}")
                continue
            if cid not in cards:
                errors.append(f"{prefix}['cards'] references unknown card id {cid!r}")
                continue
            cap = cards[cid].get("cap")
            if not _is_int(count) or count < 1 or (_is_int(cap) and count > cap):
                errors.append(
                    f"{prefix}['cards'][{cid!r}] count must be int in [1, {cap}], got {count!r}"
                )

    return seen_ids


def _validate_player(
    player: Any,
    cards: dict[str, dict[str, Any]],
    errors: list[str],
) -> str | None:
    if not isinstance(player, dict):
        errors.append("'player' must be a dict")
        return None

    for req_field in ("profile", "budget", "max_decks", "owned_cards", "mode", "conquest_lambda"):
        if req_field not in player:
            errors.append(f"player is missing required field {req_field!r}")

    profile = player.get("profile")
    if profile is not None and not isinstance(profile, str):
        errors.append("player['profile'] must be str")

    budget = player.get("budget")
    if not _is_int(budget) or budget < 0:
        errors.append(f"player['budget'] must be an int >= 0, got {budget!r}")

    mode = player.get("mode")
    if not isinstance(mode, str):
        errors.append(f"player['mode'] must be str, got {mode!r}")

    max_decks = player.get("max_decks")
    if mode == "conquest":
        if not _is_int(max_decks) or max_decks < 1:
            errors.append(
                f"player['max_decks'] must be an int >= 1 in conquest mode, got {max_decks!r}"
            )
    elif max_decks is not None and (not _is_int(max_decks) or max_decks < 1):
        errors.append(
            f"player['max_decks'] must be None or an int >= 1, got {max_decks!r}"
        )

    conquest_lambda = player.get("conquest_lambda")
    if not _is_number(conquest_lambda):
        errors.append(f"player['conquest_lambda'] must be numeric, got {conquest_lambda!r}")

    if "unique_classes" in player and not isinstance(player["unique_classes"], bool):
        errors.append(
            f"player['unique_classes'] must be a bool, got {player['unique_classes']!r}"
        )

    owned_cards = player.get("owned_cards")
    if not isinstance(owned_cards, dict):
        errors.append("player['owned_cards'] must be a dict")
    else:
        for cid, count in owned_cards.items():
            if not isinstance(cid, str) or not cid:
                errors.append(f"player['owned_cards'] contains non-str/empty key {cid!r}")
                continue
            if cid not in cards:
                errors.append(f"player['owned_cards'] references unknown card id {cid!r}")
                continue
            cap = cards[cid].get("cap")
            if not _is_int(count) or count < 0 or (_is_int(cap) and count > cap):
                errors.append(
                    f"player['owned_cards'][{cid!r}] must be int in [0, {cap}], got {count!r}"
                )

    return mode if isinstance(mode, str) else None


def _validate_matchups(
    matchups: Any,
    mode: str | None,
    deck_ids: set[str],
    errors: list[str],
) -> None:
    if matchups is None:
        return
    if not isinstance(matchups, dict):
        errors.append("'matchups' must be a dict or None")
        return

    for deck_id, opp_map in matchups.items():
        if not isinstance(deck_id, str) or deck_id not in deck_ids:
            errors.append(f"matchups references unknown deck id {deck_id!r}")
            continue
        if not isinstance(opp_map, dict):
            errors.append(f"matchups[{deck_id!r}] must be a dict")
            continue
        for opp_arch, wr in opp_map.items():
            if not isinstance(opp_arch, str) or not opp_arch:
                errors.append(f"matchups[{deck_id!r}] contains invalid archetype key {opp_arch!r}")
            if not _is_number(wr) or not (0.0 <= float(wr) <= 1.0):
                errors.append(
                    f"matchups[{deck_id!r}][{opp_arch!r}] must be in [0.0, 1.0], got {wr!r}"
                )


def validate_instance(instance: dict[str, Any]) -> list[str]:
    """Validate an Instance dict against SPEC.md and return a list of error strings."""
    errors: list[str] = []
    if not isinstance(instance, dict):
        return ["Instance root must be a JSON object (dict)"]

    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in instance:
            errors.append(f"Missing top-level key {key!r}")

    meta = instance.get("meta")
    if meta is not None and not isinstance(meta, dict):
        errors.append("'meta' must be a dict")
    elif isinstance(meta, dict) and "is_synthetic" in meta and not isinstance(meta["is_synthetic"], bool):
        errors.append("meta['is_synthetic'] must be a bool")

    valid_cards = _validate_cards(instance.get("cards"), errors)
    deck_ids = _validate_decks(instance.get("decks"), valid_cards, errors)
    mode = _validate_player(instance.get("player"), valid_cards, errors)
    _validate_matchups(instance.get("matchups"), mode, deck_ids, errors)
    return errors


def assert_valid_instance(instance: dict[str, Any]) -> None:
    """Raise ValueError if the Instance dict violates SPEC.md."""
    errors = validate_instance(instance)
    if errors:
        formatted = "\n - ".join(errors)
        raise ValueError(f"Invalid SPEC.md Instance ({len(errors)} error(s)):\n - {formatted}")


def load_instance(path: Path) -> dict[str, Any]:
    """Load an Instance JSON file from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def save_instance(instance: dict[str, Any], path: Path) -> None:
    """Save an Instance dict as formatted UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(instance, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

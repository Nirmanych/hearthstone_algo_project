"""Synthetic SUKP instance generator matching SPEC.md Section 4."""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from src.core.schema import (
    assert_valid_instance,
    compute_card_cap,
    compute_dust_cost,
    save_instance,
)

HEARTHSTONE_CLASSES: tuple[str, ...] = (
    "DEATHKNIGHT",
    "DEMONHUNTER",
    "DRUID",
    "HUNTER",
    "MAGE",
    "PALADIN",
    "PRIEST",
    "ROGUE",
    "SHAMAN",
    "WARLOCK",
    "WARRIOR",
)

RARITY_CHOICES: tuple[str, ...] = ("FREE", "COMMON", "RARE", "EPIC", "LEGENDARY")
RARITY_WEIGHTS: tuple[float, ...] = (0.05, 0.40, 0.30, 0.15, 0.10)

VALID_PROFILES = frozenset({"beginner", "mid", "veteran"})
PROFILE_OWN_PROBS: dict[str, dict[str, float]] = {
    "beginner": {"FREE": 1.0, "COMMON": 0.0, "RARE": 0.0, "EPIC": 0.0, "LEGENDARY": 0.0},
    "mid": {"FREE": 1.0, "COMMON": 0.50, "RARE": 0.50, "EPIC": 0.20, "LEGENDARY": 0.10},
    "veteran": {"FREE": 1.0, "COMMON": 0.85, "RARE": 0.85, "EPIC": 0.60, "LEGENDARY": 0.40},
}


def _select_classes(num_classes: int) -> list[str]:
    if num_classes <= len(HEARTHSTONE_CLASSES):
        return list(HEARTHSTONE_CLASSES[:num_classes])
    extra = [f"CLASS_{i}" for i in range(len(HEARTHSTONE_CLASSES) + 1, num_classes + 1)]
    return list(HEARTHSTONE_CLASSES) + extra


def _assign_zipf_weights(
    card_ids: list[str],
    rng: random.Random,
    alpha: float,
) -> dict[str, float]:
    shuffled = list(card_ids)
    rng.shuffle(shuffled)
    return {
        cid: 1.0 / ((rank + 1) ** alpha)
        for rank, cid in enumerate(shuffled)
    }


def _sample_single_deck(
    eligible_ids: list[str],
    cards: dict[str, dict[str, Any]],
    weights: dict[str, float],
    deck_size: int,
    rng: random.Random,
) -> dict[str, int]:
    remaining_cap = {cid: int(cards[cid]["cap"]) for cid in eligible_ids}
    deck_cards: dict[str, int] = {}
    slots_left = deck_size

    while slots_left > 0:
        candidates = [cid for cid in eligible_ids if remaining_cap[cid] > 0]
        if not candidates:
            raise ValueError(
                f"Insufficient eligible card copies to reach deck_size={deck_size}"
            )
        cand_weights = [weights[cid] for cid in candidates]
        chosen = rng.choices(candidates, weights=cand_weights, k=1)[0]

        avail = remaining_cap[chosen]
        if avail >= 2 and slots_left >= 2 and rng.random() < 0.75:
            add_cnt = 2
        else:
            add_cnt = 1

        deck_cards[chosen] = deck_cards.get(chosen, 0) + add_cnt
        remaining_cap[chosen] -= add_cnt
        slots_left -= add_cnt

    return {cid: deck_cards[cid] for cid in sorted(deck_cards, key=int)}


def _build_owned_cards(
    cards: dict[str, dict[str, Any]],
    profile: str,
    rng: random.Random,
) -> dict[str, int]:
    probs = PROFILE_OWN_PROBS[profile]
    two_copy_prob = 0.85 if profile == "veteran" else 0.70

    owned: dict[str, int] = {}
    for cid, card in cards.items():
        rarity = card["rarity"]
        cap = int(card["cap"])
        if rarity == "FREE" or card["set"] == "CORE":
            owned[cid] = cap
            continue

        if rng.random() < probs[rarity]:
            if cap == 2:
                owned[cid] = 2 if rng.random() < two_copy_prob else 1
            else:
                owned[cid] = 1
    return owned


def _build_matchups(
    decks: list[dict[str, Any]],
    num_archetypes: int,
    rng: random.Random,
) -> dict[str, dict[str, float]]:
    archetypes = [f"opp_{i:02d}" for i in range(1, num_archetypes + 1)]
    matchups: dict[str, dict[str, float]] = {}

    for deck in decks:
        base_wr = float(deck["winrate"])
        noise = [rng.gauss(0.0, 0.08) for _ in archetypes]
        mean_noise = sum(noise) / len(noise)
        row: dict[str, float] = {}
        for arch, eps in zip(archetypes, noise):
            val = min(0.75, max(0.25, base_wr + (eps - mean_noise)))
            row[arch] = round(val, 4)
        matchups[deck["id"]] = row

    return matchups


def generate_instance(
    *,
    num_decks: int = 25,
    num_cards: int = 250,
    num_classes: int = 11,
    deck_size: int = 30,
    budget: int = 6400,
    max_decks: int | None = 3,
    profile: str = "beginner",
    seed: int | None = 42,
    with_matchups: bool = False,
    num_opponent_archetypes: int = 8,
    conquest_lambda: float = 0.0,
    neutral_ratio: float = 0.33,
    zipf_alpha: float = 1.15,
    snapshot_date: str | None = None,
) -> dict[str, Any]:
    """Generate a synthetic SUKP Instance conforming to SPEC.md Sections 1 and 4."""
    if num_decks < 1:
        raise ValueError(f"num_decks must be >= 1, got {num_decks}")
    if num_cards < 1:
        raise ValueError(f"num_cards must be >= 1, got {num_cards}")
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if deck_size < 1:
        raise ValueError(f"deck_size must be >= 1, got {deck_size}")
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    if profile not in VALID_PROFILES:
        raise ValueError(f"profile must be one of {sorted(VALID_PROFILES)}, got {profile!r}")
    if not (0.0 <= neutral_ratio <= 1.0):
        raise ValueError(f"neutral_ratio must be in [0.0, 1.0], got {neutral_ratio}")

    rng = random.Random(seed)
    classes = _select_classes(num_classes)

    num_neutral = round(num_cards * neutral_ratio)
    class_assignments: list[str] = ["NEUTRAL"] * num_neutral
    for idx in range(num_cards - num_neutral):
        class_assignments.append(classes[idx % num_classes])
    rng.shuffle(class_assignments)

    cards: dict[str, dict[str, Any]] = {}
    pool_by_class: dict[str, list[str]] = {"NEUTRAL": []}
    for cls in classes:
        pool_by_class[cls] = []

    for idx, card_class in enumerate(class_assignments, start=1):
        cid = str(idx)
        rarity = rng.choices(RARITY_CHOICES, weights=RARITY_WEIGHTS, k=1)[0]
        card_set = "CORE" if rarity == "FREE" else "SYNTHETIC"
        cards[cid] = {
            "name": f"Card_{idx:03d}_{card_class}_{rarity}",
            "rarity": rarity,
            "card_class": card_class,
            "set": card_set,
            "dust_cost": compute_dust_cost(rarity, card_set),
            "cap": compute_card_cap(rarity),
        }
        pool_by_class[card_class].append(cid)

    for cls in classes:
        eligible = pool_by_class["NEUTRAL"] + pool_by_class[cls]
        total_cap = sum(int(cards[cid]["cap"]) for cid in eligible)
        if total_cap < deck_size:
            raise ValueError(
                f"Class {cls!r} has only {total_cap} total available card copies "
                f"(NEUTRAL + {cls}), which is less than deck_size={deck_size}. "
                "Increase num_cards or decrease deck_size/num_classes."
            )

    weights: dict[str, float] = {}
    weights.update(_assign_zipf_weights(pool_by_class["NEUTRAL"], rng, zipf_alpha))
    for cls in classes:
        weights.update(_assign_zipf_weights(pool_by_class[cls], rng, zipf_alpha))

    shuffled_classes = list(classes)
    rng.shuffle(shuffled_classes)
    deck_classes = [shuffled_classes[i % num_classes] for i in range(num_decks)]

    raw_deck_records: list[tuple[str, str, dict[str, int], int]] = []
    seen_signatures: set[tuple[tuple[str, int], ...]] = set()
    for idx, deck_class in enumerate(deck_classes, start=1):
        eligible = pool_by_class["NEUTRAL"] + pool_by_class[deck_class]
        deck_cards: dict[str, int] = {}
        for _attempt in range(25):
            candidate = _sample_single_deck(eligible, cards, weights, deck_size, rng)
            sig = tuple(candidate.items())
            deck_cards = candidate
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                break

        raw_cost = sum(
            int(cards[cid]["dust_cost"]) * cnt for cid, cnt in deck_cards.items()
        )
        raw_deck_records.append((f"deck_{idx:02d}", deck_class, deck_cards, raw_cost))

    costs = [rec[3] for rec in raw_deck_records]
    mean_cost = sum(costs) / len(costs)
    var_cost = sum((c - mean_cost) ** 2 for c in costs) / len(costs)
    std_cost = math.sqrt(var_cost)

    decks: list[dict[str, Any]] = []
    for deck_id, deck_class, deck_cards, raw_cost in raw_deck_records:
        z_cost = (raw_cost - mean_cost) / std_cost if std_cost > 0 else 0.0
        winrate = 0.50 + 0.015 * z_cost + rng.gauss(0.0, 0.035)
        winrate = round(min(0.58, max(0.42, winrate)), 4)
        decks.append(
            {
                "id": deck_id,
                "name": f"Synthetic {deck_class.title()} {deck_id.split('_')[1]}",
                "card_class": deck_class,
                "winrate": winrate,
                "deckstring": f"SYNTHETIC_{deck_id}",
                "cards": deck_cards,
            }
        )

    owned_cards = _build_owned_cards(cards, profile, rng)

    if with_matchups:
        mode = "conquest"
        resolved_max_decks = 3 if max_decks is None else max_decks
        matchups: dict[str, dict[str, float]] | None = _build_matchups(
            decks, num_opponent_archetypes, rng
        )
    else:
        mode = "standard"
        resolved_max_decks = max_decks
        matchups = None

    instance: dict[str, Any] = {
        "meta": {
            "source": "synthetic_generator",
            "date": snapshot_date or date.today().isoformat(),
            "is_synthetic": True,
            "seed": seed,
            "notes": (
                f"Synthetic SUKP instance: {num_decks} decks, {num_cards} cards, "
                f"profile={profile}, zipf_alpha={zipf_alpha}"
            ),
        },
        "cards": cards,
        "decks": decks,
        "player": {
            "profile": profile,
            "budget": budget,
            "max_decks": resolved_max_decks,
            "owned_cards": owned_cards,
            "mode": mode,
            "conquest_lambda": conquest_lambda,
        },
        "matchups": matchups,
    }

    assert_valid_instance(instance)
    return instance


def _parse_max_decks(raw_value: str) -> int | None:
    normalized = raw_value.strip().lower()
    if normalized in ("none", "null", "0"):
        return None
    value = int(normalized)
    if value < 1:
        raise argparse.ArgumentTypeError("max_decks must be >= 1, or 'none'/'0' for unlimited")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for the synthetic SUKP generator."""
    arg_parser = argparse.ArgumentParser(
        description="Generate a synthetic SPEC.md SUKP Instance JSON."
    )
    arg_parser.add_argument("--num-decks", type=int, default=25)
    arg_parser.add_argument("--num-cards", type=int, default=250)
    arg_parser.add_argument("--num-classes", type=int, default=11)
    arg_parser.add_argument("--deck-size", type=int, default=30)
    arg_parser.add_argument("--budget", type=int, default=6400)
    arg_parser.add_argument("--max-decks", type=_parse_max_decks, default=3)
    arg_parser.add_argument(
        "--profile",
        choices=sorted(VALID_PROFILES),
        default="beginner",
    )
    arg_parser.add_argument("--seed", type=int, default=42)
    arg_parser.add_argument("--with-matchups", action="store_true")
    arg_parser.add_argument("--conquest-lambda", type=float, default=0.0)
    arg_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/synthetic_instance.json"),
    )
    return arg_parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for generating a synthetic SUKP instance."""
    args = build_arg_parser().parse_args(argv)
    instance = generate_instance(
        num_decks=args.num_decks,
        num_cards=args.num_cards,
        num_classes=args.num_classes,
        deck_size=args.deck_size,
        budget=args.budget,
        max_decks=args.max_decks,
        profile=args.profile,
        seed=args.seed,
        with_matchups=args.with_matchups,
        conquest_lambda=args.conquest_lambda,
    )
    save_instance(instance, args.output)
    print(
        f"Generated synthetic instance ({len(instance['decks'])} decks, "
        f"{len(instance['cards'])} cards, profile={args.profile}, seed={args.seed}) "
        f"-> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

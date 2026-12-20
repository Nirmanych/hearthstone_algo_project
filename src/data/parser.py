"""Parser pipeline combining HearthstoneJSON cards and deckstrings into a SPEC.md Instance."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from src.core.schema import assert_valid_instance, save_instance
from src.data.deckstrings import decode_deckstring, extract_deckstring
from src.data.hearthstonejson import (
    HEARTHSTONEJSON_URL,
    CardCatalog,
    download_cards_json,
    load_card_catalog,
)


@dataclass(frozen=True)
class RawDeckEntry:
    """Single deck record loaded from a raw meta snapshot file (JSON or CSV)."""

    name: str
    winrate: float
    deckstring: str
    id: str | None = None
    card_class: str | None = None
    matchups: dict[str, float] | None = None


def _normalize_winrate(raw_value: Any, deck_label: str) -> float:
    if isinstance(raw_value, bool):
        raise ValueError(f"Invalid winrate for deck {deck_label!r}: {raw_value!r}")

    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if cleaned.endswith("%"):
            cleaned = cleaned[:-1].strip()
        try:
            value = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid winrate for deck {deck_label!r}: {raw_value!r}") from exc
    elif isinstance(raw_value, (int, float)):
        value = float(raw_value)
    else:
        raise ValueError(f"Invalid winrate for deck {deck_label!r}: {raw_value!r}")

    if not math.isfinite(value):
        raise ValueError(f"Non-finite winrate for deck {deck_label!r}: {raw_value!r}")

    if 1.0 < value <= 100.0:
        value /= 100.0

    if not (0.0 <= value <= 1.0):
        raise ValueError(
            f"Winrate for deck {deck_label!r} must be in [0.0, 1.0] or (1.0, 100.0], got {raw_value!r}"
        )
    return value


def _entry_from_mapping(item: dict[str, Any], index: int) -> RawDeckEntry:
    for required in ("name", "winrate", "deckstring"):
        if required not in item or item[required] in (None, ""):
            raise ValueError(f"Deck entry #{index} is missing required field {required!r}")

    name = str(item["name"]).strip()
    deck_id_raw = item.get("id")
    deck_id = str(deck_id_raw).strip() if deck_id_raw not in (None, "") else None
    card_class_raw = item.get("card_class")
    card_class = (
        str(card_class_raw).strip().upper() if card_class_raw not in (None, "") else None
    )

    raw_matchups = item.get("matchups")
    normalized_matchups: dict[str, float] | None = None
    if raw_matchups is not None:
        if not isinstance(raw_matchups, dict):
            raise ValueError(
                f"Deck entry #{index} ({name!r}) field 'matchups' must be a dict or null"
            )
        normalized_matchups = {}
        for opp_key, opp_wr in raw_matchups.items():
            opp_label = str(opp_key).strip()
            if not opp_label:
                raise ValueError(
                    f"Deck entry #{index} ({name!r}) has an empty opponent key in 'matchups'"
                )
            normalized_matchups[opp_label] = _normalize_winrate(opp_wr, f"{name} vs {opp_label}")

    return RawDeckEntry(
        name=name,
        winrate=_normalize_winrate(item["winrate"], name),
        deckstring=str(item["deckstring"]).strip(),
        id=deck_id,
        card_class=card_class,
        matchups=normalized_matchups,
    )


def load_raw_decks(path: Path) -> list[RawDeckEntry]:
    """Load raw deck entries from a .json or .csv file."""
    source_path = Path(path)
    suffix = source_path.suffix.lower()

    if suffix == ".json":
        with source_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict) and isinstance(payload.get("decks"), list):
            rows = payload["decks"]
        elif isinstance(payload, list):
            rows = payload
        else:
            raise ValueError(
                f"Expected a JSON list or {{\"decks\": [...]}} object in {source_path}"
            )
        return [
            _entry_from_mapping(row, idx)
            for idx, row in enumerate(rows, start=1)
            if isinstance(row, dict)
        ]

    if suffix == ".csv":
        entries: list[RawDeckEntry] = []
        with source_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                entries.append(_entry_from_mapping(row, idx))
        return entries

    raise ValueError(f"Unsupported raw decks file extension {suffix!r} (expected .json or .csv)")


def _infer_deck_class(hero_ids: list[int], catalog: CardCatalog, deck_name: str) -> str:
    for hero_id in hero_ids:
        hero_cid = str(hero_id)
        if hero_cid in catalog.hero_classes_by_id:
            return catalog.hero_classes_by_id[hero_cid]
        raw_hero = catalog.raw_by_id.get(hero_cid)
        if raw_hero and raw_hero.get("cardClass"):
            return str(raw_hero["cardClass"])
    raise ValueError(
        f"Cannot infer card_class for deck {deck_name!r} from heroes {hero_ids}; "
        "provide 'card_class' explicitly or update cards.collectible.json"
    )


def _build_instance_with_skipped(
    raw_decks: Sequence[RawDeckEntry],
    catalog: CardCatalog,
    *,
    source: str = "hearthstonejson+hsguru",
    snapshot_date: str | None = None,
    notes: str = "",
    profile: str = "beginner",
    budget: int = 3200,
    max_decks: int | None = 3,
    owned_cards: dict[str, int] | None = None,
    own_core_cards: bool = False,
    mode: str = "standard",
    conquest_lambda: float = 0.0,
    include_sideboards: bool = False,
    skip_missing_sideboards: bool = True,
    skip_unknown_cards: bool = True,
) -> tuple[dict[str, Any], set[str]]:
    """Decode raw decks, resolve card metadata, and return (Instance, skipped_card_ids)."""
    used_cards: dict[str, dict[str, Any]] = {}
    skipped_card_ids: set[str] = set()
    parsed_decks: list[dict[str, Any]] = []
    parsed_matchups: dict[str, dict[str, float]] = {}

    for idx, entry in enumerate(raw_decks, start=1):
        clean_deckstring = extract_deckstring(entry.deckstring)
        decoded = decode_deckstring(clean_deckstring)

        deck_id = entry.id or f"deck_{idx:02d}"
        card_class = (
            entry.card_class
            if entry.card_class
            else _infer_deck_class(decoded.heroes, catalog, entry.name)
        )

        deck_cards: dict[str, int] = {}
        for dbf_id, count in sorted(decoded.cards.items()):
            cid = str(dbf_id)
            if cid not in catalog.cards_by_id:
                if skip_unknown_cards:
                    skipped_card_ids.add(cid)
                    continue
                raise KeyError(
                    f"Card dbfId {cid} in deck {entry.name!r} not found in CardCatalog"
                )
            used_cards[cid] = dict(catalog.cards_by_id[cid])
            deck_cards[cid] = count

        if include_sideboards and decoded.sideboards:
            for sb_cards in decoded.sideboards.values():
                for sb_dbf_id, sb_count in sorted(sb_cards.items()):
                    sb_cid = str(sb_dbf_id)
                    if sb_cid not in catalog.cards_by_id:
                        if skip_missing_sideboards:
                            continue
                        raise KeyError(
                            f"Sideboard card dbfId {sb_cid} in deck {entry.name!r} "
                            "not found in CardCatalog"
                        )
                    used_cards[sb_cid] = dict(catalog.cards_by_id[sb_cid])
                    deck_cards[sb_cid] = deck_cards.get(sb_cid, 0) + sb_count

        parsed_decks.append(
            {
                "id": deck_id,
                "name": entry.name,
                "card_class": card_class,
                "winrate": entry.winrate,
                "deckstring": clean_deckstring,
                "cards": deck_cards,
            }
        )
        if entry.matchups is not None:
            parsed_matchups[deck_id] = dict(entry.matchups)

    resolved_owned: dict[str, int] = {}
    if owned_cards:
        for raw_cid, count in owned_cards.items():
            cid = str(raw_cid)
            if cid not in catalog.cards_by_id:
                raise KeyError(f"Owned card dbfId {cid} not found in CardCatalog")
            used_cards[cid] = dict(catalog.cards_by_id[cid])
            resolved_owned[cid] = int(count)

    if own_core_cards:
        for cid, card in used_cards.items():
            if card["set"] == "CORE":
                resolved_owned[cid] = int(card["cap"])

    instance: dict[str, Any] = {
        "meta": {
            "source": source,
            "date": snapshot_date or date.today().isoformat(),
            "is_synthetic": False,
            "seed": None,
            "notes": notes,
        },
        "cards": {cid: used_cards[cid] for cid in sorted(used_cards, key=int)},
        "decks": parsed_decks,
        "player": {
            "profile": profile,
            "budget": budget,
            "max_decks": max_decks,
            "owned_cards": resolved_owned,
            "mode": mode,
            "conquest_lambda": conquest_lambda,
        },
        "matchups": parsed_matchups if parsed_matchups else None,
    }

    assert_valid_instance(instance)
    return instance, skipped_card_ids


def build_instance(
    raw_decks: Sequence[RawDeckEntry],
    catalog: CardCatalog,
    *,
    source: str = "hearthstonejson+hsguru",
    snapshot_date: str | None = None,
    notes: str = "",
    profile: str = "beginner",
    budget: int = 3200,
    max_decks: int | None = 3,
    owned_cards: dict[str, int] | None = None,
    own_core_cards: bool = False,
    mode: str = "standard",
    conquest_lambda: float = 0.0,
    include_sideboards: bool = False,
    skip_missing_sideboards: bool = True,
    skip_unknown_cards: bool = True,
) -> dict[str, Any]:
    """Decode raw decks, resolve card metadata, and build a validated SPEC.md Instance."""
    instance, _ = _build_instance_with_skipped(
        raw_decks,
        catalog,
        source=source,
        snapshot_date=snapshot_date,
        notes=notes,
        profile=profile,
        budget=budget,
        max_decks=max_decks,
        owned_cards=owned_cards,
        own_core_cards=own_core_cards,
        mode=mode,
        conquest_lambda=conquest_lambda,
        include_sideboards=include_sideboards,
        skip_missing_sideboards=skip_missing_sideboards,
        skip_unknown_cards=skip_unknown_cards,
    )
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
    """Create the CLI argument parser."""
    arg_parser = argparse.ArgumentParser(
        description="Parse HearthstoneJSON + deckstrings into a SPEC.md Instance JSON."
    )
    arg_parser.add_argument(
        "--decks",
        type=Path,
        default=Path("data/raw/decks.json"),
        help="Path to raw decks (.json or .csv). Default: data/raw/decks.json",
    )
    arg_parser.add_argument(
        "--cards",
        type=Path,
        default=Path("data/raw/cards.collectible.json"),
        help="Path to HearthstoneJSON cards.collectible.json. Default: data/raw/cards.collectible.json",
    )
    arg_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/meta_snapshot.json"),
        help="Output Instance JSON path. Default: data/processed/meta_snapshot.json",
    )
    arg_parser.add_argument(
        "--download-cards",
        action="store_true",
        help=f"Download cards.collectible.json from {HEARTHSTONEJSON_URL} if missing.",
    )
    arg_parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download cards.collectible.json even if it already exists locally.",
    )
    arg_parser.add_argument("--source", default="hearthstonejson+hsguru", help="Metadata source tag.")
    arg_parser.add_argument("--date", default=None, help="Snapshot date (YYYY-MM-DD).")
    arg_parser.add_argument("--notes", default="", help="Optional snapshot notes.")
    arg_parser.add_argument("--profile", default="beginner", help="Default player profile label.")
    arg_parser.add_argument("--budget", type=int, default=3200, help="Default dust budget.")
    arg_parser.add_argument(
        "--max-decks",
        type=_parse_max_decks,
        default=3,
        help="Max selected decks (integer >= 1, or 'none'/'0' for unlimited). Default: 3",
    )
    arg_parser.add_argument(
        "--own-core",
        action="store_true",
        help="Mark all CORE set cards in the snapshot as owned at their copy cap.",
    )
    arg_parser.add_argument(
        "--include-sideboards",
        action="store_true",
        help="Include collectible sideboard cards (e.g. E.T.C. band) in deck card requirements.",
    )
    arg_parser.add_argument(
        "--mode",
        choices=("standard", "conquest"),
        default="standard",
        help="Default player mode ('standard' or 'conquest'). Default: standard",
    )
    arg_parser.add_argument(
        "--conquest-lambda",
        type=float,
        default=0.0,
        help="Default conquest_lambda weight for worst matchup. Default: 0.0",
    )
    arg_parser.add_argument(
        "--strict-cards",
        action="store_true",
        help=(
            "Fail with KeyError if a deckstring contains a dbfId absent from "
            "cards.collectible.json instead of skipping non-collectible companion tokens."
        ),
    )
    return arg_parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building a SPEC.md meta snapshot."""
    args = build_arg_parser().parse_args(argv)

    if args.force_download or (args.download_cards and not args.cards.exists()):
        print(f"Downloading HearthstoneJSON catalog to {args.cards} ...")
        download_cards_json(args.cards)

    if not args.cards.exists():
        raise FileNotFoundError(
            f"Card catalog not found at {args.cards}. Pass --download-cards to fetch it."
        )
    if not args.decks.exists():
        raise FileNotFoundError(f"Raw decks file not found at {args.decks}.")

    catalog = load_card_catalog(args.cards)
    raw_decks = load_raw_decks(args.decks)
    instance, skipped_card_ids = _build_instance_with_skipped(
        raw_decks,
        catalog,
        source=args.source,
        snapshot_date=args.date,
        notes=args.notes,
        profile=args.profile,
        budget=args.budget,
        max_decks=args.max_decks,
        own_core_cards=args.own_core,
        mode=args.mode,
        conquest_lambda=args.conquest_lambda,
        include_sideboards=args.include_sideboards,
        skip_unknown_cards=not args.strict_cards,
    )
    save_instance(instance, args.output)
    if skipped_card_ids:
        print(
            f"Skipped {len(skipped_card_ids)} non-collectible/unknown dbfId(s) "
            f"not in cards.collectible.json: {', '.join(sorted(skipped_card_ids, key=int))}"
        )
    print(
        f"Saved {len(instance['decks'])} deck(s) and {len(instance['cards'])} unique card(s) "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

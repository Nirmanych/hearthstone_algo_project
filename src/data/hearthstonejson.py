"""HearthstoneJSON collectible catalog downloader and normalizer."""

from __future__ import annotations

import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.schema import RARITY_DUST_COST, compute_card_cap, compute_dust_cost

HEARTHSTONEJSON_URL = "https://api.hearthstonejson.com/v1/latest/enUS/cards.collectible.json"
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; HearthstoneDeckOptimizer/1.0)"


@dataclass(frozen=True)
class CardCatalog:
    """Normalized card catalog indexed by string dbfId."""

    cards_by_id: dict[str, dict[str, Any]]
    hero_classes_by_id: dict[str, str]
    raw_by_id: dict[str, dict[str, Any]]


def download_cards_json(
    dest_path: Path,
    url: str = HEARTHSTONEJSON_URL,
    timeout: float = 30.0,
) -> Path:
    """Download cards.collectible.json from HearthstoneJSON to dest_path."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return target


def load_card_catalog(cards_json_path: Path) -> CardCatalog:
    """Load and normalize HearthstoneJSON cards.collectible.json into SPEC.md card records."""
    path = Path(cards_json_path)
    with path.open("r", encoding="utf-8") as fh:
        raw_cards = json.load(fh)

    if not isinstance(raw_cards, list):
        raise ValueError(f"Expected JSON list in {path}")

    cards_by_id: dict[str, dict[str, Any]] = {}
    hero_classes_by_id: dict[str, str] = {}
    raw_by_id: dict[str, dict[str, Any]] = {}

    for entry in raw_cards:
        if not isinstance(entry, dict):
            continue
        dbf_id = entry.get("dbfId")
        if dbf_id is None:
            continue

        cid = str(dbf_id)
        raw_by_id[cid] = entry

        card_type = str(entry.get("type", ""))
        card_class = str(entry.get("cardClass", "NEUTRAL"))
        card_set = str(entry.get("set", "UNKNOWN"))

        if card_type == "HERO" and card_class:
            hero_classes_by_id[cid] = card_class

        rarity = entry.get("rarity")
        if not isinstance(rarity, str) or rarity not in RARITY_DUST_COST:
            # Hero skins or non-standard entries without collectible rarity do not enter cards_by_id.
            continue
        if card_set == "HERO_SKINS":
            continue

        cards_by_id[cid] = {
            "name": str(entry.get("name", f"Card {cid}")),
            "rarity": rarity,
            "card_class": card_class,
            "set": card_set,
            "dust_cost": compute_dust_cost(rarity, card_set),
            "cap": compute_card_cap(rarity),
        }

    return CardCatalog(
        cards_by_id=cards_by_id,
        hero_classes_by_id=hero_classes_by_id,
        raw_by_id=raw_by_id,
    )

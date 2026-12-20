"""Hearthstone / HSReplay-style deck and card hover-preview rendering helpers."""

from __future__ import annotations

import base64
import html
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from app.i18n import HS_RENDER_LOCALE, RARITY_LABELS, t
except ModuleNotFoundError:
    from i18n import HS_RENDER_LOCALE, RARITY_LABELS, t

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CARDS_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "cards.collectible.json"
CLASS_ICONS_DIR = PROJECT_ROOT / "app" / "assets" / "classes" / "icons"
CLASS_SKINS_DIR = PROJECT_ROOT / "app" / "assets" / "classes" / "skins"

_IMAGE_MIMES: dict[str, str] = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
}

HS_TILE_URL = "https://art.hearthstonejson.com/v1/tiles/{card_id}.webp"
HS_RENDER_URL = "https://art.hearthstonejson.com/v1/render/latest/{locale}/512x/{card_id}.png"
HS_HERO_URL = "https://art.hearthstonejson.com/v1/512x/{hero_id}.jpg"

CLASS_HERO_IDS: dict[str, str] = {
    "WARRIOR": "HERO_01",
    "SHAMAN": "HERO_02",
    "ROGUE": "HERO_03",
    "PALADIN": "HERO_04",
    "HUNTER": "HERO_05",
    "DRUID": "HERO_06",
    "WARLOCK": "HERO_07",
    "MAGE": "HERO_08",
    "PRIEST": "HERO_09",
    "DEMONHUNTER": "HERO_10",
    "DEATHKNIGHT": "HERO_11",
}

CLASS_COLORS: dict[str, str] = {
    "WARRIOR": "#C74E39",
    "SHAMAN": "#2D74DA",
    "ROGUE": "#7A7E85",
    "PALADIN": "#E2B03E",
    "HUNTER": "#5CA94A",
    "DRUID": "#A96D36",
    "WARLOCK": "#8B50B4",
    "MAGE": "#4DA6DF",
    "PRIEST": "#D9DDE4",
    "DEMONHUNTER": "#2A8C64",
    "DEATHKNIGHT": "#4B86A6",
}

RARITY_MANA_BG: dict[str, str] = {
    "FREE": "#646b75",
    "COMMON": "#646b75",
    "RARE": "#2a65b8",
    "EPIC": "#7c3fa8",
    "LEGENDARY": "#b86e1c",
}

RARITY_ORDER: tuple[str, ...] = ("LEGENDARY", "EPIC", "RARE", "COMMON", "FREE")


@lru_cache(maxsize=4)
def _load_card_visual_index_cached(path_str: str) -> dict[str, dict[str, Any]]:
    path = Path(path_str)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw_cards = json.load(fh)
    if not isinstance(raw_cards, list):
        return {}

    index: dict[str, dict[str, Any]] = {}
    for entry in raw_cards:
        if not isinstance(entry, dict):
            continue
        dbf_id = entry.get("dbfId")
        card_id = entry.get("id")
        if dbf_id is None or not card_id:
            continue
        index[str(dbf_id)] = {
            "card_id": str(card_id),
            "cost": int(entry.get("cost", 0)),
            "type": str(entry.get("type", "")),
            "rarity": str(entry.get("rarity", "")),
        }
    return index


def load_card_visual_index(cards_json_path: Path = CARDS_RAW_PATH) -> dict[str, dict[str, Any]]:
    """Return mapping of str(dbfId) -> visual metadata (card_id, cost, type, rarity)."""
    return _load_card_visual_index_cached(str(Path(cards_json_path).resolve()))


def _file_to_data_uri(path: Path) -> str | None:
    mime = _IMAGE_MIMES.get(path.suffix.lower())
    if not mime or not path.is_file():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@lru_cache(maxsize=4)
def _load_class_icons_cached(dir_str: str) -> dict[str, str]:
    icons_dir = Path(dir_str)
    if not icons_dir.is_dir():
        return {}
    result: dict[str, str] = {}
    for file_path in sorted(icons_dir.iterdir()):
        if not file_path.is_file():
            continue
        uri = _file_to_data_uri(file_path)
        if uri:
            result[file_path.stem.upper()] = uri
    return result


def load_class_icon_data_uris(icons_dir: Path = CLASS_ICONS_DIR) -> dict[str, str]:
    """Return mapping of uppercase class name -> base64 data URI from icons_dir."""
    return _load_class_icons_cached(str(Path(icons_dir).resolve()))


@lru_cache(maxsize=4)
def _load_catalog_hero_ids_cached(cards_path_str: str) -> dict[str, list[str]]:
    path = Path(cards_path_str)
    by_class: dict[str, list[str]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw_cards = json.load(fh)
        if isinstance(raw_cards, list):
            for entry in raw_cards:
                if not isinstance(entry, dict):
                    continue
                if entry.get("type") != "HERO":
                    continue
                card_id = str(entry.get("id", ""))
                card_class = str(entry.get("cardClass", "")).upper()
                if card_id.startswith("HERO_") and card_class in CLASS_HERO_IDS:
                    by_class.setdefault(card_class, []).append(card_id)
    for cls, default_hero in CLASS_HERO_IDS.items():
        ids = set(by_class.get(cls, []))
        ids.add(default_hero)
        by_class[cls] = sorted(ids, key=lambda hid: (len(hid), hid))
    return by_class


def load_class_hero_skins(
    cards_json_path: Path = CARDS_RAW_PATH,
    skins_dir: Path = CLASS_SKINS_DIR,
) -> dict[str, list[str]]:
    """Return mapping of class -> list of hero skin URLs/data URIs (local skins first)."""
    catalog_ids = _load_catalog_hero_ids_cached(str(Path(cards_json_path).resolve()))
    skins_path = Path(skins_dir)
    result: dict[str, list[str]] = {}

    local_by_class: dict[str, list[str]] = {}
    if skins_path.is_dir():
        for entry in sorted(skins_path.iterdir()):
            if entry.is_dir():
                cls_key = entry.name.upper()
                if cls_key in CLASS_HERO_IDS:
                    for img in sorted(entry.iterdir()):
                        uri = _file_to_data_uri(img)
                        if uri:
                            local_by_class.setdefault(cls_key, []).append(uri)
            elif entry.is_file() and entry.suffix.lower() in _IMAGE_MIMES:
                stem_upper = entry.stem.upper()
                matched_cls = next(
                    (cls for cls in CLASS_HERO_IDS if stem_upper == cls or stem_upper.startswith(f"{cls}_") or stem_upper.startswith(f"{cls}-")),
                    None,
                )
                if matched_cls:
                    uri = _file_to_data_uri(entry)
                    if uri:
                        local_by_class.setdefault(matched_cls, []).append(uri)

    for cls in CLASS_HERO_IDS:
        urls = list(local_by_class.get(cls, []))
        for hid in catalog_ids.get(cls, [CLASS_HERO_IDS[cls]]):
            urls.append(HS_HERO_URL.format(hero_id=hid))
        result[cls] = urls
    return result


def get_hs_styles() -> str:
    """Return CSS styles for Hearthstone-themed decklists and floating card hover previews."""
    return """<style>
[data-testid="stColumn"],
[data-testid="stVerticalBlock"],
[data-testid="stElementContainer"],
[data-testid="stHtml"],
[data-testid="stMarkdownContainer"],
[role="tabpanel"] {
  overflow: visible !important;
}
[data-testid="stColumn"]:has(.hs-card-row:hover),
[data-testid="stColumn"]:has(.hs-card-row:focus-visible) {
  position: relative;
  z-index: 999;
}

.hs-deck-shell {
  max-width: 390px;
  width: 100%;
  border-radius: 10px;
  background: #141820;
  border: 1px solid #2b3544;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
  overflow: visible;
  margin-bottom: 6px;
}

.hs-deck-header {
  min-height: 92px;
  padding: 12px 14px;
  border-radius: 9px 9px 0 0;
  border-bottom: 3px solid var(--hs-class-color, #D99B26);
  background-color: #1a212d;
  background-size: cover;
  background-position: center 22%;
  background-repeat: no-repeat;
  position: relative;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
  gap: 4px;
}

.hs-deck-title-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
}

.hs-deck-name {
  font-size: 18px;
  font-weight: 800;
  color: #ffffff;
  text-shadow: 0 2px 4px rgba(0, 0, 0, 0.95), 0 0 2px rgba(0, 0, 0, 0.9);
  line-height: 1.2;
}

.hs-deck-wr {
  font-size: 16px;
  font-weight: 800;
  color: #f7c948;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  text-shadow: 0 2px 4px rgba(0, 0, 0, 0.95);
}

.hs-deck-sub {
  font-size: 12px;
  color: #e2e8f0;
  font-variant-numeric: tabular-nums;
  text-shadow: 0 1px 3px rgba(0, 0, 0, 0.95);
}

.hs-card-list {
  padding: 4px;
  background: #10141b;
  border-radius: 0 0 9px 9px;
}

.hs-card-row {
  position: relative;
  display: flex;
  align-items: stretch;
  height: 34px;
  margin-bottom: 2px;
  border: 1px solid #090c10;
  border-radius: 3px;
  background: #1c212b;
  cursor: pointer;
  outline: none;
}

.hs-card-row:last-child {
  margin-bottom: 0;
}

.hs-card-row:focus-visible {
  border-color: #f5c542;
  filter: brightness(1.08);
  z-index: 500;
}

.hs-card-row:hover {
  border-color: #f5c542;
  filter: brightness(1.08);
  z-index: 600;
}

.hs-mana-box {
  width: 34px;
  flex: 0 0 34px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 15px;
  font-weight: 800;
  color: #ffffff;
  font-variant-numeric: tabular-nums;
  text-shadow: 0 1px 2px #000000, 0 0 3px #000000;
  border-right: 1px solid #090c10;
  border-radius: 2px 0 0 2px;
}

.hs-card-body {
  flex: 1;
  min-width: 0;
  position: relative;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 0 8px 0 10px;
  background-color: #232830;
  background-size: auto 100%;
  background-position: right center;
  background-repeat: no-repeat;
}

.hs-card-name {
  font-size: 13px;
  font-weight: 700;
  color: #ffffff;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  text-shadow: 0 1px 2px #000000, 0 0 4px rgba(0, 0, 0, 0.9);
}

.hs-shared-badge {
  flex: 0 0 auto;
  font-size: 10px;
  font-weight: 700;
  color: #fde68a;
  background: rgba(15, 23, 42, 0.82);
  border: 1px solid rgba(245, 197, 66, 0.55);
  border-radius: 999px;
  padding: 1px 5px;
  line-height: 1.2;
}

.hs-count-box {
  width: 28px;
  flex: 0 0 28px;
  background: #14171d;
  border-left: 1px solid #090c10;
  border-radius: 0 2px 2px 0;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}

.hs-count-gold {
  color: #f5c542;
}

.hs-count-single {
  color: #94a3b8;
}

.hs-card-preview {
  position: absolute;
  z-index: 2000;
  width: 244px;
  pointer-events: none;
  opacity: 0;
  visibility: hidden;
}

.hs-preview-right {
  left: calc(100% + 10px);
}

.hs-preview-left {
  right: calc(100% + 10px);
}

.hs-anchor-top {
  top: -10px;
}

.hs-anchor-mid {
  top: 50%;
  transform: translateY(-50%);
}

.hs-anchor-bottom {
  bottom: -10px;
}

.hs-card-row:hover .hs-card-preview,
.hs-card-row:focus-visible .hs-card-preview {
  opacity: 1;
  visibility: visible;
}

.hs-card-list:has(.hs-card-row:hover) .hs-card-row:not(:hover) .hs-card-preview,
.hs-craft-wrap:has(.hs-card-row:hover) .hs-card-row:not(:hover) .hs-card-preview {
  opacity: 0;
  visibility: hidden;
}

@media (prefers-reduced-motion: no-preference) {
  .hs-card-preview {
    transition: opacity 0.14s ease-out, visibility 0.14s ease-out;
  }
}

.hs-render-img {
  width: 244px;
  height: auto;
  display: block;
  filter: drop-shadow(0 12px 24px rgba(0, 0, 0, 0.85));
}

.hs-preview-meta {
  margin-top: 4px;
  padding: 6px 10px;
  border-radius: 8px;
  background: rgba(15, 20, 28, 0.96);
  border: 1px solid #334155;
  color: #e2e8f0;
  font-size: 11.5px;
  line-height: 1.4;
  box-shadow: 0 8px 20px rgba(0, 0, 0, 0.7);
}

.hs-synthetic-card {
  width: 244px;
  padding: 14px;
  border-radius: 12px;
  background: linear-gradient(160deg, #252c39 0%, #151a22 100%);
  border: 2px solid #d99b26;
  color: #f8fafc;
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.85);
}

.hs-synthetic-title {
  font-size: 15px;
  font-weight: 800;
  margin-bottom: 6px;
}

.hs-synthetic-sub {
  font-size: 12px;
  color: #cbd5e1;
  line-height: 1.45;
}

.hs-craft-wrap {
  width: 100%;
  overflow: visible;
}

.hs-craft-group {
  margin-bottom: 14px;
  position: relative;
  overflow: visible;
}

.hs-craft-group:has(.hs-card-row:hover),
.hs-craft-group:has(.hs-card-row:focus-visible) {
  z-index: 950;
}

.hs-craft-group-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 10px;
  margin-bottom: 6px;
  border-radius: 6px;
  background: #151c26;
  border: 1px solid #263140;
  border-left: 4px solid var(--hs-rarity-color, #94a3b8);
}

.hs-craft-group-title {
  font-size: 13px;
  font-weight: 700;
  color: #f1f5f9;
}

.hs-craft-group-dust {
  font-size: 13px;
  font-weight: 700;
  color: #38bdf8;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.hs-craft-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 6px;
  overflow: visible;
}

.hs-craft-grid .hs-card-row {
  margin-bottom: 0;
}

@media (max-width: 1050px) {
  .hs-craft-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 680px) {
  .hs-craft-grid {
    grid-template-columns: 1fr;
  }
}

.hs-tile-badges {
  display: flex;
  align-items: center;
  gap: 4px;
  flex: 0 0 auto;
}

.hs-dust-pill {
  flex: 0 0 auto;
  font-size: 11px;
  font-weight: 700;
  color: #38bdf8;
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(56, 189, 248, 0.4);
  border-radius: 999px;
  padding: 1px 6px;
  line-height: 1.25;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.st-key-lang_ru button,
.st-key-lang_en button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  min-height: 36px;
  padding: 4px 10px;
  font-weight: 700;
}

.st-key-lang_ru button::before,
.st-key-lang_en button::before {
  content: "";
  display: inline-block;
  width: 22px;
  height: 15px;
  flex: 0 0 22px;
  border-radius: 3px;
  background-size: cover;
  background-position: center;
  background-repeat: no-repeat;
  box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.28), 0 1px 3px rgba(0, 0, 0, 0.5);
}

.st-key-lang_ru button::before {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 3 2'%3E%3Crect width='3' height='2' fill='%23D52B1E'/%3E%3Crect width='3' height='1.333' fill='%230039A6'/%3E%3Crect width='3' height='0.667' fill='%23FFFFFF'/%3E%3C/svg%3E");
}

.st-key-lang_en button::before {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 60 30'%3E%3CclipPath id='s'%3E%3Cpath d='M0,0 v30 h60 v-30 z'/%3E%3C/clipPath%3E%3CclipPath id='t'%3E%3Cpath d='M30,15 h30 v15 z v15 h-30 z h-30 v-15 z v-15 h30 z'/%3E%3C/clipPath%3E%3Cg clip-path='url(%23s)'%3E%3Cpath d='M0,0 v30 h60 v-30 z' fill='%23012169'/%3E%3Cpath d='M0,0 L60,30 M60,0 L0,30' stroke='%23FFFFFF' stroke-width='6'/%3E%3Cpath d='M0,0 L60,30 M60,0 L0,30' clip-path='url(%23t)' stroke='%23C8102E' stroke-width='4'/%3E%3Cpath d='M30,0 v30 M0,15 h60' stroke='%23FFFFFF' stroke-width='10'/%3E%3Cpath d='M30,0 v30 M0,15 h60' stroke='%23C8102E' stroke-width='6'/%3E%3C/g%3E%3C/svg%3E");
}

.hs-mu-wrap {
  background: #10141b;
  border: 1px solid #263140;
  border-radius: 10px;
  padding: 12px 14px 10px;
  overflow-x: auto;
}

.hs-mu-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 3px;
  font-variant-numeric: tabular-nums;
}

.hs-mu-deck-th {
  text-align: right;
  padding: 6px 10px 6px 4px;
  font-size: 13px;
  font-weight: 600;
  color: #e2e8f0;
  white-space: nowrap;
  max-width: 210px;
  overflow: hidden;
  text-overflow: ellipsis;
}

.hs-mu-cell {
  text-align: center;
  padding: 10px 6px;
  border-radius: 5px;
  font-size: 12px;
  font-weight: 700;
  color: #0b0f15;
  min-width: 52px;
  transition: transform 0.12s ease, filter 0.12s ease;
}

.hs-mu-cell:hover {
  filter: brightness(1.1);
  transform: scale(1.04);
}

.hs-mu-avg-row .hs-mu-deck-th {
  color: #f7c948;
  font-weight: 800;
  border-top: 1px solid #334155;
  padding-top: 9px;
}

.hs-mu-avg-row .hs-mu-cell {
  font-weight: 800;
}

.hs-mu-worst {
  box-shadow: inset 0 0 0 2px #7f1d1d, 0 0 0 1px #ef4444;
}

.hs-mu-best {
  box-shadow: inset 0 0 0 2px #064e3b, 0 0 0 1px #10b981;
}

.hs-mu-icon-cell {
  text-align: center;
  padding: 8px 2px 2px;
  vertical-align: middle;
}

.hs-mu-class-icon {
  width: 38px;
  height: 38px;
  object-fit: contain;
  border-radius: 50%;
  filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.7));
  transition: transform 0.14s ease;
  display: inline-block;
}

.hs-mu-class-icon:hover {
  transform: scale(1.16);
}

.hs-mu-text-label {
  font-size: 11px;
  font-weight: 600;
  color: #cbd5e1;
  display: inline-block;
  padding: 2px 4px;
}

.hs-mu-legend {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 8px;
  font-size: 11px;
  color: #94a3b8;
  font-variant-numeric: tabular-nums;
}

.hs-mu-legend-bar {
  width: 120px;
  height: 8px;
  border-radius: 999px;
  background: linear-gradient(90deg, #ef4444 0%, #f59e0b 50%, #10b981 100%);
}
</style>"""


def _card_sort_key(
    cid: str,
    cards_meta: dict[str, dict[str, Any]],
    visual_index: dict[str, dict[str, Any]],
) -> tuple[int, int, str]:
    meta = cards_meta[cid]
    name_key = str(meta.get("name", cid)).lower()
    vis = visual_index.get(cid)
    if vis is not None:
        return (0, int(vis.get("cost", 0)), name_key)
    return (1, -int(meta.get("dust_cost", 0)), name_key)


def _anchor_class(index: int, total: int) -> str:
    if total <= 6:
        return "hs-anchor-top"
    if index < 3:
        return "hs-anchor-top"
    if index >= total - 3:
        return "hs-anchor-bottom"
    return "hs-anchor-mid"


def _render_card_row_html(
    cid: str,
    cnt: int,
    meta: dict[str, Any],
    visual_index: dict[str, dict[str, Any]],
    *,
    usage_cnt: int,
    side_cls: str,
    anchor_cls: str,
    meta_pill_html: str,
    extra_badges_html: str = "",
    lang: str = "ru",
) -> str:
    card_name = html.escape(str(meta.get("name", cid)))
    rarity = str(meta.get("rarity", "COMMON")).upper()
    dust_cost = int(meta.get("dust_cost", 0))

    vis = visual_index.get(cid)
    card_id = vis.get("card_id") if vis else None
    mana_label = str(vis["cost"]) if vis and "cost" in vis else "•"
    mana_bg = RARITY_MANA_BG.get(rarity, "#646b75")

    if card_id:
        tile_url = HS_TILE_URL.format(card_id=card_id)
        body_style = (
            f"background-image: linear-gradient(90deg, #232830 0%, "
            f"#232830 calc(100% - 94px), "
            f"rgba(35,40,48,0.48) calc(100% - 62px), "
            f"rgba(35,40,48,0.06) 100%), url('{tile_url}');"
        )
    else:
        body_style = "background: linear-gradient(90deg, #232830 0%, #1a202c 100%);"

    if rarity == "LEGENDARY":
        count_html = '<div class="hs-count-box hs-count-gold">★</div>'
    elif cnt >= 2:
        count_html = f'<div class="hs-count-box hs-count-gold">{cnt}</div>'
    else:
        count_html = f'<div class="hs-count-box hs-count-single">{cnt}</div>'

    shared_badge = (
        f'<span class="hs-shared-badge">×{usage_cnt}</span>' if usage_cnt >= 2 else ""
    )
    badges_html = ""
    if shared_badge or extra_badges_html:
        badges_html = f'<span class="hs-tile-badges">{shared_badge}{extra_badges_html}</span>'

    if card_id:
        locale = HS_RENDER_LOCALE.get(lang, "enUS")
        render_url = HS_RENDER_URL.format(locale=locale, card_id=card_id)
        preview_inner = (
            f'<img class="hs-render-img" src="{render_url}" '
            f'loading="lazy" alt="{card_name}" />'
            f"{meta_pill_html}"
        )
    else:
        preview_inner = (
            f'<div class="hs-synthetic-card">'
            f'<div class="hs-synthetic-title">{card_name}</div>'
            f'<div class="hs-synthetic-sub">'
            f"{html.escape(t(lang, 'syn_rarity'))} <b>{html.escape(rarity)}</b><br/>"
            f"{html.escape(t(lang, 'syn_class'))} <b>{html.escape(str(meta.get('card_class', 'NEUTRAL')))}</b><br/>"
            f"{html.escape(t(lang, 'syn_price'))} <b>{dust_cost:,}</b> {html.escape(t(lang, 'dust_unit'))}"
            f"</div></div>{meta_pill_html}"
        )

    return (
        f'<div class="hs-card-row" tabindex="0">'
        f'<div class="hs-mana-box" style="background:{mana_bg};">{mana_label}</div>'
        f'<div class="hs-card-body" style="{body_style}">'
        f'<span class="hs-card-name">{card_name}</span>'
        f"{badges_html}"
        f"</div>"
        f"{count_html}"
        f'<div class="hs-card-preview {side_cls} {anchor_cls}">{preview_inner}</div>'
        f"</div>"
    )


def render_deck_html(
    deck: dict[str, Any],
    cards_meta: dict[str, dict[str, Any]],
    owned_cards: dict[str, int],
    card_usage_in_portfolio: Counter[str],
    visual_index: dict[str, dict[str, Any]],
    *,
    auto_cost: int,
    shared_cnt: int,
    preview_side: str = "right",
    hero_bg_url: str | None = None,
    lang: str = "ru",
) -> str:
    """Render a Hearthstone/HSReplay-style deck card with hoverable full card previews."""
    card_class = str(deck.get("card_class", "NEUTRAL")).upper()
    class_color = CLASS_COLORS.get(card_class, "#D99B26")
    hero_id = CLASS_HERO_IDS.get(card_class)
    resolved_hero_url = hero_bg_url or (HS_HERO_URL.format(hero_id=hero_id) if hero_id else None)
    if resolved_hero_url:
        hero_bg = (
            f"background-image: linear-gradient(180deg, rgba(16,20,27,0.20) 0%, "
            f"rgba(16,20,27,0.88) 85%, rgba(16,20,27,0.96) 100%), "
            f"url('{resolved_hero_url}');"
        )
    else:
        hero_bg = "background-image: linear-gradient(135deg, #242c3b 0%, #141820 100%);"

    deck_name = html.escape(str(deck.get("name", "Deck")))
    class_label = html.escape(card_class)
    winrate_pct = float(deck.get("winrate", 0.0)) * 100.0
    side_cls = "hs-preview-left" if preview_side == "left" else "hs-preview-right"

    sorted_items = sorted(
        deck["cards"].items(),
        key=lambda kv: _card_sort_key(kv[0], cards_meta, visual_index),
    )
    total_rows = len(sorted_items)

    row_fragments: list[str] = []
    for idx, (cid, cnt_raw) in enumerate(sorted_items):
        cnt = int(cnt_raw)
        meta = cards_meta[cid]
        card_name = html.escape(str(meta.get("name", cid)))
        rarity = str(meta.get("rarity", "COMMON")).upper()
        dust_cost = int(meta.get("dust_cost", 0))
        owned_cnt = int(owned_cards.get(cid, 0))
        missing_cnt = max(0, cnt - owned_cnt)
        usage_cnt = int(card_usage_in_portfolio.get(cid, 1))

        need_text = (
            t(lang, "craft_line", missing=missing_cnt, dust_cost=dust_cost, total=missing_cnt * dust_cost)
            if missing_cnt > 0 and dust_cost > 0
            else html.escape(t(lang, "in_collection_ok"))
        )
        shared_text = html.escape(t(lang, "in_n_decks", count=usage_cnt)) if usage_cnt >= 2 else ""
        owned_text = html.escape(t(lang, "owned_fraction", owned=owned_cnt, need=cnt))
        meta_pill = (
            f'<div class="hs-preview-meta">'
            f"<div><b>{card_name}</b> · {html.escape(rarity)}</div>"
            f"<div>{owned_text} · {need_text}{shared_text}</div>"
            f"</div>"
        )

        row_fragments.append(
            _render_card_row_html(
                cid,
                cnt,
                meta,
                visual_index,
                usage_cnt=usage_cnt,
                side_cls=side_cls,
                anchor_cls=_anchor_class(idx, total_rows),
                meta_pill_html=meta_pill,
                lang=lang,
            )
        )

    dust_unit = html.escape(t(lang, "dust_unit"))
    shared_label = html.escape(t(lang, "shared_cards_count", count=shared_cnt))
    return (
        f'<div class="hs-deck-shell" style="--hs-class-color:{class_color};">'
        f'<div class="hs-deck-header" style="{hero_bg}">'
        f'<div class="hs-deck-title-row">'
        f'<span class="hs-deck-name">{deck_name}</span>'
        f'<span class="hs-deck-wr">{winrate_pct:.1f}% WR</span>'
        f"</div>"
        f'<div class="hs-deck-sub">'
        f"{class_label} · {auto_cost:,} {dust_unit} · {shared_label}"
        f"</div>"
        f"</div>"
        f'<div class="hs-card-list">{"".join(row_fragments)}</div>'
        f"</div>"
    )


def render_crafting_list_html(
    crafted_cards: dict[str, int],
    cards_meta: dict[str, dict[str, Any]],
    card_usage_in_portfolio: Counter[str],
    visual_index: dict[str, dict[str, Any]],
    *,
    deck_names_by_card: dict[str, list[str]] | None = None,
    lang: str = "ru",
) -> str:
    """Render crafting list grouped by rarity using Hearthstone card tiles and hover renders."""
    grouped: dict[str, list[tuple[str, int]]] = {r: [] for r in RARITY_ORDER}
    extra_groups: dict[str, list[tuple[str, int]]] = {}

    for cid, cnt_raw in crafted_cards.items():
        cnt = int(cnt_raw)
        if cnt <= 0:
            continue
        rarity = str(cards_meta[cid].get("rarity", "COMMON")).upper()
        if rarity in grouped:
            grouped[rarity].append((cid, cnt))
        else:
            extra_groups.setdefault(rarity, []).append((cid, cnt))

    ordered_groups: list[tuple[str, list[tuple[str, int]]]] = [
        (r, grouped[r]) for r in RARITY_ORDER if grouped[r]
    ] + [(r, items) for r, items in extra_groups.items() if items]

    if not ordered_groups:
        return ""

    rarity_map = RARITY_LABELS.get(lang, RARITY_LABELS["ru"])
    num_groups = len(ordered_groups)
    group_fragments: list[str] = []
    for group_idx, (rarity, items) in enumerate(ordered_groups):
        sorted_items = sorted(
            items,
            key=lambda kv: (
                -(int(cards_meta[kv[0]].get("dust_cost", 0)) * kv[1]),
                -int(card_usage_in_portfolio.get(kv[0], 1)),
                int(visual_index.get(kv[0], {}).get("cost", 0)),
                str(cards_meta[kv[0]].get("name", kv[0])).lower(),
            ),
        )

        total_copies = sum(cnt for _, cnt in sorted_items)
        group_dust = sum(int(cards_meta[cid].get("dust_cost", 0)) * cnt for cid, cnt in sorted_items)
        rarity_color = RARITY_MANA_BG.get(rarity, "#646b75")
        rarity_label = html.escape(rarity_map.get(rarity, rarity.title()))

        tile_fragments: list[str] = []
        total_in_group = len(sorted_items)
        for idx, (cid, cnt) in enumerate(sorted_items):
            meta = cards_meta[cid]
            card_name = html.escape(str(meta.get("name", cid)))
            card_class = html.escape(str(meta.get("card_class", "NEUTRAL")))
            card_set = html.escape(str(meta.get("set", "")))
            dust_cost = int(meta.get("dust_cost", 0))
            total_dust = dust_cost * cnt
            usage_cnt = int(card_usage_in_portfolio.get(cid, 1))

            side_cls = "hs-preview-left" if (idx % 3) == 2 else "hs-preview-right"
            if group_idx == num_groups - 1 and idx >= max(0, total_in_group - 3):
                anchor_cls = "hs-anchor-bottom"
            elif group_idx == 0 and idx < 3:
                anchor_cls = "hs-anchor-top"
            else:
                anchor_cls = "hs-anchor-mid"

            deck_list = deck_names_by_card.get(cid, []) if deck_names_by_card else []
            decks_line = (
                f"<div>{html.escape(t(lang, 'decks_line', decks=', '.join(deck_list)))}</div>"
                if deck_list
                else ""
            )
            set_suffix = f" · {card_set}" if card_set else ""
            craft_line = t(lang, "craft_line_full", cnt=cnt, dust_cost=dust_cost, total=total_dust)
            meta_pill = (
                f'<div class="hs-preview-meta">'
                f"<div><b>{card_name}</b> · {html.escape(rarity)} · {card_class}{set_suffix}</div>"
                f"<div>{craft_line}</div>"
                f"{decks_line}"
                f"</div>"
            )
            dust_pill = f'<span class="hs-dust-pill">{total_dust:,}</span>'

            tile_fragments.append(
                _render_card_row_html(
                    cid,
                    cnt,
                    meta,
                    visual_index,
                    usage_cnt=usage_cnt,
                    side_cls=side_cls,
                    anchor_cls=anchor_cls,
                    meta_pill_html=meta_pill,
                    extra_badges_html=dust_pill,
                    lang=lang,
                )
            )

        group_title = html.escape(
            t(lang, "craft_group_title", rarity=rarity_label, positions=total_in_group, copies=total_copies)
        )
        group_dust_label = html.escape(t(lang, "craft_group_dust", dust=group_dust))
        group_fragments.append(
            f'<div class="hs-craft-group" style="--hs-rarity-color:{rarity_color};">'
            f'<div class="hs-craft-group-header">'
            f'<span class="hs-craft-group-title">{group_title}</span>'
            f'<span class="hs-craft-group-dust">{group_dust_label}</span>'
            f"</div>"
            f'<div class="hs-craft-grid">{"".join(tile_fragments)}</div>'
            f"</div>"
        )

    return f'<div class="hs-craft-wrap">{"".join(group_fragments)}</div>'


def _matchup_cell_bg(wr_pct: float) -> str:
    """Interpolate winrate % in [30, 70] across #EF4444 -> #F59E0B -> #10B981."""
    clamped = max(30.0, min(70.0, float(wr_pct)))
    if clamped <= 50.0:
        t_val = (clamped - 30.0) / 20.0
        r = round(239 + (245 - 239) * t_val)
        g = round(68 + (158 - 68) * t_val)
        b = round(68 + (11 - 68) * t_val)
    else:
        t_val = (clamped - 50.0) / 20.0
        r = round(245 + (16 - 245) * t_val)
        g = round(158 + (185 - 158) * t_val)
        b = round(11 + (129 - 11) * t_val)
    return f"rgb({r}, {g}, {b})"


def render_matchup_matrix_html(
    mu_df: pd.DataFrame,
    *,
    icon_uris: dict[str, str],
    worst_opp: str | None = None,
    best_opp: str | None = None,
    lang: str = "ru",
) -> str:
    """Render an HSReplay-style HTML/CSS matchup heatmap with class icons along the bottom."""
    if mu_df.empty:
        return ""

    columns = list(mu_df.columns)
    num_rows = len(mu_df.index)
    body_rows: list[str] = []

    for row_idx, row_label in enumerate(mu_df.index):
        is_avg = row_idx == num_rows - 1
        row_cls = ' class="hs-mu-avg-row"' if is_avg else ""
        safe_row = html.escape(str(row_label))
        cells: list[str] = [f'<th class="hs-mu-deck-th" title="{safe_row}">{safe_row}</th>']

        for col in columns:
            val = float(mu_df.loc[row_label, col])
            bg = _matchup_cell_bg(val)
            extra_cls = ""
            if is_avg:
                if col == worst_opp:
                    extra_cls = " hs-mu-worst"
                elif col == best_opp:
                    extra_cls = " hs-mu-best"
            safe_col = html.escape(str(col))
            cells.append(
                f'<td class="hs-mu-cell{extra_cls}" style="background:{bg};" '
                f'title="{safe_row} vs {safe_col}: {val:.1f}%">{val:.1f}%</td>'
            )
        body_rows.append(f"<tr{row_cls}>{''.join(cells)}</tr>")

    footer_cells: list[str] = ['<th></th>']
    for col in columns:
        col_str = str(col)
        safe_col = html.escape(col_str)
        uri = icon_uris.get(col_str.upper())
        if uri:
            footer_cells.append(
                f'<th class="hs-mu-icon-cell">'
                f'<img class="hs-mu-class-icon" src="{uri}" alt="{safe_col}" title="{safe_col}" />'
                f"</th>"
            )
        else:
            footer_cells.append(
                f'<th class="hs-mu-icon-cell"><span class="hs-mu-text-label">{safe_col}</span></th>'
            )

    legend_label = html.escape(t(lang, "matchup_colorbar"))
    return (
        f'<div class="hs-mu-wrap">'
        f'<table class="hs-mu-table">'
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"<tfoot><tr>{''.join(footer_cells)}</tr></tfoot>"
        f"</table>"
        f'<div class="hs-mu-legend">'
        f"<span>{legend_label}:</span>"
        f"<span>30%</span>"
        f'<span class="hs-mu-legend-bar"></span>'
        f"<span>70%</span>"
        f"</div>"
        f"</div>"
    )

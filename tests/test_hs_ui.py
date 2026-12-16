"""Unit tests for app/hs_ui.py."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from app.hs_ui import (
    CARDS_RAW_PATH,
    get_hs_styles,
    load_card_visual_index,
    render_crafting_list_html,
    render_deck_html,
)
from app.i18n import TRANSLATIONS

META_SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "meta_snapshot.json"


class TestHearthstoneUI(unittest.TestCase):
    def test_visual_index_covers_meta_snapshot_and_egg_of_khelos(self) -> None:
        visual_index = load_card_visual_index(CARDS_RAW_PATH)
        self.assertIn("118487", visual_index)
        egg = visual_index["118487"]
        self.assertEqual(egg["card_id"], "DINO_410")
        self.assertEqual(egg["cost"], 3)

        with META_SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        missing = [cid for cid in snapshot["cards"] if cid not in visual_index]
        self.assertEqual(missing, [])

    def test_render_deck_html_real_cards_sorting_escaping_and_urls(self) -> None:
        visual_index = load_card_visual_index(CARDS_RAW_PATH)
        deck = {
            "id": "infinity_paladin",
            "name": "Infinity Paladin",
            "card_class": "PALADIN",
            "winrate": 0.566,
            "deckstring": "AAECAZ8F...",
            "cards": {
                "126616": 2,  # Judgment (6 mana, EPIC)
                "118487": 1,  # The Egg of Khelos (3 mana, LEGENDARY)
                "69532": 2,   # Consecration (cost in raw json)
                "117107": 2,  # Sun's Reckoning (apostrophe check)
            },
        }
        with META_SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        cards_meta = snapshot["cards"]

        # Verify apostrophe card exists in snapshot or fallback cleanly if not
        if "117107" not in cards_meta:
            deck["cards"].pop("117107")
            # Inject a test card with apostrophe into a local copy of cards_meta
            cards_meta = dict(cards_meta)
            cards_meta["999001"] = {
                "name": "Sun's Reckoning",
                "rarity": "RARE",
                "card_class": "PALADIN",
                "set": "TEST",
                "dust_cost": 100,
                "cap": 2,
            }
            deck["cards"]["999001"] = 2

        html_out = render_deck_html(
            deck,
            cards_meta,
            owned_cards={"126616": 1},
            card_usage_in_portfolio=Counter({"118487": 1, "126616": 2, "69532": 1, "999001": 1}),
            visual_index=visual_index,
            auto_cost=3540,
            shared_cnt=1,
            preview_side="right",
        )

        self.assertIn("HERO_04.jpg", html_out)
        self.assertIn("https://art.hearthstonejson.com/v1/tiles/DINO_410.webp", html_out)
        self.assertIn("https://art.hearthstonejson.com/v1/render/latest/ruRU/512x/DINO_410.png", html_out)
        self.assertIn("calc(100% - 94px)", html_out)
        self.assertIn("Общих карт: 1", html_out)
        self.assertIn("Имеется:", html_out)
        self.assertIn('<div class="hs-count-box hs-count-gold">★</div>', html_out)
        self.assertIn('<div class="hs-count-box hs-count-gold">2</div>', html_out)
        self.assertIn("hs-preview-right", html_out)
        # Escaped apostrophe check
        self.assertIn("Sun&#x27;s Reckoning", html_out)

        # Mana ascending order: The Egg of Khelos (3) before Judgment (6)
        egg_pos = html_out.index("The Egg of Khelos")
        judgment_pos = html_out.index("Judgment")
        self.assertLess(egg_pos, judgment_pos)

        html_en = render_deck_html(
            deck,
            cards_meta,
            owned_cards={"126616": 1},
            card_usage_in_portfolio=Counter({"118487": 1, "126616": 2, "69532": 1, "999001": 1}),
            visual_index=visual_index,
            auto_cost=3540,
            shared_cnt=1,
            preview_side="right",
            lang="en",
        )
        self.assertIn("https://art.hearthstonejson.com/v1/render/latest/enUS/512x/DINO_410.png", html_en)
        self.assertIn("3,540 dust", html_en)
        self.assertIn("Shared cards: 1", html_en)
        self.assertIn("Owned:", html_en)

    def test_render_deck_html_synthetic_fallback(self) -> None:
        deck = {
            "id": "syn_1",
            "name": "Synthetic Mage",
            "card_class": "MAGE",
            "winrate": 0.55,
            "deckstring": "SYN",
            "cards": {
                "c_leg": 1,
                "c_com": 2,
            },
        }
        cards_meta = {
            "c_leg": {
                "name": "Arcane Legend",
                "rarity": "LEGENDARY",
                "card_class": "MAGE",
                "set": "SYNTHETIC",
                "dust_cost": 1600,
                "cap": 1,
            },
            "c_com": {
                "name": "Bolt",
                "rarity": "COMMON",
                "card_class": "MAGE",
                "set": "SYNTHETIC",
                "dust_cost": 40,
                "cap": 2,
            },
        }

        html_out = render_deck_html(
            deck,
            cards_meta,
            owned_cards={},
            card_usage_in_portfolio=Counter({"c_leg": 1, "c_com": 1}),
            visual_index={},
            auto_cost=1680,
            shared_cnt=0,
            preview_side="left",
        )

        self.assertIn("HERO_08.jpg", html_out)
        self.assertIn("hs-synthetic-card", html_out)
        self.assertIn("hs-preview-left", html_out)
        self.assertNotIn("art.hearthstonejson.com/v1/tiles/", html_out)
        self.assertNotIn("art.hearthstonejson.com/v1/render/", html_out)

    def test_i18n_keys_match_between_ru_and_en(self) -> None:
        self.assertEqual(set(TRANSLATIONS["ru"].keys()), set(TRANSLATIONS["en"].keys()))

    def test_styles_contain_overflow_and_preview_rules(self) -> None:
        css = get_hs_styles()
        self.assertIn("overflow: visible !important;", css)
        self.assertIn(".hs-card-preview", css)
        self.assertIn(".hs-craft-grid", css)
        self.assertIn(":focus-visible", css)
        self.assertNotIn(":focus-within", css)
        self.assertIn(".hs-card-list:has(.hs-card-row:hover) .hs-card-row:not(:hover) .hs-card-preview", css)
        self.assertIn(".st-key-lang_ru button::before", css)
        self.assertIn(".st-key-lang_en button::before", css)
        self.assertIn("prefers-reduced-motion: no-preference", css)

    def test_render_crafting_list_html_real_cards_and_groups(self) -> None:
        visual_index = load_card_visual_index(CARDS_RAW_PATH)
        with META_SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        cards_meta = dict(snapshot["cards"])
        # Ensure we have 3 legendaries to test the 3rd-column left-preview rule, plus an epic
        cards_meta["999002"] = {
            "name": "Chef Neth'rek",
            "rarity": "LEGENDARY",
            "card_class": "DRUID",
            "set": "ESCAPEFROM_VIOLET_HOLD",
            "dust_cost": 1600,
            "cap": 1,
        }
        cards_meta["999003"] = {
            "name": "Azalina Soulsever",
            "rarity": "LEGENDARY",
            "card_class": "PRIEST",
            "set": "ESCAPEFROM_VIOLET_HOLD",
            "dust_cost": 1600,
            "cap": 1,
        }
        crafted = {
            "118487": 1,  # The Egg of Khelos (LEGENDARY, 1600)
            "999002": 1,  # Chef Neth'rek (LEGENDARY, 1600, apostrophe)
            "999003": 1,  # Azalina Soulsever (LEGENDARY, 1600)
            "126616": 2,  # Judgment (EPIC, 800)
        }
        usage = Counter({"118487": 1, "999002": 1, "999003": 1, "126616": 2})
        deck_names = {
            "118487": ["Infinity Paladin"],
            "126616": ["Infinity Paladin", "Quest Paladin"],
        }

        html_out = render_crafting_list_html(
            crafted,
            cards_meta,
            usage,
            visual_index,
            deck_names_by_card=deck_names,
        )

        self.assertIn("hs-craft-wrap", html_out)
        self.assertIn("Легендарные · 3 поз. (3 шт.)", html_out)
        self.assertIn("4,800 пыли", html_out)
        self.assertIn("Эпические · 1 поз. (2 шт.)", html_out)
        self.assertIn("800 пыли", html_out)
        self.assertLess(html_out.index("Легендарные"), html_out.index("Эпические"))
        self.assertIn("https://art.hearthstonejson.com/v1/tiles/DINO_410.webp", html_out)
        self.assertIn("https://art.hearthstonejson.com/v1/render/latest/ruRU/512x/DINO_410.png", html_out)
        self.assertIn("hs-preview-left", html_out)
        self.assertIn("Chef Neth&#x27;rek", html_out)
        self.assertIn("Колоды: Infinity Paladin, Quest Paladin", html_out)
        self.assertIn('<span class="hs-shared-badge">×2</span>', html_out)
        self.assertIn('<span class="hs-dust-pill">1,600</span>', html_out)

        html_en = render_crafting_list_html(
            crafted,
            cards_meta,
            usage,
            visual_index,
            deck_names_by_card=deck_names,
            lang="en",
        )
        self.assertIn("https://art.hearthstonejson.com/v1/render/latest/enUS/512x/DINO_410.png", html_en)
        self.assertIn("Legendary · 3 items (3 copies)", html_en)
        self.assertIn("4,800 dust", html_en)
        self.assertIn("Epic · 1 items (2 copies)", html_en)
        self.assertIn("Decks: Infinity Paladin, Quest Paladin", html_en)

    def test_render_crafting_list_html_synthetic_fallback(self) -> None:
        cards_meta = {
            "syn_1": {
                "name": "Synthetic Epic",
                "rarity": "EPIC",
                "card_class": "MAGE",
                "set": "SYNTHETIC",
                "dust_cost": 400,
                "cap": 2,
            }
        }
        html_out = render_crafting_list_html(
            {"syn_1": 2},
            cards_meta,
            Counter({"syn_1": 1}),
            visual_index={},
        )
        self.assertIn("hs-synthetic-card", html_out)
        self.assertIn("800 пыли", html_out)
        self.assertNotIn("art.hearthstonejson.com/v1/tiles/", html_out)
        self.assertNotIn("art.hearthstonejson.com/v1/render/", html_out)

    def test_i18n_keys_match_between_ru_and_en(self) -> None:
        self.assertEqual(set(TRANSLATIONS["ru"].keys()), set(TRANSLATIONS["en"].keys()))


if __name__ == "__main__":
    unittest.main()

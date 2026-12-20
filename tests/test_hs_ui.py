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

    def test_build_effective_instance_conquest_and_unique_classes(self) -> None:
        import copy
        from app.app import build_effective_instance

        with META_SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            base = json.load(fh)
        snapshot = copy.deepcopy(base)

        eff = build_effective_instance(
            base,
            budget=12000,
            max_decks=3,
            own_core=True,
            mode="conquest",
            conquest_lambda=1.5,
            unique_classes=True,
        )
        self.assertEqual(base, snapshot)
        self.assertEqual(eff["player"]["mode"], "conquest")
        self.assertEqual(eff["player"]["conquest_lambda"], 1.5)
        self.assertTrue(eff["player"]["unique_classes"])

    def test_build_matchup_matrix_real_snapshot(self) -> None:
        from app.app import build_matchup_matrix

        with META_SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            snapshot = json.load(fh)

        selected = [d["id"] for d in snapshot["decks"][:3]]
        df, worst_opp, worst_val, best_opp, best_val = build_matchup_matrix(
            snapshot, selected, avg_label="Lineup Average"
        )
        self.assertEqual(df.shape, (4, 11))
        self.assertEqual(df.index[-1], "Lineup Average")
        self.assertIsNotNone(worst_opp)
        self.assertIsNotNone(best_opp)
        assert worst_val is not None and best_val is not None
        self.assertLessEqual(worst_val, best_val)

    def test_format_solver_details_sa_and_conquest(self) -> None:
        from app.app import _format_solver_details

        row = {
            "upper_bound": None,
            "extra": {
                "iterations": 5000,
                "improvements": 12,
                "worst_matchup": 0.542,
            },
        }
        details = _format_solver_details(row)
        self.assertIn("iters=5,000", details)
        self.assertIn("impr=12", details)
        self.assertIn("worst_mu=54.2%", details)

    def test_load_class_icon_data_uris_covers_all_11_classes(self) -> None:
        from app.hs_ui import CLASS_HERO_IDS, load_class_icon_data_uris

        icons = load_class_icon_data_uris()
        for cls in CLASS_HERO_IDS:
            self.assertIn(cls, icons)
            self.assertTrue(icons[cls].startswith("data:image/webp;base64,"))

    def test_load_class_hero_skins_returns_multiple_skins_and_prefers_local(self) -> None:
        import tempfile
        from app.hs_ui import CLASS_HERO_IDS, load_class_hero_skins

        skins = load_class_hero_skins()
        for cls in CLASS_HERO_IDS:
            self.assertGreaterEqual(len(skins[cls]), 10)

        with tempfile.TemporaryDirectory() as tmp:
            skins_dir = Path(tmp)
            dh_dir = skins_dir / "demonhunter"
            dh_dir.mkdir(parents=True)
            (dh_dir / "custom_1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            local_skins = load_class_hero_skins(skins_dir=skins_dir)
            self.assertTrue(local_skins["DEMONHUNTER"][0].startswith("data:image/png;base64,"))
            self.assertGreater(len(local_skins["DEMONHUNTER"]), 10)

    def test_render_matchup_matrix_html_with_icons_and_fallback(self) -> None:
        import pandas as pd
        from app.app import build_matchup_matrix
        from app.hs_ui import load_class_icon_data_uris, render_matchup_matrix_html

        with META_SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        selected = [d["id"] for d in snapshot["decks"][:3]]
        mu_df, worst_opp, _w, best_opp, _b = build_matchup_matrix(
            snapshot, selected, avg_label="Среднее лайнапа"
        )
        html_out = render_matchup_matrix_html(
            mu_df,
            icon_uris=load_class_icon_data_uris(),
            worst_opp=worst_opp,
            best_opp=best_opp,
            lang="ru",
        )
        self.assertEqual(html_out.count('class="hs-mu-class-icon"'), 11)
        self.assertIn("hs-mu-worst", html_out)
        self.assertIn("hs-mu-best", html_out)
        self.assertIn("Среднее лайнапа", html_out)

        syn_df = pd.DataFrame([[50.0, 60.0]], index=["Deck A"], columns=["Archetype_1", "Archetype_2"])
        syn_html = render_matchup_matrix_html(syn_df, icon_uris={}, lang="en")
        self.assertIn("hs-mu-text-label", syn_html)
        self.assertIn("Archetype_1", syn_html)

    def test_render_deck_html_custom_hero_bg_url(self) -> None:
        deck = {
            "id": "dh_1",
            "name": "Void DH",
            "card_class": "DEMONHUNTER",
            "winrate": 0.55,
            "deckstring": "AAEC...",
            "cards": {},
        }
        custom_url = "https://art.hearthstonejson.com/v1/512x/HERO_10a.jpg"
        html_out = render_deck_html(
            deck,
            {},
            {},
            Counter(),
            {},
            auto_cost=0,
            shared_cnt=0,
            hero_bg_url=custom_url,
        )
        self.assertIn(custom_url, html_out)

    def test_compute_budget_curve_progress_callback(self) -> None:
        from app.app import compute_budget_curve
        from src.solvers.greedy import solve as greedy_solve

        with META_SNAPSHOT_PATH.open("r", encoding="utf-8") as fh:
            snapshot = json.load(fh)

        seen: list[tuple[int, int, int]] = []
        df = compute_budget_curve(
            snapshot,
            greedy_solve,
            current_budget=10000,
            seed=42,
            steps=4,
            on_progress=lambda step, total, b: seen.append((step, total, b)),
        )
        self.assertEqual(len(seen), len(df))
        self.assertEqual([s for s, _t, _b in seen], list(range(1, len(df) + 1)))
        self.assertTrue(all(t == len(df) for _s, t, _b in seen))

    def test_render_progress_html_has_badge_and_scale(self) -> None:
        from app.app import _render_progress_html

        out = _render_progress_html(0.42, "Solving...")
        self.assertIn("position:fixed", out)
        self.assertIn("42%", out)
        self.assertIn("width:42.0%", out)
        for mark in ("0%", "25%", "50%", "75%", "100%"):
            self.assertIn(f"<span>{mark}</span>", out)


if __name__ == "__main__":
    unittest.main()

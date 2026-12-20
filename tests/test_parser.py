"""Unit tests for HearthstoneJSON catalog loading, schema validation, and parser CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.core.schema import assert_valid_instance, load_instance, validate_instance
from src.data.deckstrings import DeckFormat, DecodedDeck, encode_deckstring
from src.data.hearthstonejson import load_card_catalog
from src.data.parser import build_instance, load_raw_decks, main


def _sample_catalog_payload() -> list[dict]:
    return [
        {
            "dbfId": 637,
            "name": "Jaina Proudmoore",
            "cardClass": "MAGE",
            "set": "HERO_SKINS",
            "type": "HERO",
        },
        {
            "dbfId": 7,
            "name": "Garrosh Hellscream",
            "cardClass": "WARRIOR",
            "set": "CORE",
            "type": "HERO",
            "rarity": "FREE",
        },
        {
            "dbfId": 69566,
            "name": "Zilliax Deluxe 3000",
            "rarity": "LEGENDARY",
            "cardClass": "NEUTRAL",
            "set": "WHIZBANGS_WORKSHOP",
            "type": "MINION",
        },
        {
            "dbfId": 102418,
            "name": "Core Mage Common",
            "rarity": "COMMON",
            "cardClass": "MAGE",
            "set": "CORE",
            "type": "SPELL",
        },
        {
            "dbfId": 102419,
            "name": "Shop Rare",
            "rarity": "RARE",
            "cardClass": "MAGE",
            "set": "WHIZBANGS_WORKSHOP",
            "type": "MINION",
        },
        {
            "dbfId": 102420,
            "name": "Shop Epic",
            "rarity": "EPIC",
            "cardClass": "WARRIOR",
            "set": "WHIZBANGS_WORKSHOP",
            "type": "SPELL",
        },
        {
            "dbfId": 90749,
            "name": "E.T.C., Band Manager",
            "rarity": "LEGENDARY",
            "cardClass": "NEUTRAL",
            "set": "ETC",
            "type": "MINION",
        },
    ]


class ParserPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.cards_path = self.tmp_path / "cards.collectible.json"
        self.cards_path.write_text(json.dumps(_sample_catalog_payload()), encoding="utf-8")
        self.catalog = load_card_catalog(self.cards_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_catalog_pricing_and_hero_lookup(self) -> None:
        self.assertEqual(self.catalog.hero_classes_by_id["637"], "MAGE")
        self.assertEqual(self.catalog.hero_classes_by_id["7"], "WARRIOR")
        self.assertNotIn("637", self.catalog.cards_by_id)

        zilliax = self.catalog.cards_by_id["69566"]
        self.assertEqual(zilliax["dust_cost"], 1600)
        self.assertEqual(zilliax["cap"], 1)

        core_common = self.catalog.cards_by_id["102418"]
        self.assertEqual(core_common["dust_cost"], 0)
        self.assertEqual(core_common["cap"], 2)

        rare = self.catalog.cards_by_id["102419"]
        self.assertEqual(rare["dust_cost"], 100)
        self.assertEqual(rare["cap"], 2)

        epic = self.catalog.cards_by_id["102420"]
        self.assertEqual(epic["dust_cost"], 400)
        self.assertEqual(epic["cap"], 2)

    def test_build_instance_from_json_and_csv(self) -> None:
        mage_ds = encode_deckstring(
            DecodedDeck(
                format=DeckFormat.STANDARD,
                heroes=[637],
                cards={69566: 1, 102418: 2, 102419: 1},
            )
        )
        warrior_ds = encode_deckstring(
            DecodedDeck(
                format=DeckFormat.STANDARD,
                heroes=[7],
                cards={69566: 1, 102420: 2},
            )
        )

        decks_json = self.tmp_path / "decks.json"
        decks_json.write_text(
            json.dumps(
                [
                    {"name": "Rainbow Mage", "winrate": 0.542, "deckstring": mage_ds},
                    {"name": "Control Warrior", "winrate": 52.5, "deckstring": warrior_ds},
                ]
            ),
            encoding="utf-8",
        )
        raw_from_json = load_raw_decks(decks_json)
        instance = build_instance(
            raw_from_json,
            self.catalog,
            snapshot_date="2026-12-15",
            notes="Test snapshot",
            own_core_cards=True,
        )
        assert_valid_instance(instance)

        self.assertEqual(instance["decks"][0]["id"], "deck_01")
        self.assertEqual(instance["decks"][0]["card_class"], "MAGE")
        self.assertAlmostEqual(instance["decks"][1]["winrate"], 0.525)
        self.assertEqual(instance["decks"][1]["card_class"], "WARRIOR")
        self.assertEqual(instance["player"]["owned_cards"], {"102418": 2})

        decks_csv = self.tmp_path / "decks.csv"
        decks_csv.write_text(
            "id,name,winrate,deckstring\n"
            f"mage_1,Rainbow Mage,54.2%,{mage_ds}\n",
            encoding="utf-8",
        )
        raw_from_csv = load_raw_decks(decks_csv)
        self.assertEqual(len(raw_from_csv), 1)
        self.assertEqual(raw_from_csv[0].id, "mage_1")
        self.assertAlmostEqual(raw_from_csv[0].winrate, 0.542)

    def test_sideboards_skip_non_collectible_tokens(self) -> None:
        etc_ds = encode_deckstring(
            DecodedDeck(
                format=DeckFormat.STANDARD,
                heroes=[637],
                cards={90749: 1, 102418: 2},
                sideboards={
                    90749: {
                        102419: 1,  # collectible
                        888888: 1,  # simulated Zilliax/token module not in cards.collectible.json
                    }
                },
            )
        )
        decks_json = self.tmp_path / "sb.json"
        decks_json.write_text(
            json.dumps([{"name": "ETC Mage", "winrate": 0.51, "deckstring": etc_ds}]),
            encoding="utf-8",
        )
        raw = load_raw_decks(decks_json)
        instance = build_instance(raw, self.catalog, include_sideboards=True)
        assert_valid_instance(instance)
        self.assertIn("102419", instance["decks"][0]["cards"])
        self.assertNotIn("888888", instance["decks"][0]["cards"])

    def test_missing_main_card_raises_key_error(self) -> None:
        bad_ds = encode_deckstring(
            DecodedDeck(format=DeckFormat.STANDARD, heroes=[637], cards={999999: 1})
        )
        decks_json = self.tmp_path / "bad.json"
        decks_json.write_text(
            json.dumps([{"name": "Bad Deck", "winrate": 0.5, "deckstring": bad_ds}]),
            encoding="utf-8",
        )
        with self.assertRaises(KeyError):
            build_instance(
                load_raw_decks(decks_json),
                self.catalog,
                skip_unknown_cards=False,
            )

    def test_skip_non_collectible_tokens_by_default(self) -> None:
        ds = encode_deckstring(
            DecodedDeck(
                format=DeckFormat.STANDARD,
                heroes=[637],
                cards={69566: 1, 999999: 1},
            )
        )
        decks_json = self.tmp_path / "tokens.json"
        decks_json.write_text(
            json.dumps([{"name": "Token Deck", "winrate": 0.55, "deckstring": ds}]),
            encoding="utf-8",
        )
        instance = build_instance(load_raw_decks(decks_json), self.catalog)
        assert_valid_instance(instance)
        self.assertEqual(instance["decks"][0]["cards"], {"69566": 1})
        self.assertNotIn("999999", instance["cards"])

    def test_per_deck_matchups_parsing_and_normalization(self) -> None:
        mage_ds = encode_deckstring(
            DecodedDeck(format=DeckFormat.STANDARD, heroes=[637], cards={69566: 1, 102418: 2})
        )
        decks_json = self.tmp_path / "matchups.json"
        decks_json.write_text(
            json.dumps(
                [
                    {
                        "id": "deck_01",
                        "name": "Rainbow Mage",
                        "winrate": 54.2,
                        "deckstring": mage_ds,
                        "matchups": {
                            "MAGE": 50.0,
                            "WARRIOR": 56.6,
                            "PRIEST": "44.5%",
                        },
                    }
                ]
            ),
            encoding="utf-8",
        )
        instance = build_instance(load_raw_decks(decks_json), self.catalog, mode="standard")
        assert_valid_instance(instance)
        self.assertIsNotNone(instance["matchups"])
        self.assertAlmostEqual(instance["matchups"]["deck_01"]["MAGE"], 0.50)
        self.assertAlmostEqual(instance["matchups"]["deck_01"]["WARRIOR"], 0.566)
        self.assertAlmostEqual(instance["matchups"]["deck_01"]["PRIEST"], 0.445)

        instance["player"]["mode"] = "conquest"
        instance["player"]["conquest_lambda"] = 1.0
        assert_valid_instance(instance)

    def test_cli_end_to_end_and_validator(self) -> None:
        mage_ds = encode_deckstring(
            DecodedDeck(format=DeckFormat.STANDARD, heroes=[637], cards={69566: 1, 102418: 2})
        )
        decks_json = self.tmp_path / "decks.json"
        decks_json.write_text(
            json.dumps([{"name": "Rainbow Mage", "winrate": 0.542, "deckstring": mage_ds}]),
            encoding="utf-8",
        )
        out_path = self.tmp_path / "out" / "meta_snapshot.json"

        rc = main(
            [
                "--decks",
                str(decks_json),
                "--cards",
                str(self.cards_path),
                "--output",
                str(out_path),
                "--date",
                "2026-12-15",
                "--budget",
                "4000",
                "--max-decks",
                "none",
                "--own-core",
            ]
        )
        self.assertEqual(rc, 0)
        loaded = load_instance(out_path)
        assert_valid_instance(loaded)
        self.assertIsNone(loaded["player"]["max_decks"])
        self.assertEqual(loaded["player"]["budget"], 4000)

        # Mutate to verify validate_instance catches contract violations.
        loaded["decks"][0]["winrate"] = 54.2
        errors = validate_instance(loaded)
        self.assertTrue(any("winrate" in err for err in errors))


if __name__ == "__main__":
    unittest.main()

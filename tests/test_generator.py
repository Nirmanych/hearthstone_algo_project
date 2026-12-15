"""Unit tests for src/data/generator.py."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.core.schema import assert_valid_instance, load_instance
from src.data.generator import generate_instance, main


class GeneratorTests(unittest.TestCase):
    def test_valid_across_all_profiles(self) -> None:
        owned_counts: dict[str, int] = {}
        for profile in ("beginner", "mid", "veteran"):
            inst = generate_instance(
                num_decks=20,
                num_cards=220,
                num_classes=6,
                deck_size=30,
                budget=6400,
                max_decks=3,
                profile=profile,
                seed=123,
            )
            assert_valid_instance(inst)
            self.assertEqual(len(inst["cards"]), 220)
            self.assertEqual(len(inst["decks"]), 20)
            self.assertTrue(inst["meta"]["is_synthetic"])
            owned_counts[profile] = sum(inst["player"]["owned_cards"].values())

        self.assertLess(owned_counts["beginner"], owned_counts["mid"])
        self.assertLess(owned_counts["mid"], owned_counts["veteran"])

    def test_determinism_by_seed(self) -> None:
        a = generate_instance(seed=777, num_decks=12, num_cards=150)
        b = generate_instance(seed=777, num_decks=12, num_cards=150)
        c = generate_instance(seed=778, num_decks=12, num_cards=150)
        self.assertEqual(a, b)
        self.assertNotEqual(a["decks"], c["decks"])

    def test_deck_validity_and_sukp_overlap(self) -> None:
        inst = generate_instance(
            num_decks=25,
            num_cards=250,
            num_classes=11,
            deck_size=30,
            seed=42,
        )
        cards = inst["cards"]
        for deck in inst["decks"]:
            self.assertEqual(sum(deck["cards"].values()), 30)
            self.assertGreaterEqual(deck["winrate"], 0.42)
            self.assertLessEqual(deck["winrate"], 0.58)
            for cid, cnt in deck["cards"].items():
                card = cards[cid]
                self.assertIn(card["card_class"], ("NEUTRAL", deck["card_class"]))
                self.assertGreaterEqual(cnt, 1)
                self.assertLessEqual(cnt, card["cap"])

        freq = Counter(cid for d in inst["decks"] for cid in d["cards"])
        shared_cards = [cid for cid, n in freq.items() if n >= 2]
        self.assertGreaterEqual(len(shared_cards), 20)

    def test_conquest_matchups(self) -> None:
        inst = generate_instance(
            num_decks=15,
            num_cards=200,
            num_classes=5,
            seed=99,
            with_matchups=True,
            num_opponent_archetypes=8,
            conquest_lambda=0.25,
        )
        assert_valid_instance(inst)
        self.assertEqual(inst["player"]["mode"], "conquest")
        self.assertIsNotNone(inst["matchups"])
        for deck in inst["decks"]:
            row = inst["matchups"][deck["id"]]
            self.assertEqual(len(row), 8)
            for val in row.values():
                self.assertGreaterEqual(val, 0.25)
                self.assertLessEqual(val, 0.75)
            mean_val = sum(row.values()) / len(row)
            self.assertAlmostEqual(mean_val, deck["winrate"], delta=0.05)

    def test_cli_generates_valid_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "syn.json"
            rc = main(
                [
                    "--num-decks",
                    "10",
                    "--num-cards",
                    "160",
                    "--num-classes",
                    "4",
                    "--profile",
                    "mid",
                    "--seed",
                    "7",
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            loaded = load_instance(out_path)
            assert_valid_instance(loaded)
            self.assertEqual(len(loaded["decks"]), 10)
            self.assertEqual(len(loaded["cards"]), 160)


if __name__ == "__main__":
    unittest.main()

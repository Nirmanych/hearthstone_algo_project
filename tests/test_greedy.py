"""Unit tests for src/solvers/greedy.py."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

from src.core.schema import load_instance
from src.core.validator import assert_valid_solution
from src.data.generator import generate_instance
from src.solvers.greedy import solve


def _make_pdf_sharing_instance() -> dict:
    """Classic SUKP example from the project PDF (budget=3200, B+C share Legendary X)."""
    return {
        "meta": {
            "source": "pdf_example",
            "date": "2026-12-16",
            "is_synthetic": True,
            "seed": None,
            "notes": "",
        },
        "cards": {
            "1": {
                "name": "Legendary A1",
                "rarity": "LEGENDARY",
                "card_class": "MAGE",
                "set": "SYNTHETIC",
                "dust_cost": 1600,
                "cap": 1,
            },
            "2": {
                "name": "Epic A2",
                "rarity": "EPIC",
                "card_class": "MAGE",
                "set": "SYNTHETIC",
                "dust_cost": 400,
                "cap": 2,
            },
            "3": {
                "name": "Shared Legendary X",
                "rarity": "LEGENDARY",
                "card_class": "NEUTRAL",
                "set": "SYNTHETIC",
                "dust_cost": 1600,
                "cap": 1,
            },
            "4": {
                "name": "Epic B",
                "rarity": "EPIC",
                "card_class": "PALADIN",
                "set": "SYNTHETIC",
                "dust_cost": 400,
                "cap": 2,
            },
            "5": {
                "name": "Rare C",
                "rarity": "RARE",
                "card_class": "WARRIOR",
                "set": "SYNTHETIC",
                "dust_cost": 100,
                "cap": 2,
            },
            "6": {
                "name": "Epic C",
                "rarity": "EPIC",
                "card_class": "WARRIOR",
                "set": "SYNTHETIC",
                "dust_cost": 400,
                "cap": 2,
            },
        },
        "decks": [
            {
                "id": "deck_A",
                "name": "Deck A",
                "card_class": "MAGE",
                "winrate": 0.55,
                "deckstring": "DSA",
                "cards": {"1": 1, "2": 2},  # 1600 + 800 = 2400
            },
            {
                "id": "deck_B",
                "name": "Deck B",
                "card_class": "PALADIN",
                "winrate": 0.54,
                "deckstring": "DSB",
                "cards": {"3": 1, "4": 1},  # 1600 + 400 = 2000
            },
            {
                "id": "deck_C",
                "name": "Deck C",
                "card_class": "WARRIOR",
                "winrate": 0.53,
                "deckstring": "DSC",
                "cards": {"3": 1, "5": 2, "6": 1},  # 1600 + 200 + 400 = 2200
            },
        ],
        "player": {
            "profile": "beginner",
            "budget": 3200,
            "max_decks": 3,
            "owned_cards": {},
            "mode": "standard",
            "conquest_lambda": 0.0,
        },
        "matchups": None,
    }


class GreedySolverTests(unittest.TestCase):
    def test_pdf_sharing_example(self) -> None:
        inst = _make_pdf_sharing_instance()
        snapshot = copy.deepcopy(inst)

        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(inst, snapshot)
        self.assertEqual(sol["solver"], "greedy")
        self.assertEqual(sol["status"], "feasible")
        self.assertIsNone(sol["upper_bound"])
        self.assertEqual(sol["selected_decks"], ["deck_B", "deck_C"])
        self.assertEqual(sol["total_dust"], 2600)
        self.assertAlmostEqual(sol["total_winrate"], 1.07)
        self.assertEqual(sol["extra"]["dust_saved_by_sharing"], 1600)

    def test_real_meta_snapshot_across_budgets(self) -> None:
        meta_path = Path("data/processed/meta_snapshot.json")
        base = load_instance(meta_path)

        for budget in (0, 3200, 6000, 12000, 20000):
            inst = copy.deepcopy(base)
            inst["player"]["budget"] = budget
            snapshot = copy.deepcopy(inst)

            sol = solve(inst)
            assert_valid_solution(inst, sol)
            self.assertEqual(inst, snapshot)

            if budget < 3540:
                self.assertEqual(sol["selected_decks"], [])
                self.assertEqual(sol["total_dust"], 0)
            else:
                self.assertGreaterEqual(len(sol["selected_decks"]), 1)

    def test_synthetic_profiles(self) -> None:
        for profile in ("beginner", "mid", "veteran"):
            inst = generate_instance(
                num_decks=20,
                num_cards=220,
                num_classes=6,
                budget=8000,
                max_decks=4,
                profile=profile,
                seed=101,
            )
            snapshot = copy.deepcopy(inst)
            sol = solve(inst)
            assert_valid_solution(inst, sol)
            self.assertEqual(inst, snapshot)

    def test_conquest_infeasible_returns_valid_infeasible(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["mode"] = "conquest"
        inst["player"]["max_decks"] = 3
        inst["player"]["budget"] = 3200  # Can afford at most 2 decks, not 3

        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "infeasible")
        self.assertEqual(sol["selected_decks"], [])
        self.assertEqual(sol["total_dust"], 0)

    def test_free_already_owned_deck_priority(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["owned_cards"] = {"3": 1, "4": 1}  # deck_B is now 0 dust
        inst["player"]["budget"] = 0
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["selected_decks"], ["deck_B"])
        self.assertEqual(sol["total_dust"], 0)


if __name__ == "__main__":
    unittest.main()

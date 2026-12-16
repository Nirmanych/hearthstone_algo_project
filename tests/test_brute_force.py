"""Unit tests for src/solvers/brute_force.py."""

from __future__ import annotations

import copy
import unittest

from src.core.validator import assert_valid_solution
from src.data.generator import generate_instance
from src.solvers.brute_force import solve
from src.solvers.greedy import solve as greedy_solve
from tests.test_greedy import _make_pdf_sharing_instance


class BruteForceSolverTests(unittest.TestCase):
    def test_pdf_sharing_example(self) -> None:
        inst = _make_pdf_sharing_instance()
        sol = solve(inst)
        assert_valid_solution(inst, sol)

        self.assertEqual(sol["status"], "optimal")
        self.assertEqual(sol["selected_decks"], ["deck_B", "deck_C"])
        self.assertEqual(sol["total_dust"], 2600)
        self.assertAlmostEqual(sol["total_winrate"], 1.07)
        self.assertAlmostEqual(sol["upper_bound"], 1.07)

    def test_not_worse_than_greedy(self) -> None:
        for seed in range(20):
            with self.subTest(seed=seed):
                inst = generate_instance(
                    num_decks=10,
                    num_cards=150,
                    budget=6400,
                    max_decks=3,
                    profile="mid",
                    seed=seed,
                )
                bf = solve(inst)
                gr = greedy_solve(inst)

                assert_valid_solution(inst, bf)
                self.assertGreaterEqual(bf["total_winrate"], gr["total_winrate"] - 1e-9)

    def test_zero_budget(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["budget"] = 0
        sol = solve(inst)
        assert_valid_solution(inst, sol)

        self.assertEqual(sol["selected_decks"], [])
        self.assertEqual(sol["total_dust"], 0)
        self.assertEqual(sol["crafted_cards"], {})
        self.assertEqual(sol["status"], "optimal")

    def test_single_deck_limit(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["max_decks"] = 1
        sol = solve(inst)
        assert_valid_solution(inst, sol)

        self.assertEqual(sol["selected_decks"], ["deck_A"])
        self.assertEqual(sol["total_dust"], 2400)

    def test_does_not_mutate_instance(self) -> None:
        inst = _make_pdf_sharing_instance()
        snapshot = copy.deepcopy(inst)
        solve(inst)
        self.assertEqual(inst, snapshot)


if __name__ == "__main__":
    unittest.main()

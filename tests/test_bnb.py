"""Unit tests for src/solvers/bnb.py."""

from __future__ import annotations

import copy
import unittest

from src.core.validator import assert_valid_solution
from src.data.generator import generate_instance
from src.solvers.bnb import solve
from src.solvers.brute_force import solve as bf_solve
from tests.test_greedy import _make_pdf_sharing_instance


class BnBSolverTests(unittest.TestCase):
    def test_pdf_sharing_example(self) -> None:
        inst = _make_pdf_sharing_instance()
        sol = solve(inst)
        assert_valid_solution(inst, sol)

        self.assertEqual(sol["status"], "optimal")
        self.assertEqual(sol["selected_decks"], ["deck_B", "deck_C"])
        self.assertEqual(sol["total_dust"], 2600)
        self.assertAlmostEqual(sol["total_winrate"], 1.07)
        self.assertAlmostEqual(sol["upper_bound"], 1.07)

    def test_matches_brute_force(self) -> None:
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
                bnb = solve(inst)
                bf = bf_solve(inst)

                assert_valid_solution(inst, bnb)
                self.assertAlmostEqual(bnb["total_winrate"], bf["total_winrate"])
                self.assertEqual(bnb["total_dust"], bf["total_dust"])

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

    def test_conquest_and_unique_classes_match_milp(self) -> None:
        from src.solvers.milp import solve as milp_solve
        from tests.test_milp import _make_conquest_instance

        for lam in (0.0, 1.0, 5.0):
            with self.subTest(conquest_lambda=lam):
                inst = _make_conquest_instance(lam)
                bnb = solve(inst)
                exact = milp_solve(inst)
                assert_valid_solution(inst, bnb)
                self.assertEqual(bnb["status"], "optimal")
                self.assertAlmostEqual(
                    bnb["extra"]["objective"], exact["extra"]["objective"], places=9
                )

        inst_uniq = _make_pdf_sharing_instance()
        inst_uniq["player"]["unique_classes"] = True
        inst_uniq["decks"][1]["card_class"] = inst_uniq["decks"][2]["card_class"]
        bnb_uniq = solve(inst_uniq)
        exact_uniq = milp_solve(inst_uniq)
        assert_valid_solution(inst_uniq, bnb_uniq)
        self.assertAlmostEqual(bnb_uniq["total_winrate"], exact_uniq["total_winrate"], places=9)

        inst_inf = _make_pdf_sharing_instance()
        inst_inf["player"]["mode"] = "conquest"
        inst_inf["player"]["max_decks"] = 3
        inst_inf["player"]["budget"] = 3200
        bnb_inf = solve(inst_inf)
        assert_valid_solution(inst_inf, bnb_inf)
        self.assertEqual(bnb_inf["status"], "infeasible")


if __name__ == "__main__":
    unittest.main()

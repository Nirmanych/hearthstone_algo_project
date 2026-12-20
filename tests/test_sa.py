"""Unit tests for src/solvers/sa.py."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

from src.core.schema import load_instance
from src.core.validator import assert_valid_solution
from src.solvers.milp import objective_value
from src.solvers.milp import solve as milp_solve
from src.solvers.sa import solve
from tests.test_greedy import _make_pdf_sharing_instance

META_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "meta_snapshot.json"


class SimulatedAnnealingSolverTests(unittest.TestCase):
    def test_pdf_sharing_example(self) -> None:
        inst = _make_pdf_sharing_instance()
        sol = solve(inst, seed=42)
        assert_valid_solution(inst, sol)

        self.assertEqual(sol["solver"], "sa")
        self.assertEqual(sol["status"], "feasible")
        self.assertIsNone(sol["upper_bound"])
        self.assertEqual(sol["selected_decks"], ["deck_B", "deck_C"])
        self.assertEqual(sol["total_dust"], 2600)
        self.assertAlmostEqual(sol["total_winrate"], 1.07)
        self.assertEqual(sol["extra"]["dust_saved_by_sharing"], 1600)

    def test_seed_determinism_and_non_mutation(self) -> None:
        base = load_instance(META_PATH)
        inst = copy.deepcopy(base)
        inst["player"]["budget"] = 10000
        snapshot = copy.deepcopy(inst)

        sol_a = solve(inst, seed=7)
        sol_b = solve(inst, seed=7)
        assert_valid_solution(inst, sol_a)
        assert_valid_solution(inst, sol_b)

        self.assertEqual(inst, snapshot)
        self.assertEqual(sol_a["selected_decks"], sol_b["selected_decks"])
        self.assertAlmostEqual(sol_a["total_winrate"], sol_b["total_winrate"], places=12)
        self.assertEqual(sol_a["total_dust"], sol_b["total_dust"])

    def test_edge_cases_zero_budget_and_unlimited_decks(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["budget"] = 0
        sol_zero = solve(inst, seed=1)
        assert_valid_solution(inst, sol_zero)
        self.assertEqual(sol_zero["selected_decks"], [])
        self.assertEqual(sol_zero["total_dust"], 0)

        inst_unlim = _make_pdf_sharing_instance()
        inst_unlim["player"]["max_decks"] = None
        sol_unlim = solve(inst_unlim, seed=1)
        assert_valid_solution(inst_unlim, sol_unlim)
        self.assertGreaterEqual(len(sol_unlim["selected_decks"]), 1)

    def test_time_limit_zero_returns_timeout(self) -> None:
        inst = _make_pdf_sharing_instance()
        sol = solve(inst, time_limit=0.0, seed=1)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "timeout")
        self.assertEqual(sol["selected_decks"], [])

    def test_real_meta_snapshot_standard_and_conquest(self) -> None:
        base = load_instance(META_PATH)

        # Standard mode
        inst_std = copy.deepcopy(base)
        inst_std["player"]["budget"] = 10000
        sol_std = solve(inst_std, seed=13)
        assert_valid_solution(inst_std, sol_std)
        self.assertGreaterEqual(len(sol_std["selected_decks"]), 1)

        # Conquest mode with unique_classes
        inst_conq = copy.deepcopy(base)
        inst_conq["player"]["budget"] = 10000
        inst_conq["player"]["mode"] = "conquest"
        inst_conq["player"]["conquest_lambda"] = 1.0
        inst_conq["player"]["unique_classes"] = True
        sol_conq = solve(inst_conq, seed=13)
        assert_valid_solution(inst_conq, sol_conq)
        self.assertEqual(len(sol_conq["selected_decks"]), 3)

        classes = {
            d["card_class"]
            for d in inst_conq["decks"]
            if d["id"] in sol_conq["selected_decks"]
        }
        self.assertEqual(len(classes), 3)
        self.assertIn("worst_matchup", sol_conq["extra"])
        self.assertAlmostEqual(
            sol_conq["extra"]["objective"],
            objective_value(inst_conq, sol_conq["selected_decks"]),
            places=9,
        )

        # Sanity check: SA should be reasonably close to MILP optimum.
        exact = milp_solve(inst_conq)
        self.assertLessEqual(
            sol_conq["extra"]["objective"], exact["extra"]["objective"] + 1e-9
        )

    def test_conquest_infeasible(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["mode"] = "conquest"
        inst["player"]["max_decks"] = 3
        inst["player"]["budget"] = 3200
        sol = solve(inst, seed=5)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "infeasible")
        self.assertEqual(sol["selected_decks"], [])


if __name__ == "__main__":
    unittest.main()

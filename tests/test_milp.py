"""Unit tests for src/solvers/milp.py."""

from __future__ import annotations

import copy
import itertools
import unittest
from pathlib import Path
from typing import Any

from src.core.schema import assert_valid_instance, load_instance
from src.core.validator import assert_valid_solution, minimal_crafted_cards
from src.data.generator import generate_instance
from src.solvers.brute_force import solve as brute_force_solve
from src.solvers.greedy import solve as greedy_solve
from src.solvers.milp import build_model, missing_dust, objective_value, solve, solve_milp
from tests.test_greedy import _make_pdf_sharing_instance

META_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "meta_snapshot.json"


def _make_conquest_instance(conquest_lambda: float) -> dict[str, Any]:
    """Four free decks, K = 2, two opponent archetypes.

    D1 and D2 have the best winrates but both lose to archetype "opp_b";
    D3 and D4 are weaker on average but safe against both archetypes.
    Best lineup: lambda = 0 -> D1 + D2, lambda = 1 -> D1 + D3, lambda = 5 -> D3 + D4.
    """
    rows = {
        "D1": (0.60, 0.70, 0.30),
        "D2": (0.58, 0.68, 0.32),
        "D3": (0.52, 0.50, 0.55),
        "D4": (0.50, 0.48, 0.56),
    }
    return {
        "meta": {
            "source": "unit_test",
            "date": "2026-12-16",
            "is_synthetic": True,
            "seed": None,
            "notes": "",
        },
        "cards": {
            "1": {
                "name": "Free Core Card",
                "rarity": "FREE",
                "card_class": "NEUTRAL",
                "set": "CORE",
                "dust_cost": 0,
                "cap": 2,
            }
        },
        "decks": [
            {
                "id": did,
                "name": f"Deck {did}",
                "card_class": "NEUTRAL",
                "winrate": wr,
                "deckstring": f"DS_{did}",
                "cards": {"1": 2},
            }
            for did, (wr, _a, _b) in rows.items()
        ],
        "player": {
            "profile": "beginner",
            "budget": 0,
            "max_decks": 2,
            "owned_cards": {},
            "mode": "conquest",
            "conquest_lambda": conquest_lambda,
        },
        "matchups": {did: {"opp_a": a, "opp_b": b} for did, (_wr, a, b) in rows.items()},
    }


def best_lineup_by_enumeration(instance: dict[str, Any]) -> tuple[float, tuple[str, ...]] | None:
    """Exhaustive Conquest reference: best objective over all K-deck lineups."""
    cards = instance["cards"]
    budget = instance["player"]["budget"]
    k = instance["player"]["max_decks"]
    best: tuple[float, tuple[str, ...]] | None = None
    for lineup in itertools.combinations([deck["id"] for deck in instance["decks"]], k):
        crafted = minimal_crafted_cards(instance, lineup)
        if sum(cards[cid]["dust_cost"] * n for cid, n in crafted.items()) > budget:
            continue
        value = objective_value(instance, lineup)
        if best is None or value > best[0] + 1e-12:
            best = (value, lineup)
    return best


class MilpModelTests(unittest.TestCase):
    def test_copy_level_model_of_pdf_example(self) -> None:
        inst = _make_pdf_sharing_instance()
        model = build_model(inst)

        self.assertEqual(model.deck_ids, ("deck_A", "deck_B", "deck_C"))
        # One unit per missing copy: 1x L1, 2x E2, 1x X, 1x E4, 2x R5, 1x E6.
        self.assertEqual(len(model.units), 8)
        self.assertEqual(model.num_variables, 3 + 8)
        # 9 coverage rows + budget + "at most K decks".
        self.assertEqual(model.num_constraints, 11)
        self.assertEqual(model.b_ub[model.budget_row], 3200.0)
        self.assertIsNone(model.z_index)

    def test_counts_formulation_has_one_variable_per_card(self) -> None:
        model = build_model(_make_pdf_sharing_instance(), formulation="counts")
        self.assertEqual(len(model.units), 6)
        # One row per (deck, missing card) pair: A has 2, B has 2, C has 3.
        self.assertEqual(model.num_constraints, 7 + 2)

    def test_unknown_formulation_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_model(_make_pdf_sharing_instance(), formulation="magic")

    def test_unaffordable_decks_are_pruned(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["budget"] = 2100  # A costs 2400 and C 2200 even alone
        model = build_model(inst)
        self.assertEqual(model.deck_ids, ("deck_B",))
        self.assertEqual(set(model.pruned_deck_ids), {"deck_A", "deck_C"})

        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["selected_decks"], ["deck_B"])
        self.assertEqual(sol["extra"]["decks_pruned"], 2)

    def test_free_cards_get_no_crafting_variable(self) -> None:
        meta = load_instance(META_PATH)
        meta["player"]["budget"] = 20000
        model = build_model(meta)
        self.assertTrue(model.units)
        for cid, _level in model.units:
            self.assertGreater(meta["cards"][cid]["dust_cost"], 0)

    def test_conquest_model_has_z_only_when_lambda_is_positive(self) -> None:
        with_z = build_model(_make_conquest_instance(1.0))
        self.assertIsNotNone(with_z.z_index)
        self.assertEqual(with_z.archetypes, ("opp_a", "opp_b"))
        self.assertTrue(with_z.cardinality_is_equality)

        without_z = build_model(_make_conquest_instance(0.0))
        self.assertIsNone(without_z.z_index)


class MilpSolverTests(unittest.TestCase):
    def test_pdf_sharing_example(self) -> None:
        inst = _make_pdf_sharing_instance()
        snapshot = copy.deepcopy(inst)

        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(inst, snapshot)

        self.assertEqual(sol["solver"], "milp")
        self.assertEqual(sol["status"], "optimal")
        self.assertEqual(sol["selected_decks"], ["deck_B", "deck_C"])
        self.assertEqual(sol["crafted_cards"], {"3": 1, "4": 1, "5": 2, "6": 1})
        self.assertEqual(sol["total_dust"], 2600)
        self.assertAlmostEqual(sol["total_winrate"], 1.07)
        self.assertAlmostEqual(sol["upper_bound"], 1.07)
        self.assertEqual(sol["extra"]["dust_saved_by_sharing"], 1600)

    def test_zero_budget_selects_nothing(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["budget"] = 0
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "optimal")
        self.assertEqual(sol["selected_decks"], [])
        self.assertEqual(sol["crafted_cards"], {})
        self.assertEqual(sol["total_dust"], 0)

    def test_single_deck_limit(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["max_decks"] = 1
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["selected_decks"], ["deck_A"])
        self.assertEqual(sol["total_dust"], 2400)

    def test_owned_deck_costs_nothing(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["owned_cards"] = {"3": 1, "4": 1}  # deck_B is complete
        inst["player"]["budget"] = 0
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["selected_decks"], ["deck_B"])
        self.assertEqual(sol["total_dust"], 0)

    def test_unlimited_deck_count(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["max_decks"] = None
        inst["player"]["budget"] = 10000
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["selected_decks"], ["deck_A", "deck_B", "deck_C"])
        self.assertEqual(sol["total_dust"], 5000)

    def test_matches_brute_force_on_synthetic_instances(self) -> None:
        for seed in range(12):
            for profile in ("beginner", "mid", "veteran"):
                with self.subTest(seed=seed, profile=profile):
                    inst = generate_instance(
                        num_decks=10,
                        num_cards=140,
                        num_classes=5,
                        budget=(2500, 5000, 8000, 12000)[seed % 4],
                        max_decks=(None, 1, 2, 3, 4)[seed % 5],
                        profile=profile,
                        seed=seed,
                    )
                    snapshot = copy.deepcopy(inst)
                    milp_sol = solve(inst)
                    bf_sol = brute_force_solve(inst)
                    greedy_sol = greedy_solve(inst)

                    assert_valid_solution(inst, milp_sol)
                    self.assertEqual(inst, snapshot)
                    self.assertEqual(milp_sol["status"], "optimal")
                    self.assertAlmostEqual(milp_sol["total_winrate"], bf_sol["total_winrate"], places=9)
                    self.assertGreaterEqual(milp_sol["total_winrate"], greedy_sol["total_winrate"] - 1e-9)

    def test_both_formulations_and_pruning_give_the_same_optimum(self) -> None:
        for seed in range(6):
            inst = generate_instance(
                num_decks=14, num_cards=160, num_classes=5, budget=7000,
                max_decks=3, profile="mid", seed=seed,
            )
            reference = solve(inst)["total_winrate"]
            for formulation in ("copies", "counts"):
                for prune in (True, False):
                    with self.subTest(seed=seed, formulation=formulation, prune=prune):
                        sol = solve_milp(inst, formulation=formulation, prune=prune)
                        assert_valid_solution(inst, sol)
                        self.assertAlmostEqual(sol["total_winrate"], reference, places=9)

    def test_real_meta_snapshot_matches_brute_force(self) -> None:
        base = load_instance(META_PATH)
        min_deck_cost = min(
            missing_dust(d, base["cards"], base["player"]["owned_cards"]) for d in base["decks"]
        )
        for budget in (0, 3200, 5000, 10000, 15000, 20000):
            with self.subTest(budget=budget):
                inst = copy.deepcopy(base)
                inst["player"]["budget"] = budget
                snapshot = copy.deepcopy(inst)

                sol = solve(inst)
                assert_valid_solution(inst, sol)
                self.assertEqual(inst, snapshot)
                self.assertEqual(sol["status"], "optimal")
                self.assertAlmostEqual(
                    sol["total_winrate"], brute_force_solve(inst)["total_winrate"], places=9
                )
                if budget < min_deck_cost:
                    self.assertEqual(sol["selected_decks"], [])
                else:
                    self.assertGreaterEqual(len(sol["selected_decks"]), 1)

    def test_time_limit_zero_returns_valid_timeout(self) -> None:
        inst = _make_pdf_sharing_instance()
        sol = solve(inst, time_limit=0.0)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "timeout")
        self.assertEqual(sol["selected_decks"], [])

    def test_seed_does_not_change_the_answer(self) -> None:
        inst = generate_instance(num_decks=12, num_cards=150, budget=6000, seed=3)
        a = solve(inst, seed=1)
        b = solve(inst, seed=999)
        self.assertEqual(a["selected_decks"], b["selected_decks"])


class MilpConquestTests(unittest.TestCase):
    def test_lambda_trades_winrate_for_the_worst_matchup(self) -> None:
        expected = {
            0.0: (["D1", "D2"], 0.31),
            1.0: (["D1", "D3"], 0.425),
            5.0: (["D3", "D4"], 0.49),
        }
        for lam, (lineup, worst) in expected.items():
            with self.subTest(conquest_lambda=lam):
                inst = _make_conquest_instance(lam)
                assert_valid_instance(inst)
                sol = solve(inst)
                assert_valid_solution(inst, sol)
                self.assertEqual(sol["status"], "optimal")
                self.assertEqual(sol["selected_decks"], lineup)
                self.assertAlmostEqual(sol["extra"]["worst_matchup"], worst)
                self.assertAlmostEqual(
                    sol["extra"]["objective"], sol["total_winrate"] + lam * worst
                )
                self.assertGreaterEqual(sol["upper_bound"], sol["extra"]["objective"] - 1e-9)

    def test_matches_exhaustive_search(self) -> None:
        for seed in range(10):
            for lam in (0.0, 0.5, 3.0):
                with self.subTest(seed=seed, conquest_lambda=lam):
                    inst = generate_instance(
                        num_decks=10,
                        num_cards=140,
                        num_classes=5,
                        budget=(5000, 9000, 15000)[seed % 3],
                        max_decks=(2, 3)[seed % 2],
                        profile=("mid", "veteran")[seed % 2],
                        seed=seed,
                        with_matchups=True,
                        conquest_lambda=lam,
                        num_opponent_archetypes=5,
                    )
                    sol = solve(inst)
                    assert_valid_solution(inst, sol)
                    best = best_lineup_by_enumeration(inst)
                    if best is None:
                        self.assertEqual(sol["status"], "infeasible")
                        continue
                    self.assertEqual(sol["status"], "optimal")
                    self.assertEqual(len(sol["selected_decks"]), inst["player"]["max_decks"])
                    self.assertAlmostEqual(sol["extra"]["objective"], best[0], places=7)

    def test_exactly_k_decks_or_infeasible(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["mode"] = "conquest"
        inst["player"]["max_decks"] = 3
        inst["player"]["budget"] = 3200  # two decks fit, three do not
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "infeasible")
        self.assertEqual(sol["selected_decks"], [])

        inst["player"]["max_decks"] = 2
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["selected_decks"], ["deck_B", "deck_C"])

    def test_conquest_without_matchups_only_fixes_the_deck_count(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["mode"] = "conquest"
        inst["player"]["max_decks"] = 1
        inst["player"]["conquest_lambda"] = 2.0
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["selected_decks"], ["deck_A"])
        self.assertIsNone(sol["extra"]["worst_matchup"])

    def test_negative_lambda_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            solve(_make_conquest_instance(-1.0))

    def test_real_meta_snapshot_conquest_unique_classes(self) -> None:
        inst = load_instance(META_PATH)
        inst["player"]["budget"] = 10000
        inst["player"]["mode"] = "conquest"
        inst["player"]["conquest_lambda"] = 1.0
        inst["player"]["unique_classes"] = True
        assert_valid_instance(inst)

        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "optimal")
        self.assertEqual(len(sol["selected_decks"]), 3)
        classes = {d["card_class"] for d in inst["decks"] if d["id"] in sol["selected_decks"]}
        self.assertEqual(len(classes), 3)
        self.assertAlmostEqual(
            sol["extra"]["objective"],
            objective_value(inst, sol["selected_decks"]),
            places=9,
        )


if __name__ == "__main__":
    unittest.main()

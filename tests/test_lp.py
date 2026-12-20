"""Unit tests for src/solvers/lp.py."""

from __future__ import annotations

import copy
import random
import unittest
from pathlib import Path
from typing import Any

from src.core.schema import assert_valid_instance, load_instance
from src.core.validator import assert_valid_solution, minimal_crafted_cards
from src.data.generator import generate_instance
from src.solvers.lp import round_relaxation, solve, solve_relaxation
from src.solvers.milp import build_model, missing_dust
from src.solvers.milp import solve as milp_solve
from tests.test_greedy import _make_pdf_sharing_instance
from tests.test_milp import _make_conquest_instance

META_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "meta_snapshot.json"


def _make_shared_copy_instance() -> dict[str, Any]:
    """Deck P needs 2 copies of an epic, deck Q needs 1 copy of it plus a rare.

    Budget 850: P alone (800) or Q alone (500) fit, both together (900) do not.
    The copy-level LP pays for both epic copies and takes 850/900 of the pair:
    1.1 * 850 / 900 = 1.0389. The per-card ("counts") LP lets half of P ride on
    Q's single copy (y >= 2 x_P with x_P = 1/2 costs no more than y >= x_Q) and
    reaches 1.0625. The integer optimum is P alone, 0.6.
    """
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
                "name": "Shared Epic",
                "rarity": "EPIC",
                "card_class": "NEUTRAL",
                "set": "SYNTHETIC",
                "dust_cost": 400,
                "cap": 2,
            },
            "2": {
                "name": "Rare",
                "rarity": "RARE",
                "card_class": "NEUTRAL",
                "set": "SYNTHETIC",
                "dust_cost": 100,
                "cap": 2,
            },
        },
        "decks": [
            {
                "id": "P",
                "name": "Deck P",
                "card_class": "MAGE",
                "winrate": 0.6,
                "deckstring": "DSP",
                "cards": {"1": 2},
            },
            {
                "id": "Q",
                "name": "Deck Q",
                "card_class": "MAGE",
                "winrate": 0.5,
                "deckstring": "DSQ",
                "cards": {"1": 1, "2": 1},
            },
        ],
        "player": {
            "profile": "beginner",
            "budget": 850,
            "max_decks": None,
            "owned_cards": {},
            "mode": "standard",
            "conquest_lambda": 0.0,
        },
        "matchups": None,
    }


def _synthetic(seed: int, **overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "num_decks": 12,
        "num_cards": 150,
        "num_classes": 5,
        "budget": (3000, 6000, 10000, 15000)[seed % 4],
        "max_decks": (None, 2, 3, 5)[seed % 4],
        "profile": ("beginner", "mid", "veteran")[seed % 3],
        "seed": seed,
    }
    params.update(overrides)
    return generate_instance(**params)


class LpRelaxationTests(unittest.TestCase):
    def test_pdf_example_bound_and_shadow_price(self) -> None:
        relax = solve_relaxation(_make_pdf_sharing_instance())
        self.assertEqual(relax.status, "optimal")
        # B + C fully (2600 dust), then the last 600 dust buy a quarter of A.
        self.assertAlmostEqual(relax.bound, 1.07 + 0.25 * 0.55)
        self.assertAlmostEqual(relax.deck_values["deck_A"], 0.25)
        self.assertAlmostEqual(relax.deck_values["deck_B"], 1.0)
        self.assertAlmostEqual(relax.deck_values["deck_C"], 1.0)
        # One more dust buys 1/2400 of deck A, worth 0.55 / 2400 winrate.
        self.assertAlmostEqual(relax.shadow_price_dust, 0.55 / 2400)

    def test_shadow_price_matches_finite_difference(self) -> None:
        inst = _make_pdf_sharing_instance()
        base = solve_relaxation(inst)
        inst["player"]["budget"] += 100
        richer = solve_relaxation(inst)
        self.assertAlmostEqual((richer.bound - base.bound) / 100, base.shadow_price_dust)

    def test_shadow_price_is_a_supergradient_of_the_lp_value(self) -> None:
        # Without pruning the LP value v(B) is concave in B, so its dual price
        # lies between the left and right difference quotients.
        for seed in range(8):
            for delta in (1, 100):
                with self.subTest(seed=seed, delta=delta):
                    inst = _synthetic(seed, max_decks=3)
                    budget = inst["player"]["budget"]

                    def value(b: int) -> float:
                        changed = copy.deepcopy(inst)
                        changed["player"]["budget"] = b
                        return solve_relaxation(changed, prune=False).bound

                    center = solve_relaxation(inst, prune=False)
                    left = (center.bound - value(budget - delta)) / delta
                    right = (value(budget + delta) - center.bound) / delta
                    self.assertGreaterEqual(center.shadow_price_dust, 0.0)
                    self.assertLessEqual(center.shadow_price_dust, left + 1e-9)
                    self.assertGreaterEqual(center.shadow_price_dust, right - 1e-9)

    def test_no_shadow_price_when_budget_is_not_scarce(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["budget"] = 100000
        inst["player"]["max_decks"] = 1
        relax = solve_relaxation(inst)
        self.assertAlmostEqual(relax.bound, 0.55)
        self.assertEqual(relax.shadow_price_dust, 0.0)
        # A second deck slot would add part of the next best deck (0.54 per unit).
        self.assertGreaterEqual(relax.shadow_price_deck_slot, 0.54 - 1e-9)
        self.assertLessEqual(relax.shadow_price_deck_slot, 0.55 + 1e-9)

    def test_copy_level_lp_is_tighter_than_per_card_lp(self) -> None:
        inst = _make_shared_copy_instance()
        assert_valid_instance(inst)
        copies = solve_relaxation(inst, formulation="copies")
        counts = solve_relaxation(inst, formulation="counts")
        self.assertAlmostEqual(copies.bound, 1.1 * 850 / 900)
        self.assertAlmostEqual(counts.bound, 1.0625)
        self.assertAlmostEqual(milp_solve(inst)["total_winrate"], 0.6)

        for seed in range(10):
            with self.subTest(seed=seed):
                inst = _synthetic(seed)
                self.assertLessEqual(
                    solve_relaxation(inst, formulation="copies").bound,
                    solve_relaxation(inst, formulation="counts").bound + 1e-9,
                )

    def test_fixed_decks_for_branch_and_bound(self) -> None:
        inst = _make_pdf_sharing_instance()
        model = build_model(inst)
        root = solve_relaxation(inst, model=model)

        with_a = solve_relaxation(inst, fixed={"deck_A": 1}, model=model)
        # A takes 2400 dust; the other 800 buy 800/2600 of the B + C bundle.
        self.assertAlmostEqual(with_a.bound, 0.55 + 1.07 * 800 / 2600)
        without_a = solve_relaxation(inst, fixed={"deck_A": 0}, model=model)
        self.assertAlmostEqual(without_a.bound, 1.07)
        for node in (with_a, without_a):
            self.assertLessEqual(node.bound, root.bound + 1e-9)

        clash = solve_relaxation(inst, fixed={"deck_A": 1, "deck_B": 1}, model=model)
        self.assertEqual(clash.status, "infeasible")
        self.assertIsNone(clash.bound)

        with self.assertRaises(KeyError):
            solve_relaxation(inst, fixed={"no_such_deck": 1})
        with self.assertRaises(ValueError):
            solve_relaxation(inst, fixed={"deck_A": 2})

    def test_fixing_a_pruned_deck_to_one_is_infeasible(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["budget"] = 2100
        self.assertEqual(solve_relaxation(inst, fixed={"deck_A": 1}).status, "infeasible")
        self.assertEqual(solve_relaxation(inst, fixed={"deck_A": 0}).status, "optimal")

    def test_round_relaxation_always_returns_a_valid_plan(self) -> None:
        rng = random.Random(0)
        for seed in range(10):
            inst = _synthetic(seed)
            values = {deck["id"]: rng.random() for deck in inst["decks"]}
            plan, _method = round_relaxation(inst, values)
            crafted = minimal_crafted_cards(inst, plan)
            dust = sum(inst["cards"][cid]["dust_cost"] * n for cid, n in crafted.items())
            self.assertLessEqual(dust, inst["player"]["budget"])
            if inst["player"]["max_decks"] is not None:
                self.assertLessEqual(len(plan), inst["player"]["max_decks"])


class LpSolverTests(unittest.TestCase):
    def test_pdf_example_solution(self) -> None:
        inst = _make_pdf_sharing_instance()
        snapshot = copy.deepcopy(inst)
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(inst, snapshot)

        self.assertEqual(sol["solver"], "lp")
        self.assertEqual(sol["status"], "feasible")  # 1.07 < bound 1.2075
        self.assertEqual(sol["selected_decks"], ["deck_B", "deck_C"])
        self.assertAlmostEqual(sol["upper_bound"], 1.2075)
        self.assertAlmostEqual(sol["extra"]["shadow_price_dust"], 0.55 / 2400)
        self.assertEqual(sol["extra"]["lp_deck_values"], {"deck_A": 0.25, "deck_B": 1.0, "deck_C": 1.0})
        self.assertEqual(sol["extra"]["fractional_decks"], 1)

    def test_integral_lp_is_reported_optimal(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["budget"] = 10000
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "optimal")
        self.assertEqual(sol["selected_decks"], ["deck_A", "deck_B", "deck_C"])
        self.assertEqual(sol["extra"]["shadow_price_dust"], 0.0)

    def test_bound_dominates_milp_on_synthetic_instances(self) -> None:
        for seed in range(16):
            with self.subTest(seed=seed):
                inst = _synthetic(seed)
                snapshot = copy.deepcopy(inst)
                lp_sol = solve(inst)
                exact = milp_solve(inst)

                assert_valid_solution(inst, lp_sol)
                self.assertEqual(inst, snapshot)
                self.assertGreaterEqual(lp_sol["upper_bound"], exact["total_winrate"] - 1e-9)
                self.assertLessEqual(lp_sol["total_winrate"], exact["total_winrate"] + 1e-9)
                self.assertGreaterEqual(lp_sol["extra"]["shadow_price_dust"], 0.0)
                if lp_sol["status"] == "optimal":
                    self.assertAlmostEqual(lp_sol["total_winrate"], exact["total_winrate"], places=9)

    def test_real_meta_snapshot(self) -> None:
        base = load_instance(META_PATH)
        min_deck_cost = min(
            missing_dust(d, base["cards"], base["player"]["owned_cards"]) for d in base["decks"]
        )
        for budget in (3200, 5000, 10000, 15000, 20000):
            with self.subTest(budget=budget):
                inst = copy.deepcopy(base)
                inst["player"]["budget"] = budget
                sol = solve(inst)
                assert_valid_solution(inst, sol)
                self.assertGreaterEqual(
                    sol["upper_bound"], milp_solve(inst)["total_winrate"] - 1e-9
                )
                if budget < min_deck_cost:
                    self.assertEqual(sol["status"], "optimal")
                    self.assertEqual(sol["upper_bound"], 0.0)
                    self.assertEqual(sol["selected_decks"], [])

    def test_conquest_bound_and_plan(self) -> None:
        inst = _make_conquest_instance(1.0)
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(len(sol["selected_decks"]), 2)
        self.assertGreaterEqual(sol["upper_bound"], 1.545 - 1e-9)

        for seed in range(8):
            for lam in (0.0, 2.0):
                with self.subTest(seed=seed, conquest_lambda=lam):
                    inst = generate_instance(
                        num_decks=12, num_cards=150, num_classes=5,
                        budget=(5000, 9000)[seed % 2], max_decks=(2, 3)[seed % 2],
                        profile="mid", seed=seed, with_matchups=True,
                        conquest_lambda=lam, num_opponent_archetypes=5,
                    )
                    lp_sol = solve(inst)
                    exact = milp_solve(inst)
                    assert_valid_solution(inst, lp_sol)
                    if exact["status"] == "optimal":
                        self.assertGreaterEqual(
                            lp_sol["extra"]["lp_objective"], exact["extra"]["objective"] - 1e-7
                        )
                    if lp_sol["status"] == "infeasible" and lp_sol["extra"]["proven_infeasible"]:
                        self.assertEqual(exact["status"], "infeasible")

    def test_conquest_infeasibility_is_proven_by_the_lp(self) -> None:
        inst = _make_pdf_sharing_instance()
        inst["player"]["mode"] = "conquest"
        inst["player"]["max_decks"] = 3
        inst["player"]["budget"] = 3200
        sol = solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "infeasible")
        self.assertTrue(sol["extra"]["proven_infeasible"])

    def test_time_limit_zero_returns_valid_timeout(self) -> None:
        inst = _make_pdf_sharing_instance()
        sol = solve(inst, time_limit=0.0)
        assert_valid_solution(inst, sol)
        self.assertEqual(sol["status"], "timeout")
        self.assertEqual(sol["selected_decks"], [])

    def test_real_meta_snapshot_conquest_unique_classes(self) -> None:
        inst = load_instance(META_PATH)
        inst["player"]["budget"] = 10000
        inst["player"]["mode"] = "conquest"
        inst["player"]["conquest_lambda"] = 1.0
        inst["player"]["unique_classes"] = True
        assert_valid_instance(inst)

        sol = solve(inst)
        exact = milp_solve(inst)
        assert_valid_solution(inst, sol)
        self.assertEqual(len(sol["selected_decks"]), 3)
        classes = {d["card_class"] for d in inst["decks"] if d["id"] in sol["selected_decks"]}
        self.assertEqual(len(classes), 3)
        self.assertGreaterEqual(
            sol["extra"]["lp_objective"], exact["extra"]["objective"] - 1e-7
        )


if __name__ == "__main__":
    unittest.main()

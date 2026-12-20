"""Unit tests for src/core/validator.py."""

from __future__ import annotations

import copy
import unittest

from src.core.validator import (
    assert_valid_solution,
    minimal_crafted_cards,
    validate_solution,
)


def _sample_instance(mode: str = "standard", max_decks: int | None = 2) -> dict:
    return {
        "meta": {
            "source": "test",
            "date": "2026-12-15",
            "is_synthetic": True,
            "seed": 1,
            "notes": "",
        },
        "cards": {
            "1": {
                "name": "Staple Legendary",
                "rarity": "LEGENDARY",
                "card_class": "NEUTRAL",
                "set": "SYNTHETIC",
                "dust_cost": 1600,
                "cap": 1,
            },
            "2": {
                "name": "Class Common",
                "rarity": "COMMON",
                "card_class": "MAGE",
                "set": "SYNTHETIC",
                "dust_cost": 40,
                "cap": 2,
            },
            "3": {
                "name": "Core Free",
                "rarity": "FREE",
                "card_class": "NEUTRAL",
                "set": "CORE",
                "dust_cost": 0,
                "cap": 2,
            },
        },
        "decks": [
            {
                "id": "deck_01",
                "name": "Deck One",
                "card_class": "MAGE",
                "winrate": 0.54,
                "deckstring": "DS1",
                "cards": {"1": 1, "2": 2, "3": 2},
            },
            {
                "id": "deck_02",
                "name": "Deck Two",
                "card_class": "MAGE",
                "winrate": 0.52,
                "deckstring": "DS2",
                "cards": {"1": 1, "3": 1},
            },
            {
                "id": "deck_03",
                "name": "Deck Three",
                "card_class": "MAGE",
                "winrate": 0.49,
                "deckstring": "DS3",
                "cards": {"2": 1},
            },
        ],
        "player": {
            "profile": "beginner",
            "budget": 1700,
            "max_decks": max_decks,
            "owned_cards": {"3": 2, "2": 1},
            "mode": mode,
            "conquest_lambda": 0.0,
        },
        "matchups": None,
    }


def _valid_solution(instance: dict, selected: list[str], status: str = "optimal") -> dict:
    crafted = minimal_crafted_cards(instance, selected)
    cards = instance["cards"]
    decks_by_id = {d["id"]: d for d in instance["decks"]}
    total_dust = sum(cards[cid]["dust_cost"] * cnt for cid, cnt in crafted.items())
    total_wr = sum(decks_by_id[did]["winrate"] for did in selected)
    return {
        "solver": "unit_test_solver",
        "status": status,
        "selected_decks": selected,
        "crafted_cards": crafted,
        "total_winrate": total_wr,
        "total_dust": total_dust,
        "runtime_sec": 0.001,
        "upper_bound": total_wr if status == "optimal" else None,
        "extra": {},
    }


class ValidatorTests(unittest.TestCase):
    def test_valid_optimal_feasible_and_non_mutation(self) -> None:
        inst = _sample_instance()
        snapshot = copy.deepcopy(inst)

        sol_opt = _valid_solution(inst, ["deck_01", "deck_02"], status="optimal")
        self.assertEqual(sol_opt["crafted_cards"], {"1": 1, "2": 1})
        self.assertEqual(sol_opt["total_dust"], 1640)
        assert_valid_solution(inst, sol_opt)

        sol_feas = _valid_solution(inst, ["deck_02"], status="feasible")
        assert_valid_solution(inst, sol_feas)

        sol_timeout_inc = _valid_solution(inst, ["deck_03"], status="timeout")
        assert_valid_solution(inst, sol_timeout_inc)

        self.assertEqual(inst, snapshot)

    def test_infeasible_and_empty_timeout_solutions(self) -> None:
        inst = _sample_instance()
        for status in ("infeasible", "timeout"):
            sol = {
                "solver": "milp",
                "status": status,
                "selected_decks": [],
                "crafted_cards": {},
                "total_winrate": 0.0,
                "total_dust": 0,
                "runtime_sec": 0.5,
                "upper_bound": None,
                "extra": {},
            }
            assert_valid_solution(inst, sol)

        bad_infeasible = _valid_solution(inst, ["deck_01"], status="infeasible")
        errors = validate_solution(inst, bad_infeasible)
        self.assertTrue(errors)

    def test_rejects_all_contract_violations(self) -> None:
        inst = _sample_instance()
        base = _valid_solution(inst, ["deck_01", "deck_02"], status="optimal")

        # Unknown deck id
        s = copy.deepcopy(base)
        s["selected_decks"] = ["deck_999"]
        self.assertTrue(validate_solution(inst, s))

        # Duplicate deck id
        s = copy.deepcopy(base)
        s["selected_decks"] = ["deck_01", "deck_01"]
        self.assertTrue(validate_solution(inst, s))

        # Exceeds max_decks
        s = _valid_solution(inst, ["deck_01", "deck_02", "deck_03"], status="feasible")
        self.assertTrue(any("max_decks" in e for e in validate_solution(inst, s)))

        # Conquest mode requires exact max_decks
        conquest_inst = _sample_instance(mode="conquest", max_decks=2)
        s_conq = _valid_solution(conquest_inst, ["deck_02"], status="feasible")
        self.assertTrue(any("Conquest" in e for e in validate_solution(conquest_inst, s_conq)))

        # Insufficient card coverage
        s = copy.deepcopy(base)
        s["crafted_cards"] = {"2": 1}
        s["total_dust"] = 40
        self.assertTrue(any("requires" in e for e in validate_solution(inst, s)))

        # Zero count in crafted_cards (SPEC.md forbids count == 0)
        s = copy.deepcopy(base)
        s["crafted_cards"]["3"] = 0
        self.assertTrue(any("> 0" in e for e in validate_solution(inst, s)))

        # Exceeds cap - owned
        s = copy.deepcopy(base)
        s["crafted_cards"]["2"] = 2  # cap 2, owned 1 => max 1
        s["total_dust"] = 1680
        self.assertTrue(any("cap - owned" in e for e in validate_solution(inst, s)))

        # total_dust mismatch
        s = copy.deepcopy(base)
        s["total_dust"] = 1600
        self.assertTrue(any("does not match" in e for e in validate_solution(inst, s)))

        # total_dust > budget
        tight_inst = _sample_instance()
        tight_inst["player"]["budget"] = 1000
        self.assertTrue(any("budget" in e for e in validate_solution(tight_inst, base)))

        # total_winrate mismatch (> 1e-9)
        s = copy.deepcopy(base)
        s["total_winrate"] += 1e-6
        self.assertTrue(any("total_winrate" in e for e in validate_solution(inst, s)))

        # Invalid status
        s = copy.deepcopy(base)
        s["status"] = "unknown"
        self.assertTrue(any("status" in e for e in validate_solution(inst, s)))

        # upper_bound < total_winrate
        s = copy.deepcopy(base)
        s["upper_bound"] = s["total_winrate"] - 0.01
        self.assertTrue(any("upper_bound" in e for e in validate_solution(inst, s)))

        # unique_classes rejects duplicate classes
        uniq_inst = _sample_instance()
        uniq_inst["player"]["unique_classes"] = True
        self.assertTrue(any("unique_classes" in e for e in validate_solution(uniq_inst, base)))

        # unique_classes accepts distinct classes
        uniq_inst["decks"][1]["card_class"] = "WARRIOR"
        self.assertEqual(validate_solution(uniq_inst, base), [])


if __name__ == "__main__":
    unittest.main()

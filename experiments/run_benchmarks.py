"""Reproducible benchmark suite for the Hearthstone SUKP project.

Runs three focused experiments:
1. Real Standard meta (55 decks, 395 cards, CORE owned) across budgets and K.
2. Real Conquest meta (55 decks, real matchups, unique_classes=True) across lambda.
3. Compact synthetic Zipf scalability & player-profile stress test.

Usage:
    .venv/Scripts/python.exe -m experiments.run_benchmarks --seeds 5 --time-limit 3.0
    .venv/Scripts/python.exe -m experiments.run_benchmarks --quick
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.schema import load_instance
from src.core.validator import assert_valid_solution
from src.data.generator import generate_instance
from src.solvers import bnb, brute_force, greedy, lp, milp, sa
from src.solvers.milp import objective_value, worst_matchup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
META_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "processed" / "meta_snapshot.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "results"

SOLVER_MODULES = {
    "milp": milp.solve,
    "lp": lp.solve,
    "bnb": bnb.solve,
    "brute_force": brute_force.solve,
    "sa": sa.solve,
    "greedy": greedy.solve,
}

SOLVER_COLORS = {
    "milp": "#22C55E",
    "lp": "#38BDF8",
    "bnb": "#A78BFA",
    "brute_force": "#94A3B8",
    "sa": "#F59E0B",
    "greedy": "#EF4444",
}

SOLVER_LABELS = {
    "milp": "MILP (HiGHS)",
    "lp": "LP Relaxation",
    "bnb": "Branch & Bound",
    "brute_force": "Brute Force",
    "sa": "Simulated Annealing",
    "greedy": "Greedy (heap)",
}


def _pct_gap(ref: float | None, val: float | None) -> float | None:
    if ref is None or val is None or ref <= 0.0:
        return None
    return max(0.0, (ref - val) / ref * 100.0)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def run_real_standard_benchmark(
    base_meta: dict[str, Any],
    *,
    time_limit: float,
    quick: bool,
) -> pd.DataFrame:
    """Benchmark all solvers on the real 55-deck Standard meta snapshot."""
    k_values = (3,) if quick else (3, 4)
    budgets = (8000, 12000, 20000) if quick else (4000, 8000, 12000, 16000, 20000, 25000)
    rows: list[dict[str, Any]] = []

    for max_k in k_values:
        for budget in budgets:
            inst = copy.deepcopy(base_meta)
            inst["player"]["mode"] = "standard"
            inst["player"]["unique_classes"] = False
            inst["player"]["max_decks"] = max_k
            inst["player"]["budget"] = budget

            solver_names = ["milp", "lp", "bnb", "sa", "greedy"]
            if max_k == 3 and budget <= 12000:
                solver_names.append("brute_force")

            raw_results: dict[str, dict[str, Any]] = {}
            for name in solver_names:
                limit = min(time_limit, 2.0) if name == "brute_force" else time_limit
                sol = SOLVER_MODULES[name](copy.deepcopy(inst), time_limit=limit, seed=42)
                assert_valid_solution(inst, sol)
                raw_results[name] = sol

            milp_obj = float(raw_results["milp"]["total_winrate"])
            lp_ub = raw_results["lp"]["upper_bound"]
            lp_ub_f = float(lp_ub) if lp_ub is not None else None
            shadow_dust = raw_results["lp"]["extra"].get("shadow_price_dust")

            for name in solver_names:
                sol = raw_results[name]
                wr = float(sol["total_winrate"])
                rows.append(
                    {
                        "max_decks": max_k,
                        "budget": budget,
                        "solver": name,
                        "status": sol["status"],
                        "num_decks": len(sol["selected_decks"]),
                        "total_winrate": wr,
                        "lp_upper_bound": lp_ub_f,
                        "gap_vs_milp_pct": _pct_gap(milp_obj, wr),
                        "gap_vs_lp_pct": _pct_gap(lp_ub_f, wr),
                        "total_dust": int(sol["total_dust"]),
                        "dust_saved": int(sol["extra"].get("dust_saved_by_sharing", 0)),
                        "shadow_price_dust": shadow_dust,
                        "runtime_ms": float(sol["runtime_sec"]) * 1000.0,
                    }
                )

    return pd.DataFrame(rows)


def run_real_conquest_benchmark(
    base_meta: dict[str, Any],
    *,
    time_limit: float,
    quick: bool,
) -> pd.DataFrame:
    """Benchmark Conquest + unique_classes Pareto trade-off on the real 55-deck dataset."""
    budgets = (16000,) if quick else (16000, 20000)
    lambdas = (0.0, 0.5, 2.0) if quick else (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    solver_names = ["milp", "lp", "bnb", "sa", "greedy"]
    rows: list[dict[str, Any]] = []

    for budget in budgets:
        for lam in lambdas:
            inst = copy.deepcopy(base_meta)
            inst["player"]["mode"] = "conquest"
            inst["player"]["unique_classes"] = True
            inst["player"]["max_decks"] = 3
            inst["player"]["budget"] = budget
            inst["player"]["conquest_lambda"] = lam

            raw_results: dict[str, dict[str, Any]] = {}
            for name in solver_names:
                sol = SOLVER_MODULES[name](copy.deepcopy(inst), time_limit=time_limit, seed=42)
                assert_valid_solution(inst, sol)
                raw_results[name] = sol

            milp_sol = raw_results["milp"]
            milp_obj = (
                objective_value(inst, milp_sol["selected_decks"])
                if milp_sol["status"] != "infeasible"
                else None
            )

            for name in solver_names:
                sol = raw_results[name]
                feasible = sol["status"] != "infeasible" and len(sol["selected_decks"]) > 0
                obj = objective_value(inst, sol["selected_decks"]) if feasible else None
                wm = worst_matchup(inst, sol["selected_decks"]) if feasible else None
                rows.append(
                    {
                        "budget": budget,
                        "conquest_lambda": lam,
                        "solver": name,
                        "status": sol["status"],
                        "total_winrate": float(sol["total_winrate"]),
                        "worst_matchup": wm,
                        "objective": obj,
                        "gap_vs_milp_pct": _pct_gap(milp_obj, obj),
                        "total_dust": int(sol["total_dust"]),
                        "dust_saved": int(sol["extra"].get("dust_saved_by_sharing", 0)),
                        "runtime_ms": float(sol["runtime_sec"]) * 1000.0,
                    }
                )

    return pd.DataFrame(rows)


def run_synthetic_scaling_benchmark(
    *,
    num_seeds: int,
    time_limit: float,
    quick: bool,
) -> pd.DataFrame:
    """Compact Zipf scalability (size) and player-profile stress test."""
    sizes = (15, 30) if quick else (20, 40, 80, 150)
    profile_decks = 20 if quick else 40
    profiles = ("beginner", "mid", "veteran")
    solver_names = ["milp", "lp", "bnb", "sa", "greedy"]
    seeds = list(range(1, num_seeds + 1))
    rows: list[dict[str, Any]] = []

    def _run_case(suite: str, inst: dict[str, Any], seed: int, num_decks: int, profile: str) -> None:
        raw_results: dict[str, dict[str, Any]] = {}
        for name in solver_names:
            sol = SOLVER_MODULES[name](copy.deepcopy(inst), time_limit=time_limit, seed=seed)
            assert_valid_solution(inst, sol)
            raw_results[name] = sol

        milp_sol = raw_results["milp"]
        milp_obj = float(milp_sol["total_winrate"]) if milp_sol["status"] == "optimal" else None
        lp_ub = raw_results["lp"]["upper_bound"]
        lp_ub_f = float(lp_ub) if lp_ub is not None else None

        for name in solver_names:
            sol = raw_results[name]
            wr = float(sol["total_winrate"])
            rows.append(
                {
                    "suite": suite,
                    "num_decks": num_decks,
                    "num_cards": len(inst["cards"]),
                    "profile": profile,
                    "seed": seed,
                    "solver": name,
                    "status": sol["status"],
                    "total_winrate": wr,
                    "lp_upper_bound": lp_ub_f,
                    "gap_vs_milp_pct": _pct_gap(milp_obj, wr),
                    "gap_vs_lp_pct": _pct_gap(lp_ub_f, wr),
                    "total_dust": int(sol["total_dust"]),
                    "dust_saved": int(sol["extra"].get("dust_saved_by_sharing", 0)),
                    "runtime_ms": float(sol["runtime_sec"]) * 1000.0,
                }
            )

    # Part 3A: size scaling (fixed profile="mid", K=4, B=10000)
    for num_decks in sizes:
        num_cards = max(200, num_decks * 5)
        for seed in seeds:
            inst = generate_instance(
                num_decks=num_decks,
                num_cards=num_cards,
                deck_size=30,
                budget=10000,
                max_decks=4,
                profile="mid",
                seed=seed,
            )
            _run_case("size_scaling", inst, seed, num_decks, "mid")

    # Part 3B: player profiles (fixed num_decks, num_cards=250, K=3, B=8000)
    for profile in profiles:
        for seed in seeds:
            inst = generate_instance(
                num_decks=profile_decks,
                num_cards=250,
                deck_size=30,
                budget=8000,
                max_decks=3,
                profile=profile,
                seed=100 + seed,
            )
            _run_case("profiles", inst, seed, profile_decks, profile)

    return pd.DataFrame(rows)


def _save_fig1_real_standard(df: pd.DataFrame, output_path: Path) -> None:
    sub = df[df["max_decks"] == 3].copy()
    fig = go.Figure()
    for name in ("milp", "bnb", "sa", "greedy"):
        s = sub[sub["solver"] == name].sort_values("budget")
        if s.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=s["budget"],
                y=s["total_winrate"],
                mode="lines+markers",
                name=SOLVER_LABELS[name],
                line={"color": SOLVER_COLORS[name], "width": 2.5},
                marker={"size": 7},
            )
        )

    lp_s = sub[sub["solver"] == "lp"].sort_values("budget")
    if not lp_s.empty:
        fig.add_trace(
            go.Scatter(
                x=lp_s["budget"],
                y=lp_s["lp_upper_bound"],
                mode="lines",
                name="LP Upper Bound",
                line={"color": SOLVER_COLORS["lp"], "width": 2, "dash": "dash"},
            )
        )

    fig.update_layout(
        template="plotly_dark",
        title="Real Standard Meta (55 decks, K=3): Objective vs Dust Budget",
        xaxis_title="Dust Budget (B)",
        yaxis_title="Total Portfolio Winrate (Σ W_d)",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        height=460,
    )
    fig.write_html(output_path, include_plotlyjs="cdn")


def _save_fig2_conquest_pareto(df: pd.DataFrame, output_path: Path) -> None:
    target_budget = 16000 if 16000 in set(df["budget"]) else int(df["budget"].min())
    sub = df[(df["budget"] == target_budget) & df["worst_matchup"].notna()].copy()
    fig = go.Figure()
    for name in ("milp", "sa", "greedy"):
        s = sub[sub["solver"] == name].sort_values("conquest_lambda")
        if s.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=s["total_winrate"],
                y=s["worst_matchup"] * 100.0,
                mode="lines+markers+text",
                name=SOLVER_LABELS[name],
                text=[f"λ={v:g}" for v in s["conquest_lambda"]],
                textposition="top center",
                line={"color": SOLVER_COLORS[name], "width": 2.5},
                marker={"size": 8},
            )
        )

    fig.update_layout(
        template="plotly_dark",
        title=f"Conquest Pareto Trade-off (55 decks, B={target_budget:,}, K=3, unique classes)",
        xaxis_title="Total Portfolio Winrate (Σ W_d)",
        yaxis_title="Worst Matchup z (%)",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        height=460,
    )
    fig.write_html(output_path, include_plotlyjs="cdn")


def _save_fig3_scaling(df: pd.DataFrame, output_path: Path) -> None:
    sub = df[df["suite"] == "size_scaling"].copy()
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Median Runtime vs Pool Size (log scale)", "Mean Gap vs LP Bound (%)"),
    )

    for name in ("milp", "lp", "bnb", "sa", "greedy"):
        s = sub[sub["solver"] == name]
        if s.empty:
            continue
        grouped = (
            s.groupby("num_decks", as_index=False)
            .agg(runtime_ms=("runtime_ms", "median"), gap_vs_lp_pct=("gap_vs_lp_pct", "mean"))
            .sort_values("num_decks")
        )
        fig.add_trace(
            go.Scatter(
                x=grouped["num_decks"],
                y=grouped["runtime_ms"],
                mode="lines+markers",
                name=SOLVER_LABELS[name],
                line={"color": SOLVER_COLORS[name], "width": 2.5},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=grouped["num_decks"],
                y=grouped["gap_vs_lp_pct"],
                mode="lines+markers",
                name=SOLVER_LABELS[name],
                line={"color": SOLVER_COLORS[name], "width": 2.5},
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(type="log", title_text="Runtime (ms)", row=1, col=1)
    fig.update_yaxes(title_text="Gap vs LP UB (%)", row=1, col=2)
    fig.update_xaxes(title_text="Number of Decks", row=1, col=1)
    fig.update_xaxes(title_text="Number of Decks", row=1, col=2)
    fig.update_layout(
        template="plotly_dark",
        title="Synthetic Zipf Stress Test (K=4, B=10,000, profile=mid)",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        height=460,
    )
    fig.write_html(output_path, include_plotlyjs="cdn")


def write_summary_markdown(
    real_std: pd.DataFrame,
    real_conq: pd.DataFrame,
    scaling: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write aggregated Markdown tables suitable for copying into the Final report."""
    lines: list[str] = [
        "# Benchmark Summary",
        "",
        "Generated by `python -m experiments.run_benchmarks`.",
        "",
        "## 1. Real Standard Meta (55 decks, K=3)",
        "",
        "| Budget | Solver | Status | Decks | Σ WR | Gap vs MILP (%) | Dust Saved | Runtime (ms) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    std_k3 = real_std[(real_std["max_decks"] == 3) & (real_std["budget"].isin([8000, 12000, 16000, 20000]))]
    for _, r in std_k3.sort_values(["budget", "solver"]).iterrows():
        lines.append(
            f"| {int(r['budget'])} | {r['solver']} | {r['status']} | {int(r['num_decks'])} "
            f"| {_fmt(r['total_winrate'], 3)} | {_fmt(r['gap_vs_milp_pct'], 2)} "
            f"| {int(r['dust_saved'])} | {_fmt(r['runtime_ms'], 2)} |"
        )

    lines += [
        "",
        "## 2. Real Conquest Meta (55 decks, B=16000, K=3, unique_classes=True)",
        "",
        "| λ | MILP Σ WR | MILP Worst z | MILP Obj | SA Gap (%) | Greedy Gap (%) | MILP Runtime (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    target_b = 16000 if 16000 in set(real_conq["budget"]) else int(real_conq["budget"].min())
    c_sub = real_conq[real_conq["budget"] == target_b]
    for lam in sorted(c_sub["conquest_lambda"].unique()):
        part = c_sub[c_sub["conquest_lambda"] == lam].set_index("solver")
        milp_r = part.loc["milp"]
        sa_gap = part.loc["sa", "gap_vs_milp_pct"] if "sa" in part.index else None
        gr_gap = part.loc["greedy", "gap_vs_milp_pct"] if "greedy" in part.index else None
        lines.append(
            f"| {lam:g} | {_fmt(milp_r['total_winrate'], 3)} | {_fmt(milp_r['worst_matchup'], 3)} "
            f"| {_fmt(milp_r['objective'], 3)} | {_fmt(sa_gap, 2)} | {_fmt(gr_gap, 2)} "
            f"| {_fmt(milp_r['runtime_ms'], 2)} |"
        )

    lines += [
        "",
        "## 3A. Synthetic Zipf Scalability (median runtime & mean gap vs LP UB)",
        "",
        "| Decks | Solver | Median Runtime (ms) | Mean Gap vs MILP (%) | Mean Gap vs LP (%) | Optimal Rate |",
        "| ---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    sz = scaling[scaling["suite"] == "size_scaling"]
    if not sz.empty:
        grp = (
            sz.groupby(["num_decks", "solver"], as_index=False)
            .agg(
                runtime_ms=("runtime_ms", "median"),
                gap_milp=("gap_vs_milp_pct", "mean"),
                gap_lp=("gap_vs_lp_pct", "mean"),
                opt_rate=("status", lambda s: (s == "optimal").mean() * 100.0),
            )
            .sort_values(["num_decks", "solver"])
        )
        for _, r in grp.iterrows():
            lines.append(
                f"| {int(r['num_decks'])} | {r['solver']} | {_fmt(r['runtime_ms'], 2)} "
                f"| {_fmt(r['gap_milp'], 2)} | {_fmt(r['gap_lp'], 2)} | {_fmt(r['opt_rate'], 0)}% |"
            )

    lines += [
        "",
        "## 3B. Player Profiles (mean objective & gap vs MILP)",
        "",
        "| Profile | Solver | Mean Σ WR | Mean Dust Saved | Mean Gap vs MILP (%) | Median Runtime (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    pr = scaling[scaling["suite"] == "profiles"]
    if not pr.empty:
        pgrp = (
            pr.groupby(["profile", "solver"], as_index=False)
            .agg(
                wr=("total_winrate", "mean"),
                saved=("dust_saved", "mean"),
                gap_milp=("gap_vs_milp_pct", "mean"),
                runtime_ms=("runtime_ms", "median"),
            )
            .sort_values(["profile", "solver"])
        )
        for _, r in pgrp.iterrows():
            lines.append(
                f"| {r['profile']} | {r['solver']} | {_fmt(r['wr'], 3)} "
                f"| {_fmt(r['saved'], 0)} | {_fmt(r['gap_milp'], 2)} | {_fmt(r['runtime_ms'], 2)} |"
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SUKP benchmark suite and generate plots.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--time-limit", type=float, default=3.0)
    parser.add_argument("--quick", action="store_true", help="Run compact smoke-test grid.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_meta = load_instance(META_SNAPSHOT_PATH)

    print("1/3 Running real Standard meta benchmark (55 decks)...")
    real_std = run_real_standard_benchmark(base_meta, time_limit=args.time_limit, quick=args.quick)
    real_std.to_csv(out_dir / "real_standard.csv", index=False)
    _save_fig1_real_standard(real_std, out_dir / "fig1_real_standard.html")

    print("2/3 Running real Conquest meta benchmark (55 decks, matchups)...")
    real_conq = run_real_conquest_benchmark(base_meta, time_limit=args.time_limit, quick=args.quick)
    real_conq.to_csv(out_dir / "real_conquest.csv", index=False)
    _save_fig2_conquest_pareto(real_conq, out_dir / "fig2_conquest_pareto.html")

    print("3/3 Running compact synthetic Zipf scalability benchmark...")
    scaling = run_synthetic_scaling_benchmark(
        num_seeds=args.seeds, time_limit=args.time_limit, quick=args.quick
    )
    scaling.to_csv(out_dir / "synthetic_scaling.csv", index=False)
    _save_fig3_scaling(scaling, out_dir / "fig3_scaling.html")

    write_summary_markdown(real_std, real_conq, scaling, out_dir / "SUMMARY.md")
    print(f"Done. Results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

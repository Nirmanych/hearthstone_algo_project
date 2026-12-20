"""Interactive Streamlit dashboard for Hearthstone Deck Portfolio Optimization (SUKP)."""

from __future__ import annotations

import copy
import html
import importlib
import math
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(1, str(APP_DIR))

try:
    from app.hs_ui import (  # noqa: E402
        get_hs_styles,
        load_card_visual_index,
        load_class_hero_skins,
        load_class_icon_data_uris,
        render_crafting_list_html,
        render_deck_html,
        render_matchup_matrix_html,
    )
    from app.i18n import t  # noqa: E402
except ModuleNotFoundError:
    from hs_ui import (  # noqa: E402
        get_hs_styles,
        load_card_visual_index,
        load_class_hero_skins,
        load_class_icon_data_uris,
        render_crafting_list_html,
        render_deck_html,
        render_matchup_matrix_html,
    )
    from i18n import t  # noqa: E402
from src.core.schema import load_instance  # noqa: E402
from src.core.validator import validate_solution  # noqa: E402
from src.data.generator import generate_instance  # noqa: E402
from src.solvers.greedy import solve as greedy_solve  # noqa: E402
from src.solvers.milp import (  # noqa: E402
    archetypes_of,
    matchup_value,
    objective_value,
    worst_matchup,
)

SolverFn = Callable[..., dict[str, Any]]

META_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "processed" / "meta_snapshot.json"
COMPARE_TIME_LIMIT_SEC = 3.0

SOLVER_LABELS: dict[str, str] = {
    "greedy": "Greedy (Heap SUKP Baseline)",
    "milp": "MILP (Exact Reference)",
    "lp": "LP Relaxation (Upper Bound)",
    "brute_force": "Brute Force (Exact)",
    "bnb": "Branch & Bound (Exact)",
    "sa": "Simulated Annealing",
    "ga": "Genetic Algorithm",
}

SHORT_SOLVER_LABELS: dict[str, str] = {
    "greedy": "Greedy",
    "milp": "MILP",
    "lp": "LP Relaxation",
    "brute_force": "Brute Force",
    "bnb": "Branch & Bound",
    "sa": "Sim. Annealing",
    "ga": "Genetic Alg.",
}

RARITY_COLORS: dict[str, str] = {
    "LEGENDARY": "#EAB308",
    "EPIC": "#A855F7",
    "RARE": "#3B82F6",
    "COMMON": "#94A3B8",
    "FREE": "#10B981",
}


def discover_solvers() -> dict[str, SolverFn]:
    """Return available solvers with greedy always registered first."""
    solvers: dict[str, SolverFn] = {"greedy": greedy_solve}
    for name in ("milp", "lp", "brute_force", "bnb", "sa", "ga"):
        try:
            mod = importlib.import_module(f"src.solvers.{name}")
        except ImportError:
            continue
        fn = getattr(mod, "solve", None)
        if callable(fn):
            solvers[name] = fn
    return solvers


def deck_autonomous_cost(
    deck: dict[str, Any],
    cards_meta: dict[str, dict[str, Any]],
    owned_cards: dict[str, int],
) -> int:
    """Compute dust cost of a single deck ignoring other selected decks."""
    total = 0
    for cid, req in deck["cards"].items():
        need = int(req) - int(owned_cards.get(cid, 0))
        if need > 0:
            total += int(cards_meta[cid]["dust_cost"]) * need
    return total


def build_effective_instance(
    base_instance: dict[str, Any],
    *,
    budget: int,
    max_decks: int | None,
    own_core: bool,
    mode: str = "standard",
    conquest_lambda: float = 0.0,
    unique_classes: bool = False,
) -> dict[str, Any]:
    """Return a non-mutated copy of base_instance with sidebar player overrides."""
    inst = copy.deepcopy(base_instance)
    inst["player"]["budget"] = int(budget)
    if mode == "conquest":
        inst["player"]["max_decks"] = 3 if max_decks is None else int(max_decks)
        inst["player"]["conquest_lambda"] = float(conquest_lambda)
    else:
        inst["player"]["max_decks"] = max_decks
        inst["player"]["conquest_lambda"] = 0.0
    inst["player"]["mode"] = mode
    inst["player"]["unique_classes"] = bool(unique_classes)
    if not own_core:
        cards = inst["cards"]
        inst["player"]["owned_cards"] = {
            cid: cnt
            for cid, cnt in inst["player"]["owned_cards"].items()
            if cards.get(cid, {}).get("set") != "CORE"
        }
    return inst


def build_matchup_matrix(
    instance: dict[str, Any],
    selected_ids: list[str],
    *,
    avg_label: str = "Lineup Average",
) -> tuple[pd.DataFrame, str | None, float | None, str | None, float | None]:
    """Build percentage matchup DataFrame for selected_ids plus lineup average row."""
    archetypes = archetypes_of(instance.get("matchups"))
    if not archetypes or not selected_ids:
        return pd.DataFrame(), None, None, None, None

    decks_by_id = {str(d["id"]): d for d in instance["decks"]}
    row_labels: list[str] = []
    name_counts: Counter[str] = Counter(decks_by_id[did]["name"] for did in selected_ids if did in decks_by_id)
    rows: list[list[float]] = []

    for did in selected_ids:
        deck = decks_by_id.get(did)
        if deck is None:
            continue
        label = deck["name"] if name_counts[deck["name"]] == 1 else f"{deck['name']} ({did})"
        row_labels.append(label)
        rows.append([round(matchup_value(instance, deck, arch) * 100.0, 2) for arch in archetypes])

    if not rows:
        return pd.DataFrame(), None, None, None, None

    avg_row = [round(sum(r[col] for r in rows) / len(rows), 2) for col in range(len(archetypes))]
    rows.append(avg_row)
    row_labels.append(avg_label)

    df = pd.DataFrame(rows, index=row_labels, columns=list(archetypes))
    worst_idx = min(range(len(archetypes)), key=lambda idx: avg_row[idx])
    best_idx = max(range(len(archetypes)), key=lambda idx: avg_row[idx])
    return (
        df,
        archetypes[worst_idx],
        avg_row[worst_idx],
        archetypes[best_idx],
        avg_row[best_idx],
    )


def compute_budget_curve(
    base_instance: dict[str, Any],
    solver_fn: SolverFn,
    *,
    current_budget: int,
    seed: int,
    steps: int = 20,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> pd.DataFrame:
    """Evaluate solver across a range of budgets to plot Budget -> Winrate/Objective."""
    max_budget = max(24000, int(current_budget * 1.4))
    step_size = max(200, (max_budget // steps // 200) * 200 or 200)
    budgets = sorted({*range(0, max_budget + 1, step_size), current_budget})
    total_steps = len(budgets)

    rows: list[dict[str, Any]] = []
    for idx, b in enumerate(budgets, start=1):
        if on_progress is not None:
            on_progress(idx, total_steps, b)
        inst = copy.deepcopy(base_instance)
        inst["player"]["budget"] = b
        sol = solver_fn(inst, seed=seed, time_limit=1.5)
        selected = sol["selected_decks"]
        obj = float(objective_value(inst, selected)) if selected else 0.0
        rows.append(
            {
                "budget": b,
                "total_winrate": float(sol["total_winrate"]),
                "objective": obj,
                "total_dust": int(sol["total_dust"]),
                "num_decks": len(selected),
                "selected_decks": tuple(selected),
                "status": sol["status"],
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _load_base_instance(dataset_key: tuple[Any, ...]) -> dict[str, Any]:
    if dataset_key[0] == "real":
        return load_instance(Path(dataset_key[1]))
    _, syn_decks, syn_cards, syn_profile, syn_seed = dataset_key
    return generate_instance(
        num_decks=int(syn_decks),
        num_cards=int(syn_cards),
        profile=str(syn_profile),
        seed=int(syn_seed),
        with_matchups=True,
    )


@st.cache_data(show_spinner=False)
def _solve_cached(
    dataset_key: tuple[Any, ...],
    budget: int,
    max_decks: int | None,
    own_core: bool,
    solver_name: str,
    solver_seed: int,
    mode: str = "standard",
    conquest_lambda: float = 0.0,
    unique_classes: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    base_instance = _load_base_instance(dataset_key)
    effective_instance = build_effective_instance(
        base_instance,
        budget=budget,
        max_decks=max_decks,
        own_core=own_core,
        mode=mode,
        conquest_lambda=conquest_lambda,
        unique_classes=unique_classes,
    )
    solver_fn = discover_solvers()[solver_name]
    solution = solver_fn(effective_instance, seed=solver_seed)
    validation_errors = validate_solution(effective_instance, solution)
    return effective_instance, solution, validation_errors


@st.cache_data(show_spinner=False)
def _budget_curve_cached(
    dataset_key: tuple[Any, ...],
    current_budget: int,
    max_decks: int | None,
    own_core: bool,
    solver_name: str,
    solver_seed: int,
    steps: int = 20,
    mode: str = "standard",
    conquest_lambda: float = 0.0,
    unique_classes: bool = False,
) -> pd.DataFrame:
    base_instance = _load_base_instance(dataset_key)
    effective_instance = build_effective_instance(
        base_instance,
        budget=current_budget,
        max_decks=max_decks,
        own_core=own_core,
        mode=mode,
        conquest_lambda=conquest_lambda,
        unique_classes=unique_classes,
    )
    solver_fn = discover_solvers()[solver_name]
    return compute_budget_curve(
        effective_instance,
        solver_fn,
        current_budget=current_budget,
        seed=solver_seed,
        steps=steps,
    )


def _compute_savings(
    instance: dict[str, Any],
    selected_decks: list[str],
    total_dust: int,
) -> tuple[int, int, float]:
    """Return (standalone_dust, saved_dust, saved_pct) for a selected portfolio."""
    decks_by_id = {d["id"]: d for d in instance["decks"]}
    cards_meta = instance["cards"]
    owned = instance["player"]["owned_cards"]
    standalone_dust = sum(
        deck_autonomous_cost(decks_by_id[did], cards_meta, owned)
        for did in selected_decks
        if did in decks_by_id
    )
    saved_dust = max(0, standalone_dust - total_dust)
    saved_pct = (saved_dust / standalone_dust * 100.0) if standalone_dust > 0 else 0.0
    return standalone_dust, saved_dust, saved_pct


def _cache_put(store: dict[Any, Any], key: Any, value: Any, max_entries: int = 16) -> None:
    store[key] = value
    while len(store) > max_entries:
        store.pop(next(iter(store)))


def compare_solvers(
    effective_instance: dict[str, Any],
    *,
    solver_seed: int,
    time_limit: float = COMPARE_TIME_LIMIT_SEC,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run all discovered solvers on effective_instance and collect benchmark metrics."""
    mode = effective_instance["player"]["mode"]
    discovered = list(discover_solvers().items())
    total_solvers = len(discovered)
    rows: list[dict[str, Any]] = []
    for idx, (name, fn) in enumerate(discovered, start=1):
        if on_progress is not None:
            on_progress(idx, total_solvers, name)
        sol = fn(copy.deepcopy(effective_instance), time_limit=time_limit, seed=solver_seed)
        errors = validate_solution(effective_instance, sol)
        total_dust = int(sol["total_dust"])
        total_wr = float(sol["total_winrate"])
        selected = list(sol["selected_decks"])
        obj_val = float(objective_value(effective_instance, selected)) if selected else 0.0
        w_mu = worst_matchup(effective_instance, selected) if (mode == "conquest" and selected) else None
        standalone_dust, saved_dust, saved_pct = _compute_savings(
            effective_instance, selected, total_dust
        )
        wr_per_1k = (total_wr / (total_dust / 1000.0)) if total_dust > 0 else 0.0
        rows.append(
            {
                "solver": name,
                "label": SOLVER_LABELS.get(name, name),
                "status": str(sol["status"]),
                "is_valid": len(errors) == 0,
                "total_winrate": total_wr,
                "objective": obj_val,
                "worst_matchup": w_mu,
                "runtime_ms": float(sol["runtime_sec"]) * 1000.0,
                "num_decks": len(selected),
                "total_dust": total_dust,
                "standalone_dust": standalone_dust,
                "saved_dust": saved_dust,
                "saved_pct": saved_pct,
                "wr_per_1k_dust": wr_per_1k,
                "upper_bound": sol.get("upper_bound"),
                "selected_decks": selected,
                "extra": dict(sol.get("extra") or {}),
            }
        )
    return rows


@st.cache_data(show_spinner=False)
def _compare_solvers_cached(
    dataset_key: tuple[Any, ...],
    budget: int,
    max_decks: int | None,
    own_core: bool,
    solver_seed: int,
    time_limit: float = COMPARE_TIME_LIMIT_SEC,
    mode: str = "standard",
    conquest_lambda: float = 0.0,
    unique_classes: bool = False,
) -> list[dict[str, Any]]:
    """Cached wrapper around compare_solvers."""
    base_instance = _load_base_instance(dataset_key)
    effective_instance = build_effective_instance(
        base_instance,
        budget=budget,
        max_decks=max_decks,
        own_core=own_core,
        mode=mode,
        conquest_lambda=conquest_lambda,
        unique_classes=unique_classes,
    )
    return compare_solvers(
        effective_instance,
        solver_seed=solver_seed,
        time_limit=time_limit,
    )


def _render_progress_html(ratio: float, label: str) -> str:
    """Render a centered overlay progress bar with a bold percentage badge and 0-100% scale."""
    clamped = min(1.0, max(0.0, float(ratio)))
    pct = int(round(clamped * 100.0))
    width_pct = clamped * 100.0
    safe_label = html.escape(label)
    ticks = "".join(f"<span>{t_val}%</span>" for t_val in (0, 25, 50, 75, 100))
    return (
        f'<div style="position:fixed;inset:0;z-index:99999;display:flex;align-items:center;'
        f'justify-content:center;background:rgba(11,15,21,0.55);backdrop-filter:blur(4px);">'
        f'<div style="background:#151C24;border:1px solid #334155;border-radius:12px;'
        f'padding:20px 24px;width:90%;max-width:520px;box-shadow:0 20px 50px rgba(0,0,0,0.65);">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:10px;gap:12px;">'
        f'<span style="font-size:14px;color:#E2E8F0;font-weight:600;">{safe_label}</span>'
        f'<span style="font-size:22px;color:#F59E0B;font-weight:800;font-variant-numeric:tabular-nums;">{pct}%</span>'
        f'</div>'
        f'<div style="width:100%;height:12px;background:#0B0F15;border-radius:999px;overflow:hidden;border:1px solid #1F2937;">'
        f'<div style="width:{width_pct:.1f}%;height:100%;background:linear-gradient(90deg,#D99B26,#F59E0B,#10B981);border-radius:999px;transition:width 0.12s linear;"></div>'
        f'</div>'
        f'<div style="display:flex;justify-content:space-between;margin-top:6px;font-size:11px;color:#94A3B8;font-variant-numeric:tabular-nums;">'
        f'{ticks}'
        f'</div>'
        f'</div>'
        f'</div>'
    )


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1280px;
          }
          .kpi-card {
            background: #151C24;
            border: 1px solid #263140;
            border-radius: 10px;
            padding: 14px 16px;
            min-height: 122px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
          }
          [data-testid="stHorizontalBlock"]:has(.kpi-card) [data-testid="stElementContainer"],
          [data-testid="stHorizontalBlock"]:has(.kpi-card) [data-testid="stMarkdownContainer"] {
            height: 100%;
          }
          .kpi-label {
            font-size: 12px;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 4px;
          }
          .kpi-value {
            font-size: clamp(20px, 2vw, 24px);
            font-weight: 700;
            color: #F1F5F9;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            white-space: nowrap;
          }
          .kpi-sub {
            font-size: 12px;
            color: #94A3B8;
            margin-top: 4px;
            font-variant-numeric: tabular-nums;
            overflow-wrap: break-word;
            word-break: normal;
          }
          .deck-card {
            background: #151C24;
            border: 1px solid #263140;
            border-left: 3px solid #D99B26;
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 8px;
          }
          .status-pill {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            border: 1px solid;
            white-space: nowrap;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.html(get_hs_styles())


def _render_kpi_row(
    instance: dict[str, Any],
    solution: dict[str, Any],
    validation_errors: list[str],
    *,
    lang: str = "ru",
) -> None:
    selected_ids = solution["selected_decks"]
    selected_count = len(selected_ids)
    budget = int(instance["player"]["budget"])
    total_dust = int(solution["total_dust"])
    remaining = budget - total_dust
    total_wr = float(solution["total_winrate"])
    avg_wr = (total_wr / selected_count * 100.0) if selected_count else 0.0
    is_conquest = instance["player"]["mode"] == "conquest"
    if is_conquest:
        goal_label = t(lang, "kpi_conquest_goal_label")
        goal_val = float(objective_value(instance, selected_ids)) if selected_ids else 0.0
        w_mu = worst_matchup(instance, selected_ids) if selected_ids else None
        if w_mu is not None:
            goal_sub = t(lang, "kpi_conquest_goal_sub", total_wr=total_wr, worst=w_mu * 100.0)
        else:
            goal_sub = t(lang, "kpi_conquest_goal_sub_no_mu", total_wr=total_wr, avg_wr=avg_wr)
    else:
        goal_label = t(lang, "kpi_goal_label")
        goal_val = total_wr
        goal_sub = t(lang, "kpi_goal_sub", avg_wr=avg_wr)

    _, saved_dust, saved_pct = _compute_savings(
        instance, selected_ids, total_dust
    )

    max_decks = instance["player"]["max_decks"]
    k_label = str(max_decks) if max_decks is not None else "∞"
    runtime_ms = float(solution["runtime_sec"]) * 1000.0
    is_valid = len(validation_errors) == 0
    valid_color = "#10B981" if is_valid else "#EF4444"
    valid_text = (
        t(lang, "status_valid", status=solution["status"].upper())
        if is_valid
        else t(lang, "status_invalid")
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{goal_label}</div>
              <div class="kpi-value">{goal_val:.3f}</div>
              <div class="kpi-sub">{goal_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{t(lang, "kpi_dust_label")}</div>
              <div class="kpi-value">{total_dust:,}</div>
              <div class="kpi-sub">{t(lang, "kpi_dust_sub", budget=budget, remaining=remaining)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{t(lang, "kpi_saved_label")}</div>
              <div class="kpi-value" style="color: #D99B26;">{saved_dust:,}</div>
              <div class="kpi-sub">{t(lang, "kpi_saved_sub", saved_pct=saved_pct)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{t(lang, "kpi_decks_label")}</div>
              <div class="kpi-value">{selected_count} / {k_label}</div>
              <div class="kpi-sub">
                <span class="status-pill" style="color:{valid_color}; border-color:{valid_color};">{valid_text}</span>
                &nbsp; {runtime_ms:.2f} {t(lang, "ms_unit")}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_portfolio_tab(
    instance: dict[str, Any],
    solution: dict[str, Any],
    *,
    lang: str = "ru",
) -> None:
    cards_meta = instance["cards"]
    owned = instance["player"]["owned_cards"]
    decks_by_id = {d["id"]: d for d in instance["decks"]}
    selected_ids: list[str] = solution["selected_decks"]

    if not selected_ids:
        msg_key = "no_decks_conquest" if instance["player"]["mode"] == "conquest" else "no_decks_selected"
        st.info(t(lang, msg_key))
        return

    card_usage_in_portfolio = Counter(
        cid for did in selected_ids for cid in decks_by_id[did]["cards"]
    )
    is_synthetic = bool(instance.get("meta", {}).get("is_synthetic"))
    visual_index = {} if is_synthetic else load_card_visual_index()
    skins_by_class = {} if is_synthetic else load_class_hero_skins()
    icon_uris = load_class_icon_data_uris()
    class_occurrence: Counter[str] = Counter()

    st.subheader(t(lang, "selected_decks_header", count=len(selected_ids)))
    num_cols = 3
    for row_start in range(0, len(selected_ids), num_cols):
        row_ids = selected_ids[row_start : row_start + num_cols]
        deck_cols = st.columns(num_cols, gap="medium")
        for col_idx, did in enumerate(row_ids):
            deck = decks_by_id[did]
            auto_cost = deck_autonomous_cost(deck, cards_meta, owned)
            shared_cnt = sum(1 for cid in deck["cards"] if card_usage_in_portfolio[cid] >= 2)
            preview_side = "left" if col_idx == 2 else "right"
            card_cls = str(deck.get("card_class", "")).upper()
            class_skins = skins_by_class.get(card_cls) or []
            skin_idx = class_occurrence[card_cls]
            class_occurrence[card_cls] += 1
            hero_bg_url = class_skins[skin_idx % len(class_skins)] if class_skins else None
            with deck_cols[col_idx]:
                st.html(
                    render_deck_html(
                        deck,
                        cards_meta,
                        owned,
                        card_usage_in_portfolio,
                        visual_index,
                        auto_cost=auto_cost,
                        shared_cnt=shared_cnt,
                        preview_side=preview_side,
                        hero_bg_url=hero_bg_url,
                        lang=lang,
                    )
                )
        exp_cols = st.columns(num_cols, gap="medium")
        for col_idx, did in enumerate(row_ids):
            deck = decks_by_id[did]
            with exp_cols[col_idx]:
                with st.expander(t(lang, "deckstring_expander", name=deck["name"])):
                    st.code(deck["deckstring"], language="text")

    if instance.get("matchups"):
        mu_df, worst_opp, worst_val, best_opp, best_val = build_matchup_matrix(
            instance, selected_ids, avg_label=t(lang, "matchup_avg_row")
        )
        if not mu_df.empty:
            st.write("")
            st.subheader(t(lang, "matchup_header"))
            if worst_opp is not None and best_opp is not None and worst_val is not None and best_val is not None:
                st.caption(
                    t(
                        lang,
                        "matchup_worst_caption",
                        opponent=worst_opp,
                        wr=worst_val,
                        best_opp=best_opp,
                        best_wr=best_val,
                    )
                )
            st.html(
                render_matchup_matrix_html(
                    mu_df,
                    icon_uris=icon_uris,
                    worst_opp=worst_opp,
                    best_opp=best_opp,
                    lang=lang,
                )
            )

    st.write("")
    crafted_cards: dict[str, int] = solution["crafted_cards"]
    st.subheader(t(lang, "crafting_list_header", count=len(crafted_cards)))
    if not crafted_cards:
        st.success(t(lang, "no_craft_needed"))
        return

    deck_names_by_card: dict[str, list[str]] = {}
    for did in selected_ids:
        deck_obj = decks_by_id[did]
        for cid in deck_obj["cards"]:
            deck_names_by_card.setdefault(cid, []).append(deck_obj["name"])

    st.html(
        render_crafting_list_html(
            crafted_cards,
            cards_meta,
            card_usage_in_portfolio,
            visual_index,
            deck_names_by_card=deck_names_by_card,
            lang=lang,
        )
    )

    col_card = t(lang, "col_card")
    col_rarity = t(lang, "col_rarity")
    col_class = t(lang, "col_class")
    col_set = t(lang, "col_set")
    col_to_craft = t(lang, "col_to_craft")
    col_unit_cost = t(lang, "col_unit_cost")
    col_total_dust = t(lang, "col_total_dust")
    col_in_decks = t(lang, "col_in_decks")

    craft_rows = []
    for cid, cnt in crafted_cards.items():
        c = cards_meta[cid]
        craft_rows.append(
            {
                col_card: c["name"],
                col_rarity: c["rarity"],
                col_class: c["card_class"],
                col_set: c["set"],
                col_to_craft: cnt,
                col_unit_cost: c["dust_cost"],
                col_total_dust: c["dust_cost"] * cnt,
                col_in_decks: card_usage_in_portfolio.get(cid, 0),
            }
        )
    df_craft = pd.DataFrame(craft_rows).sort_values(
        by=[col_total_dust, col_in_decks, col_card],
        ascending=[False, False, True],
    )
    with st.expander(t(lang, "craft_table_expander")):
        st.dataframe(
            df_craft,
            width="stretch",
            hide_index=True,
            column_config={
                col_unit_cost: st.column_config.NumberColumn(format="%d"),
                col_total_dust: st.column_config.NumberColumn(format="%d"),
                col_in_decks: st.column_config.ProgressColumn(
                    min_value=1,
                    max_value=max(2, len(selected_ids)),
                    format="%d",
                ),
            },
        )


def _render_budget_curve_tab(
    instance: dict[str, Any],
    solver_fn: SolverFn,
    *,
    current_budget: int,
    seed: int,
    lang: str = "ru",
    curve_df: pd.DataFrame | None = None,
) -> None:
    st.subheader(t(lang, "curve_subheader"))
    if curve_df is None:
        curve_df = compute_budget_curve(
            instance,
            solver_fn,
            current_budget=current_budget,
            seed=seed,
        )

    y_col = (
        "objective"
        if instance["player"]["mode"] == "conquest" and "objective" in curve_df.columns
        else "total_winrate"
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve_df["budget"],
            y=curve_df[y_col],
            mode="lines+markers",
            name=t(lang, "curve_trace_name"),
            line={"color": "#D99B26", "width": 3},
            marker={"size": 7, "color": "#F59E0B"},
            customdata=curve_df[["num_decks", "total_dust"]],
            hovertemplate=t(lang, "curve_hover"),
        )
    )
    fig.add_vline(
        x=current_budget,
        line_width=1.5,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text=t(lang, "curve_current_budget", budget=current_budget),
        annotation_position="bottom right",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        margin={"l": 16, "r": 16, "t": 36, "b": 16},
        xaxis_title=t(lang, "curve_xaxis"),
        yaxis_title=t(lang, "curve_yaxis"),
        height=380,
    )
    st.plotly_chart(fig, width="stretch")

    # Show only rows where portfolio changes for a clean breakpoint table
    col_decks = t(lang, "col_decks")
    col_goal_wr = t(lang, "col_goal_wr")
    deck_names_by_id = {d["id"]: d["name"] for d in instance["decks"]}
    breakpoints = curve_df[
        curve_df["selected_decks"] != curve_df["selected_decks"].shift(1)
    ].copy()
    breakpoints[col_decks] = breakpoints["selected_decks"].apply(
        lambda ids: ", ".join(deck_names_by_id.get(did, did) for did in ids) if ids else "—"
    )
    breakpoints[col_goal_wr] = breakpoints["total_winrate"].round(3)
    st.markdown(f"**{t(lang, 'breakpoints_title')}**")
    st.dataframe(
        breakpoints[["budget", "num_decks", "total_dust", col_goal_wr, col_decks]].rename(
            columns={
                "budget": t(lang, "col_budget"),
                "num_decks": t(lang, "col_num_decks"),
                "total_dust": t(lang, "col_spent_dust"),
            }
        ),
        width="stretch",
        hide_index=True,
    )


def _render_dataset_tab(
    instance: dict[str, Any],
    solution: dict[str, Any],
    *,
    lang: str = "ru",
) -> None:
    cards_meta = instance["cards"]
    owned = instance["player"]["owned_cards"]
    selected_set = set(solution["selected_decks"])

    col_name = t(lang, "ds_col_name")
    col_class = t(lang, "ds_col_class")
    col_wr = t(lang, "ds_col_wr")
    col_auto_cost = t(lang, "ds_col_auto_cost")
    col_cards = t(lang, "ds_col_cards")
    col_status = t(lang, "ds_col_status")
    status_selected = t(lang, "ds_status_selected")
    status_not_selected = t(lang, "ds_status_not_selected")

    rows = []
    for deck in instance["decks"]:
        cost = deck_autonomous_cost(deck, cards_meta, owned)
        rows.append(
            {
                "id": deck["id"],
                col_name: deck["name"],
                col_class: deck["card_class"],
                col_wr: round(float(deck["winrate"]) * 100.0, 2),
                col_auto_cost: cost,
                col_cards: sum(deck["cards"].values()),
                col_status: status_selected if deck["id"] in selected_set else status_not_selected,
            }
        )
    df = pd.DataFrame(rows)

    fig = go.Figure()
    for status_label, color, symbol in (
        (status_not_selected, "#64748B", "circle"),
        (status_selected, "#D99B26", "diamond"),
    ):
        sub = df[df[col_status] == status_label]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[col_auto_cost],
                y=sub[col_wr],
                mode="markers",
                name=status_label,
                marker={"size": 11 if status_label == status_selected else 8, "color": color, "symbol": symbol},
                text=sub[col_name],
                customdata=sub[[col_class, col_cards]],
                hovertemplate=t(lang, "ds_hover"),
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        margin={"l": 16, "r": 16, "t": 32, "b": 16},
        xaxis_title=t(lang, "ds_xaxis"),
        yaxis_title=t(lang, "ds_yaxis"),
        height=360,
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        df[[col_name, col_class, col_wr, col_auto_cost, col_cards, col_status]].sort_values(
            by=[col_status, col_wr], ascending=[True, False]
        ),
        width="stretch",
        hide_index=True,
    )


def _format_solver_details(row: dict[str, Any]) -> str:
    extra = row.get("extra") or {}
    parts: list[str] = []
    if row.get("upper_bound") is not None:
        parts.append(f"UB={float(row['upper_bound']):.3f}")
    if "subsets_checked" in extra:
        parts.append(f"subsets={int(extra['subsets_checked']):,}")
    if "nodes_visited" in extra:
        parts.append(f"nodes={int(extra['nodes_visited']):,}")
    if "nodes_pruned" in extra:
        parts.append(f"pruned={int(extra['nodes_pruned']):,}")
    if "iterations" in extra:
        parts.append(f"iters={int(extra['iterations']):,}")
    if "improvements" in extra:
        parts.append(f"impr={int(extra['improvements']):,}")
    if "worst_matchup" in extra and extra["worst_matchup"] is not None:
        parts.append(f"worst_mu={float(extra['worst_matchup']) * 100.0:.1f}%")
    if "shadow_price_dust" in extra and extra["shadow_price_dust"] is not None:
        parts.append(f"shadow={float(extra['shadow_price_dust']) * 1000.0:.4f}/1k")
    if "mip_gap" in extra and extra["mip_gap"] is not None:
        parts.append(f"mip_gap={float(extra['mip_gap']):.2e}")
    return " · ".join(parts) if parts else "—"


def _log_ticks(low: float, high: float) -> tuple[list[float], list[str]]:
    candidates = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
    vals = [v for v in candidates if low <= v <= high]
    if not vals:
        vals = [1.0, 10.0]
    labels = [f"{v:g}" for v in vals]
    return vals, labels


def _render_compare_tab(
    instance: dict[str, Any],
    compare_rows: list[dict[str, Any]],
    *,
    current_solver: str,
    lang: str = "ru",
    time_limit: float = COMPARE_TIME_LIMIT_SEC,
) -> None:
    st.subheader(t(lang, "compare_subheader"))
    st.caption(t(lang, "compare_caption", limit=time_limit))

    if not compare_rows:
        return

    is_conquest = instance["player"]["mode"] == "conquest"
    metric_key = "objective" if is_conquest else "total_winrate"
    kpi_best_label = t(lang, "cmp_kpi_best_obj" if is_conquest else "cmp_kpi_best_wr")
    chart_q_title = t(lang, "cmp_chart_quality_conquest_title" if is_conquest else "cmp_chart_quality_title")
    chart_q_yaxis = t(lang, "cmp_chart_quality_conquest_yaxis" if is_conquest else "cmp_chart_quality_yaxis")

    best_wr = max(r.get(metric_key, r["total_winrate"]) for r in compare_rows)
    best_row = max(compare_rows, key=lambda r: (r.get(metric_key, r["total_winrate"]), -r["runtime_ms"]))
    fastest_row = min(compare_rows, key=lambda r: r["runtime_ms"])
    lp_row = next((r for r in compare_rows if r["solver"] == "lp"), None)
    lp_ub = lp_row.get("upper_bound") if lp_row else None
    lp_shadow = (lp_row.get("extra") or {}).get("shadow_price_dust") if lp_row else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{kpi_best_label}</div>
              <div class="kpi-value">{best_wr:.3f}</div>
              <div class="kpi-sub">{t(lang, "cmp_kpi_best_wr_sub", solver=SHORT_SOLVER_LABELS.get(best_row["solver"], best_row["label"]), dust=best_row["total_dust"])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{t(lang, "cmp_kpi_fastest")}</div>
              <div class="kpi-value">{fastest_row["runtime_ms"]:.2f} {t(lang, "ms_unit")}</div>
              <div class="kpi-sub">{t(lang, "cmp_kpi_fastest_sub", solver=SHORT_SOLVER_LABELS.get(fastest_row["solver"], fastest_row["label"]), wr=fastest_row["total_winrate"])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        if lp_ub is not None:
            ub_val = f"{float(lp_ub):.3f}"
            gap_pct = ((float(lp_ub) - best_wr) / float(lp_ub) * 100.0) if float(lp_ub) > 0 else 0.0
            ub_sub = t(lang, "cmp_kpi_lp_ub_sub", gap=max(0.0, gap_pct))
        else:
            ub_val = "—"
            ub_sub = t(lang, "cmp_kpi_lp_ub_na")
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{t(lang, "cmp_kpi_lp_ub")}</div>
              <div class="kpi-value" style="color:#38BDF8;">{ub_val}</div>
              <div class="kpi-sub">{ub_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        if lp_shadow is not None:
            per_1k = float(lp_shadow) * 1000.0
            shadow_val = f"{per_1k:.4f}"
            shadow_sub = (
                t(lang, "cmp_kpi_shadow_sub", per_1k=per_1k)
                if per_1k > 1e-9
                else t(lang, "cmp_kpi_shadow_zero")
            )
        else:
            shadow_val = "—"
            shadow_sub = t(lang, "cmp_kpi_lp_ub_na")
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{t(lang, "cmp_kpi_shadow")}</div>
              <div class="kpi-value" style="color:#D99B26;">{shadow_val}</div>
              <div class="kpi-sub">{shadow_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    ordered = sorted(compare_rows, key=lambda r: (-r.get(metric_key, r["total_winrate"]), r["runtime_ms"]))
    short_labels = [SHORT_SOLVER_LABELS.get(r["solver"], r["label"]) for r in ordered]
    full_labels = [r["label"] for r in ordered]
    wrs = [r.get(metric_key, r["total_winrate"]) for r in ordered]
    times = [max(r["runtime_ms"], 0.05) for r in ordered]
    bar_colors = [
        "#D99B26" if r["solver"] == current_solver else ("#10B981" if r["status"] == "optimal" else "#38BDF8")
        for r in ordered
    ]

    min_t = min(times)
    max_t = max(times)

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        fig_wr = go.Figure(
            go.Bar(
                x=short_labels,
                y=wrs,
                marker_color=bar_colors,
                text=[f"{w:.3f}" for w in wrs],
                textposition="inside",
                insidetextanchor="end",
                textfont={"color": "#0B0F15", "size": 12},
                customdata=full_labels,
                hovertemplate="<b>%{customdata}</b><br>∑ WR: %{y:.3f}<extra></extra>",
            )
        )
        if lp_ub is not None:
            fig_wr.add_hline(
                y=float(lp_ub),
                line_width=1.5,
                line_dash="dash",
                line_color="#38BDF8",
                annotation_text=t(lang, "cmp_chart_lp_ub_line", ub=float(lp_ub)),
                annotation_position="top right",
                annotation_yshift=6,
                annotation_bgcolor="rgba(14, 19, 24, 0.85)",
                annotation_font={"color": "#38BDF8", "size": 11},
            )
        y_top = max([*wrs, float(lp_ub) if lp_ub is not None else 0.0, 0.1]) * 1.24
        fig_wr.update_layout(
            title=chart_q_title,
            template="plotly_dark",
            paper_bgcolor="#0E1318",
            plot_bgcolor="#151C24",
            margin={"l": 16, "r": 16, "t": 48, "b": 24},
            xaxis={"tickangle": 0, "automargin": True},
            yaxis_title=chart_q_yaxis,
            yaxis_range=[0, y_top],
            height=340,
            showlegend=False,
        )
        st.plotly_chart(fig_wr, width="stretch")

    with c_right:
        time_ordered = sorted(compare_rows, key=lambda r: r["runtime_ms"])
        t_colors = [
            "#D99B26" if r["solver"] == current_solver else ("#10B981" if r["status"] == "optimal" else "#38BDF8")
            for r in time_ordered
        ]
        t_vals = [max(r["runtime_ms"], 0.05) for r in time_ordered]
        x_low = min_t * 0.55
        x_high = max_t * 5.5
        t_ticks, t_tick_text = _log_ticks(x_low, x_high)
        fig_time = go.Figure(
            go.Bar(
                x=t_vals,
                y=[SHORT_SOLVER_LABELS.get(r["solver"], r["label"]) for r in time_ordered],
                orientation="h",
                marker_color=t_colors,
                text=[f"{r['runtime_ms']:.2f} {t(lang, 'ms_unit')}" for r in time_ordered],
                textposition="outside",
                cliponaxis=False,
                customdata=[r["label"] for r in time_ordered],
                hovertemplate="<b>%{customdata}</b><br>%{x:.2f} ms<extra></extra>",
            )
        )
        fig_time.update_layout(
            title=t(lang, "cmp_chart_time_title"),
            template="plotly_dark",
            paper_bgcolor="#0E1318",
            plot_bgcolor="#151C24",
            margin={"l": 16, "r": 24, "t": 48, "b": 24},
            xaxis={
                "title": t(lang, "cmp_chart_time_xaxis"),
                "type": "log",
                "range": [math.log10(x_low), math.log10(x_high)],
                "tickvals": t_ticks,
                "ticktext": t_tick_text,
            },
            yaxis={"automargin": True},
            height=340,
            showlegend=False,
        )
        st.plotly_chart(fig_time, width="stretch")

    # Sort by runtime ascending so staggered top/bottom positions separate adjacent points cleanly.
    scatter_rows = sorted(compare_rows, key=lambda r: r["runtime_ms"])
    s_times = [max(r["runtime_ms"], 0.05) for r in scatter_rows]
    s_wrs = [r.get(metric_key, r["total_winrate"]) for r in scatter_rows]
    s_colors = [
        "#D99B26" if r["solver"] == current_solver else ("#10B981" if r["status"] == "optimal" else "#38BDF8")
        for r in scatter_rows
    ]
    s_short = [SHORT_SOLVER_LABELS.get(r["solver"], r["label"]) for r in scatter_rows]
    s_full = [r["label"] for r in scatter_rows]
    s_gaps = [
        ((best_wr - r.get(metric_key, r["total_winrate"])) / best_wr * 100.0) if best_wr > 0 else 0.0
        for r in scatter_rows
    ]

    min_wr = min(s_wrs)
    max_wr = max(s_wrs)
    wr_span = max(max_wr - min_wr, 0.2)
    s_positions: list[str] = []
    top_band_toggle = False
    for r in scatter_rows:
        if r.get(metric_key, r["total_winrate"]) >= max_wr - 0.05:
            s_positions.append("bottom center" if not top_band_toggle else "top center")
            top_band_toggle = not top_band_toggle
        else:
            s_positions.append("top right")

    sx_low = min_t * 0.35
    sx_high = max_t * 3.8
    s_ticks, s_tick_text = _log_ticks(sx_low, sx_high)

    fig_tradeoff = go.Figure(
        go.Scatter(
            x=s_times,
            y=s_wrs,
            mode="markers+text",
            text=s_short,
            textposition=s_positions,
            cliponaxis=False,
            marker={"size": 12, "color": s_colors, "line": {"width": 1, "color": "#F8FAFC"}},
            customdata=[
                [r["total_dust"], r["saved_dust"], r["saved_pct"], gap, full]
                for r, gap, full in zip(scatter_rows, s_gaps, s_full)
            ],
            hovertemplate=t(lang, "cmp_chart_tradeoff_hover").replace("%{text}", "%{customdata[4]}"),
        )
    )
    fig_tradeoff.update_layout(
        title=t(lang, "cmp_chart_tradeoff_title"),
        template="plotly_dark",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        margin={"l": 16, "r": 24, "t": 48, "b": 24},
        xaxis={
            "title": t(lang, "cmp_chart_tradeoff_xaxis"),
            "type": "log",
            "range": [math.log10(sx_low), math.log10(sx_high)],
            "tickvals": s_ticks,
            "ticktext": s_tick_text,
        },
        yaxis={
            "title": t(lang, "cmp_chart_tradeoff_yaxis"),
            "range": [min_wr - wr_span * 0.32, max_wr + wr_span * 0.42],
        },
        height=330,
        showlegend=False,
    )
    st.plotly_chart(fig_tradeoff, width="stretch")

    col_solver = t(lang, "cmp_col_solver")
    col_status = t(lang, "cmp_col_status")
    col_wr = t(lang, "cmp_col_wr")
    col_obj = t(lang, "cmp_col_obj")
    col_worst_mu = t(lang, "cmp_col_worst_mu")
    col_gap = t(lang, "cmp_col_gap")
    col_time = t(lang, "cmp_col_time_ms")
    col_decks = t(lang, "cmp_col_decks")
    col_dust = t(lang, "cmp_col_dust")
    col_saved = t(lang, "cmp_col_saved_dust")
    col_saved_pct = t(lang, "cmp_col_saved_pct")
    col_details = t(lang, "cmp_col_details")

    table_rows = []
    for r in ordered:
        metric_val = float(r.get(metric_key, r["total_winrate"]))
        gap_pct = ((best_wr - metric_val) / best_wr * 100.0) if best_wr > 0 else 0.0
        status_badge = r["status"].upper() if r["is_valid"] else "INVALID"
        row_dict: dict[str, Any] = {
            col_solver: SHORT_SOLVER_LABELS.get(r["solver"], r["label"]),
            col_status: status_badge,
            col_wr: float(r["total_winrate"]),
        }
        if is_conquest:
            row_dict[col_obj] = float(r.get("objective", r["total_winrate"]))
            w_mu = r.get("worst_matchup")
            row_dict[col_worst_mu] = (float(w_mu) * 100.0) if w_mu is not None else None
        row_dict.update(
            {
                col_gap: max(0.0, float(gap_pct)),
                col_time: float(r["runtime_ms"]),
                col_decks: int(r["num_decks"]),
                col_dust: int(r["total_dust"]),
                col_saved: int(r["saved_dust"]),
                col_saved_pct: float(r["saved_pct"]),
                col_details: _format_solver_details(r),
            }
        )
        table_rows.append(row_dict)
    st.markdown(f"**{t(lang, 'cmp_table_title')}**")
    col_cfg: dict[str, Any] = {
        col_wr: st.column_config.NumberColumn(format="%.3f"),
        col_gap: st.column_config.NumberColumn(format="%.2f%%"),
        col_time: st.column_config.NumberColumn(format="%.2f"),
        col_decks: st.column_config.NumberColumn(format="%d"),
        col_dust: st.column_config.NumberColumn(format="%d"),
        col_saved: st.column_config.NumberColumn(format="%d"),
        col_saved_pct: st.column_config.NumberColumn(format="%.1f%%"),
    }
    if is_conquest:
        col_cfg[col_obj] = st.column_config.NumberColumn(format="%.3f")
        col_cfg[col_worst_mu] = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        column_config=col_cfg,
    )


def main() -> None:
    st.set_page_config(
        page_title="Hearthstone SUKP Optimizer",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    solvers = discover_solvers()

    with st.sidebar:
        st.session_state.setdefault("ui_lang", "ru")
        flag_col_ru, flag_col_en = st.columns(2, gap="small")
        with flag_col_ru:
            if st.button(
                "RU",
                key="lang_ru",
                width="stretch",
                type="primary" if st.session_state["ui_lang"] == "ru" else "secondary",
                help="Русский",
            ):
                st.session_state["ui_lang"] = "ru"
                st.session_state.pop("main_tabs_ru", None)
                st.rerun()
        with flag_col_en:
            if st.button(
                "EN",
                key="lang_en",
                width="stretch",
                type="primary" if st.session_state["ui_lang"] == "en" else "secondary",
                help="English",
            ):
                st.session_state["ui_lang"] = "en"
                st.session_state.pop("main_tabs_en", None)
                st.rerun()
        lang = st.session_state["ui_lang"]

        st.header(t(lang, "sidebar_header"))
        st.session_state.setdefault("dataset_mode", "real")
        real_label = t(lang, "dataset_real")
        syn_label = t(lang, "dataset_synthetic")
        selected_label = st.radio(
            t(lang, "dataset_source"),
            options=(real_label, syn_label),
            index=0 if st.session_state["dataset_mode"] == "real" else 1,
        )
        dataset_choice = "real" if selected_label == real_label else "synthetic"
        st.session_state["dataset_mode"] = dataset_choice

        if dataset_choice == "real":
            if not META_SNAPSHOT_PATH.exists():
                st.error(t(lang, "file_not_found", path=META_SNAPSHOT_PATH))
                st.stop()
            dataset_key: tuple[Any, ...] = (
                "real",
                str(META_SNAPSHOT_PATH),
                META_SNAPSHOT_PATH.stat().st_mtime_ns,
            )
            own_core = st.checkbox(
                t(lang, "own_core"),
                value=True,
                key="opt_own_core",
            )
        else:
            syn_decks = st.slider(
                t(lang, "syn_decks"), min_value=10, max_value=60, value=25, step=5, key="opt_syn_decks"
            )
            syn_cards = st.slider(
                t(lang, "syn_cards"), min_value=150, max_value=500, value=250, step=25, key="opt_syn_cards"
            )
            syn_profile = st.selectbox(
                t(lang, "syn_profile"), options=("beginner", "mid", "veteran"), index=1, key="opt_syn_profile"
            )
            syn_seed = int(
                st.number_input(t(lang, "syn_seed"), min_value=0, max_value=999999, value=42, step=1, key="opt_syn_seed")
            )
            dataset_key = ("synthetic", syn_decks, syn_cards, syn_profile, syn_seed)
            own_core = True

        st.divider()
        st.session_state.setdefault("opt_mode_choice", "standard")
        std_mode_label = t(lang, "mode_standard")
        conq_mode_label = t(lang, "mode_conquest")
        selected_mode_label = st.radio(
            t(lang, "mode_label"),
            options=(std_mode_label, conq_mode_label),
            index=0 if st.session_state["opt_mode_choice"] == "standard" else 1,
        )
        mode = "standard" if selected_mode_label == std_mode_label else "conquest"
        st.session_state["opt_mode_choice"] = mode

        unique_classes = st.checkbox(
            t(lang, "unique_classes_label"),
            value=False,
            help=t(lang, "unique_classes_help"),
            key="opt_unique_classes",
        )

        budget = st.slider(
            t(lang, "dust_budget"), min_value=0, max_value=30000, value=12000, step=200, key="opt_budget"
        )
        if mode == "conquest":
            max_decks: int | None = st.slider(
                t(lang, "exact_decks"), min_value=1, max_value=10, value=3, step=1, key="opt_max_decks"
            )
            conquest_lambda = st.slider(
                t(lang, "conquest_lambda_label"),
                min_value=0.0,
                max_value=5.0,
                value=1.0,
                step=0.25,
                help=t(lang, "conquest_lambda_help"),
                key="opt_conquest_lambda",
            )
        else:
            unlimited_decks = st.checkbox(t(lang, "unlimited_decks"), value=False, key="opt_unlimited_decks")
            max_decks = None if unlimited_decks else st.slider(
                t(lang, "max_decks"), min_value=1, max_value=10, value=3, step=1, key="opt_max_decks"
            )
            conquest_lambda = 0.0

        st.divider()
        solver_name = st.selectbox(
            t(lang, "solver_label"),
            options=list(solvers.keys()),
            format_func=lambda k: SOLVER_LABELS.get(k, k),
            key="opt_solver_name",
        )
        solver_seed = int(
            st.number_input(t(lang, "solver_seed"), min_value=0, max_value=999999, value=42, step=1, key="opt_solver_seed")
        )

    solver_fn = solvers[solver_name]
    solve_cache: dict[Any, Any] = st.session_state.setdefault("_cache_solve", {})
    curve_cache: dict[Any, Any] = st.session_state.setdefault("_cache_curve", {})
    compare_cache: dict[Any, Any] = st.session_state.setdefault("_cache_compare", {})

    solve_key = (
        dataset_key,
        budget,
        max_decks,
        own_core,
        mode,
        conquest_lambda,
        unique_classes,
        solver_name,
        solver_seed,
    )
    curve_key = solve_key
    compare_key = (
        dataset_key,
        budget,
        max_decks,
        own_core,
        mode,
        conquest_lambda,
        unique_classes,
        solver_seed,
    )

    need_solve = solve_key not in solve_cache
    need_curve = curve_key not in curve_cache
    need_compare = compare_key not in compare_cache

    if need_solve or need_curve or need_compare:
        base_instance = _load_base_instance(dataset_key)
        eff_inst = build_effective_instance(
            base_instance,
            budget=budget,
            max_decks=max_decks,
            own_core=own_core,
            mode=mode,
            conquest_lambda=conquest_lambda,
            unique_classes=unique_classes,
        )
        total_weight = (10.0 if need_solve else 0.0) + (40.0 if need_curve else 0.0) + (50.0 if need_compare else 0.0)
        done_weight = 0.0
        progress_slot = st.empty()

        def _update_progress(current_done: float, label: str) -> None:
            ratio = min(1.0, max(0.0, current_done / total_weight)) if total_weight > 0 else 1.0
            progress_slot.html(_render_progress_html(ratio, label))

        if need_solve:
            _update_progress(
                done_weight,
                t(lang, "progress_solve", solver=SHORT_SOLVER_LABELS.get(solver_name, solver_name)),
            )
            solution = solver_fn(eff_inst, seed=solver_seed)
            validation_errors = validate_solution(eff_inst, solution)
            _cache_put(solve_cache, solve_key, (eff_inst, solution, validation_errors))
            done_weight += 10.0

        if need_curve:
            curve_base = done_weight

            def _on_curve_step(step: int, total: int, step_budget: int) -> None:
                cur_done = curve_base + 40.0 * ((step - 1) / max(1, total))
                _update_progress(
                    cur_done,
                    t(lang, "progress_curve", step=step, total=total, budget=step_budget),
                )

            curve_df = compute_budget_curve(
                eff_inst,
                solver_fn,
                current_budget=budget,
                seed=solver_seed,
                on_progress=_on_curve_step,
            )
            _cache_put(curve_cache, curve_key, curve_df)
            done_weight += 40.0

        if need_compare:
            compare_base = done_weight

            def _on_compare_step(step: int, total: int, cmp_solver: str) -> None:
                cur_done = compare_base + 50.0 * ((step - 1) / max(1, total))
                _update_progress(
                    cur_done,
                    t(
                        lang,
                        "progress_compare",
                        solver=SHORT_SOLVER_LABELS.get(cmp_solver, cmp_solver),
                        step=step,
                        total=total,
                    ),
                )

            compare_rows = compare_solvers(
                eff_inst,
                solver_seed=solver_seed,
                on_progress=_on_compare_step,
            )
            _cache_put(compare_cache, compare_key, compare_rows)
            done_weight += 50.0

        progress_slot.empty()

    effective_instance, solution, validation_errors = solve_cache[solve_key]
    curve_df = curve_cache[curve_key]
    compare_rows = compare_cache[compare_key]

    st.title(t(lang, "app_title"))
    meta = effective_instance["meta"]
    st.caption(
        t(
            lang,
            "app_caption",
            source=meta.get("source", "—"),
            date=meta.get("date", "—"),
            num_decks=len(effective_instance["decks"]),
            num_cards=len(effective_instance["cards"]),
            solver=SOLVER_LABELS.get(solver_name, solver_name),
        )
    )

    if validation_errors:
        st.error(t(lang, "validation_error") + "\n" + "\n".join(f"- {err}" for err in validation_errors))

    _render_kpi_row(effective_instance, solution, validation_errors, lang=lang)
    st.write("")

    tab_ids = ("portfolio", "curve", "dataset", "compare")
    tab_labels = [
        t(lang, "tab_portfolio"),
        t(lang, "tab_curve"),
        t(lang, "tab_dataset"),
        t(lang, "tab_compare"),
    ]
    label_to_id = dict(zip(tab_labels, tab_ids))
    id_to_label = dict(zip(tab_ids, tab_labels))

    st.session_state.setdefault("active_tab", "portfolio")
    tabs_key = f"main_tabs_{lang}"

    def _sync_active_tab(widget_key: str, mapping: dict[str, str]) -> None:
        selected = st.session_state.get(widget_key)
        if selected in mapping:
            st.session_state["active_tab"] = mapping[selected]

    tab_portfolio, tab_curve, tab_dataset, tab_compare = st.tabs(
        tab_labels,
        default=id_to_label[st.session_state["active_tab"]],
        key=tabs_key,
        on_change=_sync_active_tab,
        args=(tabs_key, label_to_id),
    )
    with tab_portfolio:
        _render_portfolio_tab(effective_instance, solution, lang=lang)
    with tab_curve:
        _render_budget_curve_tab(
            effective_instance,
            solver_fn,
            current_budget=budget,
            seed=solver_seed,
            lang=lang,
            curve_df=curve_df,
        )
    with tab_dataset:
        _render_dataset_tab(effective_instance, solution, lang=lang)
    with tab_compare:
        _render_compare_tab(
            effective_instance,
            compare_rows,
            current_solver=solver_name,
            lang=lang,
        )


if __name__ == "__main__":
    main()

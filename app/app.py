"""Interactive Streamlit dashboard for Hearthstone Deck Portfolio Optimization (SUKP)."""

from __future__ import annotations

import copy
import importlib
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
        render_crafting_list_html,
        render_deck_html,
    )
    from app.i18n import t  # noqa: E402
except ModuleNotFoundError:
    from hs_ui import (  # noqa: E402
        get_hs_styles,
        load_card_visual_index,
        render_crafting_list_html,
        render_deck_html,
    )
    from i18n import t  # noqa: E402
from src.core.schema import load_instance  # noqa: E402
from src.core.validator import validate_solution  # noqa: E402
from src.data.generator import generate_instance  # noqa: E402
from src.solvers.greedy import solve as greedy_solve  # noqa: E402

SolverFn = Callable[..., dict[str, Any]]

META_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "processed" / "meta_snapshot.json"

SOLVER_LABELS: dict[str, str] = {
    "greedy": "Greedy (Heap SUKP Baseline)",
    "milp": "MILP (Exact Reference)",
    "lp": "LP Relaxation (Upper Bound)",
    "brute_force": "Brute Force (Exact)",
    "bnb": "Branch & Bound (Exact)",
    "sa": "Simulated Annealing",
    "ga": "Genetic Algorithm",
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
) -> dict[str, Any]:
    """Return a non-mutated copy of base_instance with sidebar player overrides."""
    inst = copy.deepcopy(base_instance)
    inst["player"]["budget"] = int(budget)
    inst["player"]["max_decks"] = max_decks
    if not own_core:
        cards = inst["cards"]
        inst["player"]["owned_cards"] = {
            cid: cnt
            for cid, cnt in inst["player"]["owned_cards"].items()
            if cards.get(cid, {}).get("set") != "CORE"
        }
    return inst


def compute_budget_curve(
    base_instance: dict[str, Any],
    solver_fn: SolverFn,
    *,
    current_budget: int,
    seed: int,
    steps: int = 20,
) -> pd.DataFrame:
    """Evaluate solver across a range of budgets to plot Budget -> Winrate."""
    max_budget = max(24000, int(current_budget * 1.4))
    step_size = max(200, (max_budget // steps // 200) * 200 or 200)
    budgets = sorted({*range(0, max_budget + 1, step_size), current_budget})

    rows: list[dict[str, Any]] = []
    for b in budgets:
        inst = copy.deepcopy(base_instance)
        inst["player"]["budget"] = b
        sol = solver_fn(inst, seed=seed)
        rows.append(
            {
                "budget": b,
                "total_winrate": float(sol["total_winrate"]),
                "total_dust": int(sol["total_dust"]),
                "num_decks": len(sol["selected_decks"]),
                "selected_decks": tuple(sol["selected_decks"]),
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
    )


@st.cache_data(show_spinner=False)
def _solve_cached(
    dataset_key: tuple[Any, ...],
    budget: int,
    max_decks: int | None,
    own_core: bool,
    solver_name: str,
    solver_seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    base_instance = _load_base_instance(dataset_key)
    effective_instance = build_effective_instance(
        base_instance,
        budget=budget,
        max_decks=max_decks,
        own_core=own_core,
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
) -> pd.DataFrame:
    base_instance = _load_base_instance(dataset_key)
    effective_instance = build_effective_instance(
        base_instance,
        budget=current_budget,
        max_decks=max_decks,
        own_core=own_core,
    )
    solver_fn = discover_solvers()[solver_name]
    return compute_budget_curve(
        effective_instance,
        solver_fn,
        current_budget=current_budget,
        seed=solver_seed,
        steps=steps,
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
            min-height: 112px;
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
    selected_count = len(solution["selected_decks"])
    budget = int(instance["player"]["budget"])
    total_dust = int(solution["total_dust"])
    remaining = budget - total_dust
    total_wr = float(solution["total_winrate"])
    avg_wr = (total_wr / selected_count * 100.0) if selected_count else 0.0

    decks_by_id = {d["id"]: d for d in instance["decks"]}
    cards_meta = instance["cards"]
    owned = instance["player"]["owned_cards"]
    standalone_dust = sum(
        deck_autonomous_cost(decks_by_id[did], cards_meta, owned)
        for did in solution["selected_decks"]
        if did in decks_by_id
    )
    saved_dust = max(0, standalone_dust - total_dust)
    saved_pct = (saved_dust / standalone_dust * 100.0) if standalone_dust > 0 else 0.0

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
              <div class="kpi-label">{t(lang, "kpi_goal_label")}</div>
              <div class="kpi-value">{total_wr:.3f}</div>
              <div class="kpi-sub">{t(lang, "kpi_goal_sub", avg_wr=avg_wr)}</div>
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
        st.info(t(lang, "no_decks_selected"))
        return

    card_usage_in_portfolio = Counter(
        cid for did in selected_ids for cid in decks_by_id[did]["cards"]
    )
    visual_index = {} if instance.get("meta", {}).get("is_synthetic") else load_card_visual_index()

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
                        lang=lang,
                    )
                )
        exp_cols = st.columns(num_cols, gap="medium")
        for col_idx, did in enumerate(row_ids):
            deck = decks_by_id[did]
            with exp_cols[col_idx]:
                with st.expander(t(lang, "deckstring_expander", name=deck["name"])):
                    st.code(deck["deckstring"], language="text")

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

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve_df["budget"],
            y=curve_df["total_winrate"],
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
        budget = st.slider(
            t(lang, "dust_budget"), min_value=0, max_value=30000, value=12000, step=200, key="opt_budget"
        )
        unlimited_decks = st.checkbox(t(lang, "unlimited_decks"), value=False, key="opt_unlimited_decks")
        max_decks = None if unlimited_decks else st.slider(
            t(lang, "max_decks"), min_value=1, max_value=10, value=3, step=1, key="opt_max_decks"
        )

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

    effective_instance, solution, validation_errors = _solve_cached(
        dataset_key,
        budget,
        max_decks,
        own_core,
        solver_name,
        solver_seed,
    )
    solver_fn = solvers[solver_name]
    curve_df = _budget_curve_cached(
        dataset_key,
        budget,
        max_decks,
        own_core,
        solver_name,
        solver_seed,
    )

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

    tab_ids = ("portfolio", "curve", "dataset")
    tab_labels = [t(lang, "tab_portfolio"), t(lang, "tab_curve"), t(lang, "tab_dataset")]
    label_to_id = dict(zip(tab_labels, tab_ids))
    id_to_label = dict(zip(tab_ids, tab_labels))

    st.session_state.setdefault("active_tab", "portfolio")
    tabs_key = f"main_tabs_{lang}"

    def _sync_active_tab(widget_key: str, mapping: dict[str, str]) -> None:
        selected = st.session_state.get(widget_key)
        if selected in mapping:
            st.session_state["active_tab"] = mapping[selected]

    tab_portfolio, tab_curve, tab_dataset = st.tabs(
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


if __name__ == "__main__":
    main()

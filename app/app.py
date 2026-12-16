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
except ModuleNotFoundError:
    from hs_ui import (  # noqa: E402
        get_hs_styles,
        load_card_visual_index,
        render_crafting_list_html,
        render_deck_html,
    )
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
) -> None:
    selected_count = len(solution["selected_decks"])
    budget = int(instance["player"]["budget"])
    total_dust = int(solution["total_dust"])
    remaining = budget - total_dust
    total_wr = float(solution["total_winrate"])
    avg_wr = (total_wr / selected_count * 100.0) if selected_count else 0.0

    saved_dust = int(solution.get("extra", {}).get("dust_saved_by_sharing", 0))
    standalone_dust = int(solution.get("extra", {}).get("standalone_dust", total_dust))
    saved_pct = (saved_dust / standalone_dust * 100.0) if standalone_dust > 0 else 0.0

    max_decks = instance["player"]["max_decks"]
    k_label = str(max_decks) if max_decks is not None else "∞"
    runtime_ms = float(solution["runtime_sec"]) * 1000.0
    is_valid = len(validation_errors) == 0
    valid_color = "#10B981" if is_valid else "#EF4444"
    valid_text = f"VALID · {solution['status'].upper()}" if is_valid else "INVALID"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Цель SUKP (∑ WR)</div>
              <div class="kpi-value">{total_wr:.3f}</div>
              <div class="kpi-sub">Средний WR колод: {avg_wr:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Потрачено пыли</div>
              <div class="kpi-value">{total_dust:,}</div>
              <div class="kpi-sub">Бюджет: {budget:,} · Остаток: {remaining:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Экономия на общих картах</div>
              <div class="kpi-value" style="color: #D99B26;">{saved_dust:,}</div>
              <div class="kpi-sub">{saved_pct:.1f}% от цены без пересечений</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">Колоды и статус</div>
              <div class="kpi-value">{selected_count} / {k_label}</div>
              <div class="kpi-sub">
                <span class="status-pill" style="color:{valid_color}; border-color:{valid_color};">{valid_text}</span>
                &nbsp; {runtime_ms:.2f} мс
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_portfolio_tab(
    instance: dict[str, Any],
    solution: dict[str, Any],
) -> None:
    cards_meta = instance["cards"]
    owned = instance["player"]["owned_cards"]
    decks_by_id = {d["id"]: d for d in instance["decks"]}
    selected_ids: list[str] = solution["selected_decks"]

    if not selected_ids:
        st.info(
            "При текущем бюджете и ограничениях ни одна колода не выбрана. "
            "Увеличьте бюджет пыли в боковой панели (для реального снимка минимум — 3 540 пыли)."
        )
        return

    card_usage_in_portfolio = Counter(
        cid for did in selected_ids for cid in decks_by_id[did]["cards"]
    )
    visual_index = load_card_visual_index()

    st.subheader(f"Выбранные колоды ({len(selected_ids)})")
    num_cols = min(3, len(selected_ids))
    deck_cols = st.columns(num_cols, gap="medium")
    for idx, did in enumerate(selected_ids):
        deck = decks_by_id[did]
        auto_cost = deck_autonomous_cost(deck, cards_meta, owned)
        shared_cnt = sum(1 for cid in deck["cards"] if card_usage_in_portfolio[cid] >= 2)
        col_idx = idx % num_cols
        preview_side = "left" if (num_cols > 1 and col_idx == num_cols - 1) else "right"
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
                )
            )
            with st.expander(f"Deckstring: {deck['name']}"):
                st.code(deck["deckstring"], language="text")

    st.write("")
    crafted_cards: dict[str, int] = solution["crafted_cards"]
    st.subheader(f"Список крафта ({len(crafted_cards)} поз.)")
    if not crafted_cards:
        st.success("Все карты для выбранных колод уже есть в коллекции — крафт не требуется.")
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
        )
    )

    craft_rows = []
    for cid, cnt in crafted_cards.items():
        c = cards_meta[cid]
        craft_rows.append(
            {
                "Карта": c["name"],
                "Редкость": c["rarity"],
                "Класс": c["card_class"],
                "Сет": c["set"],
                "Скрафтить": cnt,
                "Цена 1 шт.": c["dust_cost"],
                "Итого пыли": c["dust_cost"] * cnt,
                "В колодах портфеля": card_usage_in_portfolio.get(cid, 0),
            }
        )
    df_craft = pd.DataFrame(craft_rows).sort_values(
        by=["Итого пыли", "В колодах портфеля", "Карта"],
        ascending=[False, False, True],
    )
    with st.expander("Таблица крафта (подробно)"):
        st.dataframe(
            df_craft,
            width="stretch",
            hide_index=True,
            column_config={
                "Цена 1 шт.": st.column_config.NumberColumn(format="%d"),
                "Итого пыли": st.column_config.NumberColumn(format="%d"),
                "В колодах портфеля": st.column_config.ProgressColumn(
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
) -> None:
    st.subheader("Кривая зависимости «Бюджет пыли → Цель SUKP (∑ W_d)»")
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
            name="Цель SUKP (∑ WR)",
            line={"color": "#D99B26", "width": 3},
            marker={"size": 7, "color": "#F59E0B"},
            customdata=curve_df[["num_decks", "total_dust"]],
            hovertemplate=(
                "Бюджет: %{x:,} пыли<br>"
                "∑ WR: %{y:.3f}<br>"
                "Колод: %{customdata[0]}<br>"
                "Потрачено: %{customdata[1]:,} пыли<extra></extra>"
            ),
        )
    )
    fig.add_vline(
        x=current_budget,
        line_width=1.5,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text=f"Текущий бюджет: {current_budget:,}",
        annotation_position="bottom right",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        margin={"l": 16, "r": 16, "t": 36, "b": 16},
        xaxis_title="Бюджет пыли",
        yaxis_title="Цель SUKP (∑ W_d)",
        height=380,
    )
    st.plotly_chart(fig, width="stretch")

    # Show only rows where portfolio changes for a clean breakpoint table
    deck_names_by_id = {d["id"]: d["name"] for d in instance["decks"]}
    breakpoints = curve_df[
        curve_df["selected_decks"] != curve_df["selected_decks"].shift(1)
    ].copy()
    breakpoints["Колоды"] = breakpoints["selected_decks"].apply(
        lambda ids: ", ".join(deck_names_by_id.get(did, did) for did in ids) if ids else "—"
    )
    breakpoints["Цель (∑ WR)"] = breakpoints["total_winrate"].round(3)
    st.markdown("**Точки переключения портфеля по бюджету**")
    st.dataframe(
        breakpoints[["budget", "num_decks", "total_dust", "Цель (∑ WR)", "Колоды"]].rename(
            columns={
                "budget": "Бюджет",
                "num_decks": "Колод",
                "total_dust": "Потрачено пыли",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def _render_dataset_tab(
    instance: dict[str, Any],
    solution: dict[str, Any],
) -> None:
    cards_meta = instance["cards"]
    owned = instance["player"]["owned_cards"]
    selected_set = set(solution["selected_decks"])

    rows = []
    for deck in instance["decks"]:
        cost = deck_autonomous_cost(deck, cards_meta, owned)
        rows.append(
            {
                "id": deck["id"],
                "Название": deck["name"],
                "Класс": deck["card_class"],
                "Винрейт (%)": round(float(deck["winrate"]) * 100.0, 2),
                "Автономная цена": cost,
                "Карт": sum(deck["cards"].values()),
                "Статус": "Выбрана" if deck["id"] in selected_set else "Не выбрана",
            }
        )
    df = pd.DataFrame(rows)

    fig = go.Figure()
    for status_label, color, symbol in (
        ("Не выбрана", "#64748B", "circle"),
        ("Выбрана", "#D99B26", "diamond"),
    ):
        sub = df[df["Статус"] == status_label]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["Автономная цена"],
                y=sub["Винрейт (%)"],
                mode="markers",
                name=status_label,
                marker={"size": 11 if status_label == "Выбрана" else 8, "color": color, "symbol": symbol},
                text=sub["Название"],
                customdata=sub[["Класс", "Карт"]],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Винрейт: %{y:.2f}%<br>"
                    "Автономная цена: %{x:,} пыли<br>"
                    "Карт: %{customdata[1]}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1318",
        plot_bgcolor="#151C24",
        margin={"l": 16, "r": 16, "t": 32, "b": 16},
        xaxis_title="Автономная стоимость крафта колоды (пыль)",
        yaxis_title="Винрейт (%)",
        height=360,
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        df[["Название", "Класс", "Винрейт (%)", "Автономная цена", "Карт", "Статус"]].sort_values(
            by=["Статус", "Винрейт (%)"], ascending=[True, False]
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
        st.header("Параметры запуска")
        dataset_choice = st.radio(
            "Источник данных",
            options=("Реальный снимок меты", "Синтетический SUKP"),
            index=0,
        )

        if dataset_choice == "Реальный снимок меты":
            if not META_SNAPSHOT_PATH.exists():
                st.error(f"Файл не найден: {META_SNAPSHOT_PATH}")
                st.stop()
            base_instance = load_instance(META_SNAPSHOT_PATH)
            own_core = st.checkbox(
                "Учитывать CORE-карты как имеющиеся",
                value=True,
            )
        else:
            syn_decks = st.slider("Число колод", min_value=10, max_value=60, value=25, step=5)
            syn_cards = st.slider("Размер пула карт", min_value=150, max_value=500, value=250, step=25)
            syn_profile = st.selectbox("Профиль коллекции", options=("beginner", "mid", "veteran"), index=1)
            syn_seed = int(st.number_input("Seed генератора", min_value=0, max_value=999999, value=42, step=1))
            base_instance = generate_instance(
                num_decks=syn_decks,
                num_cards=syn_cards,
                profile=syn_profile,
                seed=syn_seed,
            )
            own_core = True

        st.divider()
        budget = st.slider("Бюджет пыли", min_value=0, max_value=30000, value=12000, step=200)
        unlimited_decks = st.checkbox("Без лимита колод (K = None)", value=False)
        max_decks = None if unlimited_decks else st.slider(
            "Максимум колод (K)", min_value=1, max_value=10, value=3, step=1
        )

        st.divider()
        solver_name = st.selectbox(
            "Алгоритм (солвер)",
            options=list(solvers.keys()),
            format_func=lambda k: SOLVER_LABELS.get(k, k),
        )
        solver_seed = int(st.number_input("Seed солвера", min_value=0, max_value=999999, value=42, step=1))

    effective_instance = build_effective_instance(
        base_instance,
        budget=budget,
        max_decks=max_decks,
        own_core=own_core,
    )
    solver_fn = solvers[solver_name]
    solution = solver_fn(effective_instance, seed=solver_seed)
    validation_errors = validate_solution(effective_instance, solution)

    st.title("Оптимизатор портфеля колод Hearthstone (SUKP)")
    meta = effective_instance["meta"]
    st.caption(
        f"Источник: {meta.get('source', '—')} · Дата: {meta.get('date', '—')} · "
        f"Колод в пуле: {len(effective_instance['decks'])} · "
        f"Уникальных карт: {len(effective_instance['cards'])} · "
        f"Солвер: {SOLVER_LABELS.get(solver_name, solver_name)}"
    )

    if validation_errors:
        st.error("Ошибка валидации решения:\n" + "\n".join(f"- {err}" for err in validation_errors))

    _render_kpi_row(effective_instance, solution, validation_errors)
    st.write("")

    tab_portfolio, tab_curve, tab_dataset = st.tabs(
        ["Оптимальный портфель", "Кривая бюджета (Budget → Winrate)", "Обзор датасета"]
    )
    with tab_portfolio:
        _render_portfolio_tab(effective_instance, solution)
    with tab_curve:
        _render_budget_curve_tab(
            effective_instance,
            solver_fn,
            current_budget=budget,
            seed=solver_seed,
        )
    with tab_dataset:
        _render_dataset_tab(effective_instance, solution)


if __name__ == "__main__":
    main()

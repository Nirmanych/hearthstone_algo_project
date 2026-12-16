"""Bilingual (RU / EN) translation dictionary and helper for the Hearthstone SUKP UI."""

from __future__ import annotations

from typing import Any

HS_RENDER_LOCALE: dict[str, str] = {
    "ru": "ruRU",
    "en": "enUS",
}

RARITY_LABELS: dict[str, dict[str, str]] = {
    "ru": {
        "LEGENDARY": "Легендарные",
        "EPIC": "Эпические",
        "RARE": "Редкие",
        "COMMON": "Обычные",
        "FREE": "Бесплатные",
    },
    "en": {
        "LEGENDARY": "Legendary",
        "EPIC": "Epic",
        "RARE": "Rare",
        "COMMON": "Common",
        "FREE": "Free",
    },
}

TRANSLATIONS: dict[str, dict[str, str]] = {
    "ru": {
        "app_title": "Оптимизатор портфеля колод Hearthstone (SUKP)",
        "app_caption": (
            "Источник: {source} · Дата: {date} · "
            "Колод в пуле: {num_decks} · "
            "Уникальных карт: {num_cards} · "
            "Солвер: {solver}"
        ),
        "validation_error": "Ошибка валидации решения:",
        "sidebar_header": "Параметры запуска",
        "lang_toggle": "EN (English)",
        "lang_toggle_help": "Переключение языка: RU ↔ EN / Switch language: RU ↔ EN",
        "dataset_source": "Источник данных",
        "dataset_real": "Реальный снимок меты",
        "dataset_synthetic": "Синтетический SUKP",
        "file_not_found": "Файл не найден: {path}",
        "own_core": "Учитывать CORE-карты как имеющиеся",
        "syn_decks": "Число колод",
        "syn_cards": "Размер пула карт",
        "syn_profile": "Профиль коллекции",
        "syn_seed": "Seed генератора",
        "dust_budget": "Бюджет пыли",
        "unlimited_decks": "Без лимита колод (K = None)",
        "max_decks": "Максимум колод (K)",
        "solver_label": "Алгоритм (солвер)",
        "solver_seed": "Seed солвера",
        "kpi_goal_label": "Цель SUKP (∑ WR)",
        "kpi_goal_sub": "Средний WR колод: {avg_wr:.1f}%",
        "kpi_dust_label": "Потрачено пыли",
        "kpi_dust_sub": "Бюджет: {budget:,} · Остаток: {remaining:,}",
        "kpi_saved_label": "Экономия на общих картах",
        "kpi_saved_sub": "{saved_pct:.1f}% от цены без пересечений",
        "kpi_decks_label": "Колоды и статус",
        "status_valid": "VALID · {status}",
        "status_invalid": "INVALID",
        "ms_unit": "мс",
        "tab_portfolio": "Оптимальный портфель",
        "tab_curve": "Кривая бюджета (Budget → Winrate)",
        "tab_dataset": "Обзор датасета",
        "tab_compare": "Сравнительный анализ",
        "no_decks_selected": (
            "При текущем бюджете и ограничениях ни одна колода не выбрана. "
            "Увеличьте бюджет пыли в боковой панели (для реального снимка минимум — 3 540 пыли)."
        ),
        "selected_decks_header": "Выбранные колоды ({count})",
        "deckstring_expander": "Deckstring: {name}",
        "crafting_list_header": "Список крафта ({count} поз.)",
        "no_craft_needed": "Все карты для выбранных колод уже есть в коллекции — крафт не требуется.",
        "craft_table_expander": "Таблица крафта (подробно)",
        "dust_unit": "пыли",
        "shared_cards_count": "Общих карт: {count}",
        "owned_fraction": "Имеется: {owned}/{need}",
        "craft_line": "Крафт: {missing} × {dust_cost:,} = <b>{total:,}</b> пыли",
        "in_collection_ok": "В наличии (крафт не нужен)",
        "in_n_decks": " · В {count} колодах",
        "decks_line": "Колоды: {decks}",
        "craft_line_full": "Скрафтить: {cnt} шт. · {dust_cost:,} × {cnt} = <b>{total:,}</b> пыли",
        "craft_group_title": "{rarity} · {positions} поз. ({copies} шт.)",
        "craft_group_dust": "{dust:,} пыли",
        "syn_rarity": "Редкость:",
        "syn_class": "Класс:",
        "syn_price": "Цена 1 шт.:",
        "col_card": "Карта",
        "col_rarity": "Редкость",
        "col_class": "Класс",
        "col_set": "Сет",
        "col_to_craft": "Скрафтить",
        "col_unit_cost": "Цена 1 шт.",
        "col_total_dust": "Итого пыли",
        "col_in_decks": "В колодах портфеля",
        "curve_subheader": "Кривая зависимости «Бюджет пыли → Цель SUKP (∑ W_d)»",
        "curve_trace_name": "Цель SUKP (∑ WR)",
        "curve_hover": (
            "Бюджет: %{x:,} пыли<br>"
            "∑ WR: %{y:.3f}<br>"
            "Колод: %{customdata[0]}<br>"
            "Потрачено: %{customdata[1]:,} пыли<extra></extra>"
        ),
        "curve_current_budget": "Текущий бюджет: {budget:,}",
        "curve_xaxis": "Бюджет пыли",
        "curve_yaxis": "Цель SUKP (∑ W_d)",
        "breakpoints_title": "Точки переключения портфеля по бюджету",
        "col_budget": "Бюджет",
        "col_num_decks": "Колод",
        "col_spent_dust": "Потрачено пыли",
        "col_goal_wr": "Цель (∑ WR)",
        "col_decks": "Колоды",
        "ds_col_name": "Название",
        "ds_col_class": "Класс",
        "ds_col_wr": "Винрейт (%)",
        "ds_col_auto_cost": "Автономная цена",
        "ds_col_cards": "Карт",
        "ds_col_status": "Статус",
        "ds_status_selected": "Выбрана",
        "ds_status_not_selected": "Не выбрана",
        "ds_hover": (
            "<b>%{text}</b> (%{customdata[0]})<br>"
            "Винрейт: %{y:.2f}%<br>"
            "Автономная цена: %{x:,} пыли<br>"
            "Карт: %{customdata[1]}<extra></extra>"
        ),
        "ds_xaxis": "Автономная стоимость крафта колоды (пыль)",
        "ds_yaxis": "Винрейт (%)",
        "compare_subheader": "Сравнительный анализ всех солверов",
        "compare_caption": "Все доступные солверы запущены на текущих параметрах (лимит времени на солвер: {limit:.1f} с).",
        "cmp_kpi_best_wr": "Лучшая цель (∑ WR)",
        "cmp_kpi_best_wr_sub": "Лидер: {solver} ({dust:,} пыли)",
        "cmp_kpi_fastest": "Самый быстрый солвер",
        "cmp_kpi_fastest_sub": "{solver} · WR: {wr:.3f}",
        "cmp_kpi_lp_ub": "Верхняя граница LP",
        "cmp_kpi_lp_ub_sub": "Зазор целочисленности: {gap:.2f}%",
        "cmp_kpi_lp_ub_na": "LP недоступен",
        "cmp_kpi_shadow": "Теневая цена пыли (LP)",
        "cmp_kpi_shadow_sub": "+{per_1k:.4f} ∑ WR за +1 000 пыли",
        "cmp_kpi_shadow_zero": "Бюджет не является узким местом",
        "cmp_chart_quality_title": "Качество решения (∑ WR)",
        "cmp_chart_quality_yaxis": "Цель SUKP (∑ WR)",
        "cmp_chart_lp_ub_line": "LP Upper Bound: {ub:.3f}",
        "cmp_chart_time_title": "Время работы (мс, лог. шкала)",
        "cmp_chart_time_xaxis": "Время (мс)",
        "cmp_chart_tradeoff_title": "Баланс «Скорость ↔ Качество»",
        "cmp_chart_tradeoff_xaxis": "Время (мс, лог. шкала)",
        "cmp_chart_tradeoff_yaxis": "Цель SUKP (∑ WR)",
        "cmp_chart_tradeoff_hover": (
            "<b>%{text}</b><br>"
            "∑ WR: %{y:.3f}<br>"
            "Время: %{x:.2f} мс<br>"
            "Пыль: %{customdata[0]:,}<br>"
            "Экономия: %{customdata[1]:,} пыли (%{customdata[2]:.1f}%)<br>"
            "Отставание от лидера: %{customdata[3]:.2f}%<extra></extra>"
        ),
        "cmp_legend_active": "Текущий в сайдбаре",
        "cmp_legend_optimal": "Оптимальный (EXACT)",
        "cmp_legend_other": "Остальные",
        "cmp_table_title": "Сводная таблица метрик солверов",
        "cmp_col_solver": "Солвер",
        "cmp_col_status": "Статус",
        "cmp_col_wr": "Цель (∑ WR)",
        "cmp_col_gap": "Отставание (%)",
        "cmp_col_time_ms": "Время (мс)",
        "cmp_col_decks": "Колод",
        "cmp_col_dust": "Потрачено пыли",
        "cmp_col_saved_dust": "Экономия пыли",
        "cmp_col_saved_pct": "Экономия (%)",
        "cmp_col_wr_per_1k": "∑ WR / 1к пыли",
        "cmp_col_selected_decks": "Выбранные колоды",
        "cmp_col_details": "Детали алгоритма",
    },
    "en": {
        "app_title": "Hearthstone Deck Portfolio Optimizer (SUKP)",
        "app_caption": (
            "Source: {source} · Date: {date} · "
            "Decks in pool: {num_decks} · "
            "Unique cards: {num_cards} · "
            "Solver: {solver}"
        ),
        "validation_error": "Solution validation error:",
        "sidebar_header": "Run Settings",
        "lang_toggle": "EN (English)",
        "lang_toggle_help": "Переключение языка: RU ↔ EN / Switch language: RU ↔ EN",
        "dataset_source": "Data Source",
        "dataset_real": "Real Meta Snapshot",
        "dataset_synthetic": "Synthetic SUKP",
        "file_not_found": "File not found: {path}",
        "own_core": "Treat CORE cards as owned",
        "syn_decks": "Number of decks",
        "syn_cards": "Card pool size",
        "syn_profile": "Collection profile",
        "syn_seed": "Generator seed",
        "dust_budget": "Dust budget",
        "unlimited_decks": "No deck limit (K = None)",
        "max_decks": "Max decks (K)",
        "solver_label": "Algorithm (solver)",
        "solver_seed": "Solver seed",
        "kpi_goal_label": "SUKP Objective (∑ WR)",
        "kpi_goal_sub": "Avg deck WR: {avg_wr:.1f}%",
        "kpi_dust_label": "Dust Spent",
        "kpi_dust_sub": "Budget: {budget:,} · Remaining: {remaining:,}",
        "kpi_saved_label": "Shared Card Savings",
        "kpi_saved_sub": "{saved_pct:.1f}% vs standalone cost",
        "kpi_decks_label": "Decks & Status",
        "status_valid": "VALID · {status}",
        "status_invalid": "INVALID",
        "ms_unit": "ms",
        "tab_portfolio": "Optimal Portfolio",
        "tab_curve": "Budget Curve (Budget → Winrate)",
        "tab_dataset": "Dataset Overview",
        "tab_compare": "Comparative Analysis",
        "no_decks_selected": (
            "No decks can be selected under the current budget and constraints. "
            "Increase the dust budget in the sidebar (minimum for the real snapshot is 3,540 dust)."
        ),
        "selected_decks_header": "Selected Decks ({count})",
        "deckstring_expander": "Deckstring: {name}",
        "crafting_list_header": "Crafting List ({count} items)",
        "no_craft_needed": "All cards for the selected decks are already in your collection — no crafting required.",
        "craft_table_expander": "Crafting Table (details)",
        "dust_unit": "dust",
        "shared_cards_count": "Shared cards: {count}",
        "owned_fraction": "Owned: {owned}/{need}",
        "craft_line": "Craft: {missing} × {dust_cost:,} = <b>{total:,}</b> dust",
        "in_collection_ok": "Owned (no craft needed)",
        "in_n_decks": " · In {count} decks",
        "decks_line": "Decks: {decks}",
        "craft_line_full": "Craft: {cnt}× · {dust_cost:,} × {cnt} = <b>{total:,}</b> dust",
        "craft_group_title": "{rarity} · {positions} items ({copies} copies)",
        "craft_group_dust": "{dust:,} dust",
        "syn_rarity": "Rarity:",
        "syn_class": "Class:",
        "syn_price": "Unit cost:",
        "col_card": "Card",
        "col_rarity": "Rarity",
        "col_class": "Class",
        "col_set": "Set",
        "col_to_craft": "To Craft",
        "col_unit_cost": "Unit Cost",
        "col_total_dust": "Total Dust",
        "col_in_decks": "In Portfolio Decks",
        "curve_subheader": "Budget Curve: Dust Budget → SUKP Objective (∑ W_d)",
        "curve_trace_name": "SUKP Objective (∑ WR)",
        "curve_hover": (
            "Budget: %{x:,} dust<br>"
            "∑ WR: %{y:.3f}<br>"
            "Decks: %{customdata[0]}<br>"
            "Spent: %{customdata[1]:,} dust<extra></extra>"
        ),
        "curve_current_budget": "Current budget: {budget:,}",
        "curve_xaxis": "Dust budget",
        "curve_yaxis": "SUKP Objective (∑ W_d)",
        "breakpoints_title": "Portfolio switching points by budget",
        "col_budget": "Budget",
        "col_num_decks": "Deck Count",
        "col_spent_dust": "Dust Spent",
        "col_goal_wr": "Objective (∑ WR)",
        "col_decks": "Decks",
        "ds_col_name": "Name",
        "ds_col_class": "Class",
        "ds_col_wr": "Winrate (%)",
        "ds_col_auto_cost": "Standalone Cost",
        "ds_col_cards": "Cards",
        "ds_col_status": "Status",
        "ds_status_selected": "Selected",
        "ds_status_not_selected": "Not selected",
        "ds_hover": (
            "<b>%{text}</b> (%{customdata[0]})<br>"
            "Winrate: %{y:.2f}%<br>"
            "Standalone cost: %{x:,} dust<br>"
            "Cards: %{customdata[1]}<extra></extra>"
        ),
        "ds_xaxis": "Standalone deck crafting cost (dust)",
        "ds_yaxis": "Winrate (%)",
        "compare_subheader": "Comparative Analysis of All Solvers",
        "compare_caption": "All available solvers evaluated on the current settings (per-solver time limit: {limit:.1f} s).",
        "cmp_kpi_best_wr": "Best Objective (∑ WR)",
        "cmp_kpi_best_wr_sub": "Leader: {solver} ({dust:,} dust)",
        "cmp_kpi_fastest": "Fastest Solver",
        "cmp_kpi_fastest_sub": "{solver} · WR: {wr:.3f}",
        "cmp_kpi_lp_ub": "LP Upper Bound",
        "cmp_kpi_lp_ub_sub": "Integrality gap: {gap:.2f}%",
        "cmp_kpi_lp_ub_na": "LP unavailable",
        "cmp_kpi_shadow": "Dust Shadow Price (LP)",
        "cmp_kpi_shadow_sub": "+{per_1k:.4f} ∑ WR per +1,000 dust",
        "cmp_kpi_shadow_zero": "Budget is not the binding constraint",
        "cmp_chart_quality_title": "Solution Quality (∑ WR)",
        "cmp_chart_quality_yaxis": "SUKP Objective (∑ WR)",
        "cmp_chart_lp_ub_line": "LP Upper Bound: {ub:.3f}",
        "cmp_chart_time_title": "Runtime (ms, log scale)",
        "cmp_chart_time_xaxis": "Runtime (ms)",
        "cmp_chart_tradeoff_title": "Speed vs Quality Trade-off",
        "cmp_chart_tradeoff_xaxis": "Runtime (ms, log scale)",
        "cmp_chart_tradeoff_yaxis": "SUKP Objective (∑ WR)",
        "cmp_chart_tradeoff_hover": (
            "<b>%{text}</b><br>"
            "∑ WR: %{y:.3f}<br>"
            "Runtime: %{x:.2f} ms<br>"
            "Dust: %{customdata[0]:,}<br>"
            "Saved: %{customdata[1]:,} dust (%{customdata[2]:.1f}%)<br>"
            "Gap to best: %{customdata[3]:.2f}%<extra></extra>"
        ),
        "cmp_legend_active": "Selected in sidebar",
        "cmp_legend_optimal": "Optimal (EXACT)",
        "cmp_legend_other": "Other",
        "cmp_table_title": "Solver Metrics Summary Table",
        "cmp_col_solver": "Solver",
        "cmp_col_status": "Status",
        "cmp_col_wr": "Objective (∑ WR)",
        "cmp_col_gap": "Gap (%)",
        "cmp_col_time_ms": "Time (ms)",
        "cmp_col_decks": "Decks",
        "cmp_col_dust": "Dust Spent",
        "cmp_col_saved_dust": "Dust Saved",
        "cmp_col_saved_pct": "Savings (%)",
        "cmp_col_wr_per_1k": "∑ WR / 1k dust",
        "cmp_col_selected_decks": "Selected Decks",
        "cmp_col_details": "Algorithm Details",
    },
}


def t(lang: str, key: str, **kwargs: Any) -> str:
    """Return translated string for lang ('ru' or 'en'), formatted with kwargs if provided."""
    catalog = TRANSLATIONS.get(lang, TRANSLATIONS["ru"])
    template = catalog.get(key, TRANSLATIONS["ru"].get(key, key))
    return template.format(**kwargs) if kwargs else template

# Hearthstone Deck Portfolio Optimizer (SUKP)

Проект по курсу «Алгоритмы»: **Deck Portfolio Optimization under a Crafting Budget (Set-Union Knapsack Problem)**.

Программа выбирает набор колод Hearthstone в рамках заданного бюджета пыли и ограничения на число колод `K` так, чтобы максимизировать суммарный винрейт (общие карты крафтятся один раз и переиспользуются между колодами).

## Документация проекта

- [SPEC.md](SPEC.md) — единый контракт входного JSON (`Instance`), сигнатура солверов, формат `Solution` и правила разработки.
- [TEAM_PLAN.md](TEAM_PLAN.md) — распределение ролей и задач для команды из 3 участников.

## Структура репозитория

```text
.
├── app/                     # Демо-интерфейс (Streamlit)
├── data/
│   ├── raw/                 # decks.json, decks.example.json (cards.collectible.json скачивается отдельно)
│   └── processed/           # meta_snapshot.json и сгенерированные инстансы
├── experiments/             # Бенчмарки, замеры времени, графики
├── src/
│   ├── core/                # schema.py (контракт Instance), validator.py (валидатор Solution)
│   ├── data/                # deckstrings.py, hearthstonejson.py, parser.py, generator.py
│   └── solvers/             # Реализации алгоритмов (MILP, LP, Brute Force, B&B, Greedy, SA/GA)
├── tests/                   # Unit-тесты
├── SPEC.md
├── TEAM_PLAN.md
└── requirements.txt
```

## Быстрый старт

Требуется Python 3.10+.

### Запуск тестов

```bash
python -m unittest discover -s tests -v
```

### Сборка реального датасета из `data/raw/decks.json`

Команда скачает `data/raw/cards.collectible.json` с HearthstoneJSON и соберёт `data/processed/meta_snapshot.json`:

```bash
python -m src.data.parser --download-cards --own-core --notes "Standard meta snapshot"
```

### Генерация синтетического SUKP-теста

```bash
python -m src.data.generator --num-decks 25 --num-cards 250 --profile mid --budget 6400 --seed 42
```

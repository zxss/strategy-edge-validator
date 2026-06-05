#!/usr/bin/env python3
"""
Stage 7 — TOP-3 прибыльных стратегии + пошаговые торговые инструкции.

Прогоняет полный пайплайн (Stage 2→5) по всем переданным CSV,
ранжирует результаты по нетто-PnL и печатает:
  • сводную таблицу всех стратегий и тикеров
  • TOP-3 с оценкой качества (OOS, MC, shuffle, безубыток)
  • пошаговую торговую инструкцию для каждого из TOP-3

Запуск:
    python3 top3_report.py --files sber_candles.csv lkoh_candles.csv ... \\
                           --intraday-dir . --cost-side 0.04

    # Автопоиск всех *_candles.csv в текущей папке:
    python3 top3_report.py --cost-side 0.04

Зависимости: pandas, numpy, scipy (те же, что у остальных скриптов скилла).

⚠️  Результаты — аналитика, не инвестиционная рекомендация.
    Торговые решения принимаете вы сами.
"""

import argparse
import glob
import os
import sys
import subprocess
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy.stats import chi2_contingency
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ── Константы ────────────────────────────────────────────────────────────────

STRATEGIES = ["intraday_short", "long_overnight", "short_hold", "long_intraday"]

STRATEGY_NAMES = {
    "intraday_short": "Шорт интрадей (open→close)",
    "long_overnight": "Лонг овернайт (close→open)",
    "short_hold":     "Шорт удерживать (buy&hold short)",
    "long_intraday":  "Лонг интрадей (open→close)",
}

STRATEGY_ENTRY = {
    "intraday_short": "открытие (09:50–10:05 МСК)",
    "long_overnight": "закрытие (18:30–18:40 МСК)",
    "short_hold":     "открытие первого дня",
    "long_intraday":  "открытие (09:50–10:05 МСК)",
}

STRATEGY_EXIT = {
    "intraday_short": "закрытие (18:30–18:40 МСК) того же дня",
    "long_overnight": "открытие (09:50–10:00 МСК) следующего дня",
    "short_hold":     "закрытие последнего дня периода",
    "long_intraday":  "закрытие (18:30–18:40 МСК) того же дня",
}

RISK_NOTES = {
    "intraday_short": (
        "Плата за шорт (займ бумаг): +2–6 бп/день — учитывать отдельно.\n"
        "  При смене тренда (3+ закрытия выше открытия подряд) — пауза."
    ),
    "long_overnight": (
        "Ночной гэп-риск: новости после закрытия могут дать -3–5% без выхода.\n"
        "  Размер позиции — не более 10–15% депозита."
    ),
    "short_hold":     (
        "Шорт удерживается несколько дней/недель — высокий риск разворота.\n"
        "  Ежедневная плата за займ бумаг."
    ),
    "long_intraday":  (
        "При нисходящем тренде стратегия систематически убыточна.\n"
        "  Применимо только на растущих бумагах."
    ),
}

# ── Загрузка данных ──────────────────────────────────────────────────────────

def load_daily(path):
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"]).dt.date
    d = d.sort_values("date").reset_index(drop=True)
    d["intraday"]  = (d["close"] / d["open"] - 1) * 100
    d["overnight"] = (d["open"] / d["close"].shift(1) - 1) * 100
    d["total"]     = (d["close"] / d["close"].shift(1) - 1) * 100
    return d


def load_intraday(path):
    if not path or not os.path.exists(path):
        return None
    try:
        intr = pd.read_csv(path)
        intr["dt"]   = pd.to_datetime(intr["datetime"])
        intr["date"] = intr["dt"].dt.date
        intr["mins"] = intr["dt"].dt.hour * 60 + intr["dt"].dt.minute
        intr = intr[(intr["mins"] >= 420) & (intr["mins"] <= 1379)]
        cnt  = intr.groupby("date").size()
        full = cnt[cnt >= 150].index
        return intr[intr["date"].isin(full)].copy()
    except Exception:
        return None


# ── Бэктест (упрощённый, совместимый с backtest.py) ─────────────────────────

def _pnl_intraday_short(d, cost_rt):
    dd = d.dropna(subset=["intraday"])
    gross = -dd["intraday"].sum()
    net   = gross - cost_rt * len(dd)
    # OOS по третям
    n = len(dd)
    thirds = [dd.iloc[i*n//3:(i+1)*n//3] for i in range(3)]
    oos = all((-t["intraday"].sum() - cost_rt * len(t)) > 0 for t in thirds if len(t) > 0)
    return gross, net, oos


def _pnl_long_overnight(d, cost_rt):
    dd = d.dropna(subset=["overnight"])
    gross = dd["overnight"].sum()
    net   = gross - cost_rt * len(dd)
    n = len(dd)
    thirds = [dd.iloc[i*n//3:(i+1)*n//3] for i in range(3)]
    oos = all((t["overnight"].sum() - cost_rt * len(t)) > 0 for t in thirds if len(t) > 0)
    return gross, net, oos


def _pnl_short_hold(d, cost_rt):
    dd = d.dropna(subset=["total"])
    gross = -dd["total"].sum()
    net   = gross - cost_rt
    n = len(dd)
    thirds = [dd.iloc[i*n//3:(i+1)*n//3] for i in range(3)]
    oos = all((-t["total"].sum()) > 0 for t in thirds if len(t) > 0)
    return gross, net, oos


def _pnl_long_intraday(d, cost_rt):
    dd = d.dropna(subset=["intraday"])
    gross = dd["intraday"].sum()
    net   = gross - cost_rt * len(dd)
    n = len(dd)
    thirds = [dd.iloc[i*n//3:(i+1)*n//3] for i in range(3)]
    oos = all((t["intraday"].sum() - cost_rt * len(t)) > 0 for t in thirds if len(t) > 0)
    return gross, net, oos


PNLS = {
    "intraday_short": _pnl_intraday_short,
    "long_overnight": _pnl_long_overnight,
    "short_hold":     _pnl_short_hold,
    "long_intraday":  _pnl_long_intraday,
}


def breakeven(d, strategy):
    """Бинарный поиск безубыточного round-trip cost."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        gross, net, _ = PNLS[strategy](d, mid)
        if net > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ── Монте-Карло (упрощённый) ─────────────────────────────────────────────────

def monte_carlo(d, strategy, cost_rt, n_sim=10000):
    """Перцентиль стратегии в распределении случайных направлений."""
    if strategy == "long_overnight":
        magnitudes = d["overnight"].dropna().abs().values
    else:
        magnitudes = d["intraday"].dropna().abs().values

    n = len(magnitudes)
    net_strat = PNLS[strategy](d, cost_rt)[1]

    rng = np.random.default_rng(42)
    sim_nets = []
    for _ in range(n_sim):
        signs = rng.choice([-1, 1], size=n)
        gross = (signs * magnitudes).sum()
        sim_nets.append(gross - cost_rt * n)

    pct = np.mean(np.array(sim_nets) < net_strat) * 100
    p   = 1 - pct / 100
    return pct, p


# ── Shuffle-тест ─────────────────────────────────────────────────────────────

def shuffle_test(d, strategy, cost_rt, n_sim=5000):
    rng = np.random.default_rng(42)
    real_gross, _, _ = PNLS[strategy](d, cost_rt)

    if strategy == "long_overnight":
        col = "overnight"
    else:
        col = "intraday"

    vals = d[col].dropna().values
    sim_gross = []
    for _ in range(n_sim):
        shuffled = rng.permutation(vals)
        if strategy in ("intraday_short", "short_hold"):
            sim_gross.append(-shuffled.sum())
        else:
            sim_gross.append(shuffled.sum())

    real = real_gross
    p = np.mean(np.array(sim_gross) >= real)
    return p


# ── Capacity: макс. дневной объём покупки ────────────────────────────────────

def calc_capacity(ipath: str, participation: float = 0.10) -> dict:
    """
    Оценивает ёмкость (₽) по 5-мин барам: сколько можно купить/продать
    без заметного влияния на цену при участии в объёме <= participation.

    Возвращает словарь:
      close_med_rub  — медиана по закрывающему бару (18:30–18:40 МСК)
      close_p10_rub  — 10-й перцентиль (плохой день)
      open_med_rub   — медиана по открывающему бару (09:50–10:05 МСК)
      daily_med_rub  — медиана всего дня (для short_hold)
    """
    empty = {"close_med_rub": 0, "close_p10_rub": 0,
             "open_med_rub": 0, "daily_med_rub": 0}
    if not ipath or not os.path.exists(ipath):
        return empty
    try:
        intr = pd.read_csv(ipath)
        intr["dt"]   = pd.to_datetime(intr["datetime"])
        intr["d"]    = intr["dt"].dt.date
        intr["mins"] = intr["dt"].dt.hour * 60 + intr["dt"].dt.minute
        # Оборот бара = volume × close
        intr["turnover"] = intr["volume"] * intr["close"]

        # Закрывающий бар: 18:20–18:40 МСК (мин 1100–1120)
        close_bars = intr[(intr["mins"] >= 1100) & (intr["mins"] <= 1120)]
        close_daily = close_bars.groupby("d")["turnover"].sum() * participation
        close_med = close_daily.median() if len(close_daily) > 0 else 0
        close_p10 = close_daily.quantile(0.10) if len(close_daily) > 0 else 0

        # Открывающий бар: 09:50–10:10 МСК (мин 590–610)
        open_bars = intr[(intr["mins"] >= 590) & (intr["mins"] <= 610)]
        open_daily = open_bars.groupby("d")["turnover"].sum() * participation
        open_med = open_daily.median() if len(open_daily) > 0 else 0

        # Весь день
        daily_turn = intr.groupby("d")["turnover"].sum() * participation
        daily_med = daily_turn.median() if len(daily_turn) > 0 else 0

        return {
            "close_med_rub":  int(close_med),
            "close_p10_rub":  int(close_p10),
            "open_med_rub":   int(open_med),
            "daily_med_rub":  int(daily_med),
        }
    except Exception:
        return empty


def fmt_rub(v: int) -> str:
    """Форматирует рубли: 1 234 567 → '1.2 млн' / '345 тыс' / '12 тыс'"""
    if v <= 0:
        return "н/д"
    if v >= 1_000_000:
        return f"{v/1_000_000:.1f} млн"
    if v >= 1_000:
        return f"{v//1_000} тыс"
    return str(v)


# ── Основной цикл ────────────────────────────────────────────────────────────

def run_all(daily_files, intraday_dir, cost_side):
    cost_rt = cost_side * 2
    results = []

    for dpath in sorted(daily_files):
        ticker = Path(dpath).stem.replace("_candles", "").upper()
        ipath  = os.path.join(intraday_dir, f"{ticker.lower()}_intraday.csv")

        try:
            d = load_daily(dpath)
        except Exception as e:
            print(f"  [!] {ticker}: ошибка загрузки {dpath}: {e}", file=sys.stderr)
            continue

        n = len(d.dropna(subset=["overnight"]))

        # Capacity: считаем один раз на тикер
        cap = calc_capacity(ipath)

        for strat in STRATEGIES:
            try:
                gross, net, oos = PNLS[strat](d, cost_rt)
                be  = breakeven(d, strat)
                mc_pct, mc_p = monte_carlo(d, strat, cost_rt)
                sh_p = shuffle_test(d, strat, cost_rt)
                months = n / 21  # приблизительно
                pct_per_month = net / months if months > 0 else 0

                # Выбираем релевантную capacity для стратегии:
                # long_overnight → min(open, close) бара
                # intraday_short / long_intraday → min(open, close) бара
                # short_hold → весь день
                if strat == "short_hold":
                    cap_rub = cap["daily_med_rub"]
                elif strat == "long_overnight":
                    cap_rub = min(cap["close_med_rub"], cap["open_med_rub"])
                else:
                    cap_rub = min(cap["open_med_rub"], cap["close_med_rub"])

                results.append({
                    "ticker":        ticker,
                    "strategy":      strat,
                    "n_days":        n,
                    "gross_%":       round(gross, 1),
                    "net_%":         round(net, 1),
                    "pct_mon":       round(pct_per_month, 2),
                    "oos":           oos,
                    "mc_pct":        round(mc_pct, 0),
                    "mc_p":          round(mc_p, 3),
                    "sh_p":          round(sh_p, 3),
                    "be_bp":         round(be * 100 * 100, 1),
                    "cap_rub":       cap_rub,          # медиана ₽ (10% участия)
                    "cap_p10_rub":   cap["close_p10_rub"],  # плохой день
                })
            except Exception as e:
                print(f"  [!] {ticker}/{strat}: {e}", file=sys.stderr)

    return pd.DataFrame(results)


# ── Инструкция ───────────────────────────────────────────────────────────────

STOP_GUIDE = {
    "intraday_short": "+2.0–2.5% от цены входа (выше которого шорт убыточен)",
    "long_overnight": "-1.5% от цены покупки на открытии следующего дня",
    "short_hold":     "+5% от цены входа (трейлинг-стоп)",
    "long_intraday":  "-1.5% от цены покупки",
}

POSITION_SIZE = {
    "intraday_short": "2–5% депозита (стратегия без OOS — повышенный риск)",
    "long_overnight": "10–15% депозита (ограничено capacity ~340 тыс. ₽ на SBER)",
    "short_hold":     "1–3% депозита (многодневный шорт — высокий риск)",
    "long_intraday":  "2–5% депозита",
}

def print_instructions(top3, cost_side):
    cost_rt = cost_side * 2
    sep = "─" * 72

    print("\n" + "═" * 72)
    print("  ⚠️  ДИСКЛЕЙМЕР")
    print("═" * 72)
    print(
        "  Это аналитика, не инвестиционная рекомендация.\n"
        "  Все стратегии — drift capture (режимный дрейф), не структурный эдж.\n"
        "  При смене режима результат инвертируется.\n"
        "  Торговые решения принимаете вы сами."
    )

    medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟"]

    for rank, (_, row) in enumerate(top3.iterrows(), 1):
        t   = row["ticker"]
        s   = row["strategy"]
        oos = "✅ ДА" if row["oos"] else "❌ нет"
        mc  = f"{row['mc_pct']:.0f}-й перц. (p={row['mc_p']:.2f})"
        be  = f"{row['be_bp']:.1f} бп"
        cls = ("Drift capture — режимный дрейф" if row["mc_p"] > 0.05 or not row["oos"]
               else "Потенциальный эдж (требует проверки на длинной истории)")

        cap_med = fmt_rub(int(row.get("cap_rub", 0)))
        cap_p10 = fmt_rub(int(row.get("cap_p10_rub", 0)))

        print(f"\n{'═'*72}")
        print(f"  {medals[rank-1]}  #{rank} — {STRATEGY_NAMES[s]}  |  {t}")
        print(f"{'═'*72}")
        print(f"  Нетто за период : {row['net_%']:+.1f}%   |  ~{row['pct_mon']:+.2f}%/мес")
        print(f"  Валово           : {row['gross_%']:+.1f}%")
        print(f"  OOS (все трети)  : {oos}")
        print(f"  Монте-Карло      : {mc}")
        print(f"  Shuffle p        : {row['sh_p']:.3f}")
        print(f"  Безубыток        : {be}")
        print(f"  Макс. объём 1 ноги (10% бара): медиана {cap_med} | плохой день {cap_p10}")
        print(f"  Классификация    : {cls}")

        print(f"\n  {'─'*68}")
        print(f"  ПОШАГОВАЯ ИНСТРУКЦИЯ")
        print(f"  {'─'*68}")

        print(f"""
  ШАГ 1. Подготовка (вечер накануне / утром до открытия)
  ├─ Проверить корпоративный календарь {t}:
  │    нет ли завтра дивидендной отсечки, ВОСА, делистинга
  ├─ Проверить доступность инструмента у брокера:
  │    для шорта — наличие бумаг в займе и ставку
  ├─ Оценить новостной фон:
  │    при резких корпоративных новостях — пропустить день
  ├─ Макс. размер позиции по capacity: {cap_med} (медиана), {cap_p10} (плохой день)
  └─ Рассчитать размер позиции: {POSITION_SIZE[s]}

  ШАГ 2. Вход — {STRATEGY_ENTRY[s]}
  ├─ Тип заявки: ЛИМИТНАЯ (±0.1% от текущей цены)
  ├─ Если заявка не исполнена за 5 мин — отменить, войти завтра
  ├─ Направление: {"ШОРТ (продажа)" if "short" in s else "ЛОНГ (покупка)"}
  └─ Зафиксировать цену входа в журнале

  ШАГ 3. Управление позицией
  ├─ Стоп-лосс: {STOP_GUIDE[s]}
  ├─ {"Тейк-профит: не ставить фиксированный — дать дойти до выхода" if "short" not in s or s == "intraday_short" else "Тейк-профит: при достижении цели пересмотреть"}
  └─ Не добавлять к позиции против движения

  ШАГ 4. Выход — {STRATEGY_EXIT[s]}
  ├─ Тип заявки: рыночная или лимитная вблизи текущей цены
  └─ Не дожидаться аукциона закрытия (спред шире)

  ШАГ 5. Учёт издержек (round-trip)
  ├─ Комиссия брокера : ~2–4 бп
  ├─ Спред {t:<6}       : уточнить в стакане (обычно 2–10 бп)
  {"├─ Плата за займ бумаг: 2–6 бп/день (уточнить у брокера)" if "short" in s else "└─ Итого all-in      : ~4–8 бп (без займа)"}
  └─ Безубыток стратегии: {be} — сравните с вашим all-in

  ШАГ 6. Мониторинг и стоп-торговля
  ├─ Ведите журнал каждой сделки: дата, вход, выход, P&L
  ├─ Скользящая доходность за последние 20 торг. дней:
  │    если отрицательная — ПАУЗА, переоценка режима
  └─ {RISK_NOTES[s]}
""")

    print("═" * 72)
    print("  ЧТО ДЕЛАТЬ ПЕРЕД РЕАЛЬНОЙ ТОРГОВЛЕЙ")
    print("═" * 72)
    print("""
  1. Получить 2+ года истории и повторить пайплайн
     (короткая выборка 6 мес может скрывать смену режима)

  2. Бумажная торговля 3–4 недели:
     записывать сделки без реальных денег, сверять с моделью

  3. Проверить у брокера:
     • доступность шортов и реальную ставку займа
     • минимальный лот и маржинальные требования

  4. Начать с минимальной позиции:
     1 лот / 0.5–1% депозита на первые 2–3 недели

  5. Установить monthly drawdown limit:
     при просадке -3% за месяц — полная остановка и анализ

  6. Запустить Stage 8 — новостной анализ (после накопления данных @markettwits):
     python3 stat_tests.py --mode news_basket --db-user llmifistoll
     python3 stat_tests.py --mode news --ticker SBER --db-user llmifistoll
     python3 stat_tests.py --mode news_filter --ticker SBER --strategy long_overnight
     → Проверьте: меняет ли neg-сентимент overnight следующего дня?
       Если да — добавьте фильтр "не торговать после neg-новости" в правило входа.
""")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stage 7: TOP-3 стратегии + пошаговые торговые инструкции"
    )
    p.add_argument("--files", nargs="*",
                   help="Пути к *_candles.csv (по умолчанию — все в текущей папке)")
    p.add_argument("--intraday-dir", default=".",
                   help="Папка с *_intraday.csv (по умолчанию: текущая)")
    p.add_argument("--cost-side", type=float, default=0.04,
                   help="Издержки на сторону, %% (по умолчанию: 0.04)")
    p.add_argument("--top", type=int, default=3,
                   help="Сколько стратегий показать (по умолчанию: 3)")
    p.add_argument("--min-net", type=float, default=0.0,
                   help="Минимальный нетто-PnL для включения в таблицу")
    return p.parse_args()


def main():
    args = parse_args()

    # Собираем файлы
    if args.files:
        daily_files = args.files
    else:
        daily_files = sorted(glob.glob(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "*_candles.csv"
        )))

    if not daily_files:
        sys.exit("Не найдено ни одного *_candles.csv. Укажите --files или запустите из папки со скриптами.")

    intraday_dir = args.intraday_dir
    if intraday_dir == ".":
        intraday_dir = os.path.dirname(os.path.abspath(__file__))

    print(f"Анализируем {len(daily_files)} тикеров, издержки {args.cost_side}%/сторону...")
    df = run_all(daily_files, intraday_dir, args.cost_side)

    if df.empty:
        sys.exit("Нет данных для анализа.")

    # ── Сводная таблица: нетто + capacity ────────────────────────────────────
    print("\n" + "═" * 80)
    print("  СВОДНАЯ ТАБЛИЦА: нетто-PnL и макс. дневной объём покупки (10% участия)")
    print("═" * 80)

    # Pivot нетто по стратегиям
    pivot = df.pivot_table(
        index="ticker", columns="strategy", values="net_%", aggfunc="first"
    ).round(1)

    # Capacity: берём max среди стратегий для тикера (одно значение на тикер)
    cap_by_ticker = df.groupby("ticker")["cap_rub"].max()
    cap_p10_by_ticker = df.groupby("ticker")["cap_p10_rub"].max()
    pivot["cap_медиана_₽"] = cap_by_ticker.apply(fmt_rub)
    pivot["cap_10пц_₽"]   = cap_p10_by_ticker.apply(fmt_rub)

    print(pivot.to_string())
    print("\n  cap_медиана_₽ — типичный макс. объём одной ноги (10% от бара закрытия)")
    print("  cap_10пц_₽    — в плохой день (10-й перцентиль)")

    # ── TOP-N ────────────────────────────────────────────────────────────────
    profitable = df[df["net_%"] > args.min_net].copy()
    profitable = profitable.sort_values("net_%", ascending=False)
    top3 = profitable.head(args.top)

    if top3.empty:
        print("\nНет прибыльных стратегий при заданных параметрах.")
        return

    # Добавляем отформатированную capacity в топ-таблицу
    top3 = top3.copy()
    top3["cap_₽"] = top3["cap_rub"].apply(fmt_rub)

    print(f"\n\n{'═'*80}")
    print(f"  TOP-{args.top} по нетто-доходности")
    print(f"{'═'*80}")
    print(top3[["ticker","strategy","net_%","pct_mon","oos","mc_p","sh_p","be_bp","cap_₽"]].to_string(index=False))

    print_instructions(top3, args.cost_side)


if __name__ == "__main__":
    main()

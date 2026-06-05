#!/usr/bin/env python3
"""
Stages 2, 4, 5, 8: статистические тесты, отделяющие эдж от сноса и случайности.

  --mode decompose          Stage 2:  овернайт vs интрадей + gap-анализ
  --mode significance       Stage 4:  Марков + Монте-Карло + shuffle
  --mode costs              Stage 5:  чувствительность нетто-PnL к издержкам + безубыток
  --mode intraday           微структура: марков-тест и реверсия на 5-мин барах
  --mode crosscheck         Stage 4b: кросс-инструментальная проверка
  --mode capacity           Stage 5b: максимальный объём покупки
  --mode white_reality      Stage 4c: White's Reality Check (anti data-snooping)
  --mode pbo                Stage 4d: Probability of Backtest Overfitting (CSCV)
  --mode regime             Stage 2b: анализ рыночных режимов (Bull/Bear/Sideways/HMM)
  --mode tail_risk          Stage 5c: VaR/CVaR/Skewness/Kurtosis/Tail Risk
  --mode news               Stage 8:  влияние новостей @markettwits (требует БД)
  --mode news_basket        Stage 8:  сводная таблица по всем тикерам
  --mode news_filter        Stage 8:  бэктест стратегии с фильтром по сентименту

    python3 stat_tests.py --mode significance  --daily sber_candles.csv
    python3 stat_tests.py --mode white_reality --daily sber_candles.csv --cost-side 0.04
    python3 stat_tests.py --mode pbo           --daily sber_candles.csv --cost-side 0.04
    python3 stat_tests.py --mode regime        --daily sber_candles.csv
    python3 stat_tests.py --mode tail_risk     --daily sber_candles.csv --strategy long_overnight
    python3 stat_tests.py --mode news          --ticker SBER --db-user llmifistoll
"""
import argparse
import numpy as np
import pandas as pd

try:
    from scipy.stats import chi2_contingency
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def load_daily(path):
    d = pd.read_csv(path); d["date"] = pd.to_datetime(d["date"]).dt.date
    d = d.sort_values("date").reset_index(drop=True)
    d["intraday"] = (d["close"] / d["open"] - 1) * 100
    d["overnight"] = (d["open"] / d["close"].shift(1) - 1) * 100
    d["total"] = (d["close"] / d["close"].shift(1) - 1) * 100
    return d


def decompose(d):
    dd = d.dropna(subset=["overnight"])
    print(f"ДЕКОМПОЗИЦИЯ (n={len(dd)})")
    print(f"  Овернайт close->open: {dd['overnight'].sum():+.1f}% | ср/день {dd['overnight'].mean():+.3f}%")
    print(f"  Интрадей open->close: {dd['intraday'].sum():+.1f}% | ср/день {dd['intraday'].mean():+.3f}%")
    print(f"  Buy&hold:             {dd['total'].sum():+.1f}%")
    print(f"  -> движение живёт {'НОЧЬЮ' if abs(dd['overnight'].sum())>abs(dd['intraday'].sum()) else 'ВНУТРИ ДНЯ'}; "
          f"стройте стратегию под этот сегмент.")
    gap_analysis(d)


def gap_analysis(d, sma=20):
    """Разделяет овернайт-гэп на 'по тренду' и 'против тренда'.
    Тренд = положение цены относительно SMA(sma) на момент прошлого закрытия."""
    d = d.copy()
    d["sma"] = d["close"].rolling(sma).mean()
    d["trend_up"] = d["close"].shift(1) > d["sma"].shift(1)   # тренд на момент входа в ночь
    g = d.dropna(subset=["overnight", "trend_up"])
    # гэп по тренду: вверх в аптренде или вниз в даунтренде
    with_trend = g[((g["overnight"] > 0) & g["trend_up"]) | ((g["overnight"] < 0) & ~g["trend_up"])]
    against = g[((g["overnight"] > 0) & ~g["trend_up"]) | ((g["overnight"] < 0) & g["trend_up"])]
    print(f"\n  ГЭП-АНАЛИЗ овернайта (тренд по SMA{sma}):")
    print(f"    гэп ПО тренду:     сумма {with_trend['overnight'].sum():+.1f}% | ср {with_trend['overnight'].mean():+.3f}% | ночей {len(with_trend)}")
    print(f"    гэп ПРОТИВ тренда: сумма {against['overnight'].sum():+.1f}% | ср {against['overnight'].mean():+.3f}% | ночей {len(against)}")
    # где живёт премия?
    tot = g["overnight"].sum()
    if abs(tot) > 1e-9:
        share = with_trend["overnight"].sum() / tot * 100
        print(f"    -> {share:.0f}% овернайт-премии приходится на гэпы ПО тренду; "
              f"возможно, премию стоит брать только в этом сценарии.")


def markov(returns, name="дневное направление"):
    s = (returns > 0).astype(int).values
    P = np.zeros((2, 2))
    for a, b in zip(s[:-1], s[1:]):
        P[a, b] += 1
    Pn = P / P.sum(1, keepdims=True)
    print(f"\nМАРКОВ-ТЕСТ ({name}):")
    print(f"  из ВНИЗ -> вверх {Pn[0,1]:.3f} | из ВВЕРХ -> вверх {Pn[1,1]:.3f} | безусл {s.mean():.3f}")
    if HAS_SCIPY:
        chi2, p, _, _ = chi2_contingency(P)
        verdict = "ЕСТЬ память (направление предсказуемо)" if p < 0.05 else "НЕТ памяти (random-walk-подобно)"
        print(f"  chi2 p={p:.4f} -> {verdict}")
    ac = [np.corrcoef(returns.values[:-k], returns.values[k:])[0, 1] for k in range(1, 6)]
    print(f"  автокорреляция лаги 1-5: {[round(x,3) for x in ac]} (близко к 0 -> непредсказуемо)")


def monte_carlo(returns, cost_rt, sims=20000, seed=42):
    np.random.seed(seed)
    r = returns.dropna().values; N = len(r)
    rand_dir = np.random.choice([-1, 1], (sims, N))
    pnl = (rand_dir * -r - cost_rt).sum(1)
    short_all = (-r - cost_rt).sum()
    pct = (pnl < short_all).mean() * 100
    print(f"\nМОНТЕ-КАРЛО ({sims} симуляций, издержки {cost_rt}% round-trip):")
    print(f"  Случайное направление: ср={pnl.mean():+.1f}% [{np.percentile(pnl,5):+.1f}..{np.percentile(pnl,95):+.1f}]")
    print(f"  'Всегда шорт' = {short_all:+.1f}% -> перцентиль {pct:.0f}% "
          f"(p={1-pct/100:.2f}; нужен <0.05 чтобы отвергнуть случайность)")


def shuffle_test(returns, cost_rt, sims=3000, seed=1):
    np.random.seed(seed)
    r = returns.dropna().values

    def trend_strat(series):
        dd = pd.DataFrame({"x": series})
        reg = dd["x"].rolling(20).sum().shift(1) < 0
        return (-dd["x"] - cost_rt).where(reg).dropna().sum()

    real = trend_strat(pd.Series(r))
    sh = np.array([trend_strat(pd.Series(np.random.permutation(r))) for _ in range(sims)])
    p = (sh >= real).mean()
    print(f"\nSHUFFLE-ТЕСТ (трендовая логика 'шорт когда 20-дн сумма<0'):")
    print(f"  реальный порядок={real:+.1f}% | перемешанный ср={sh.mean():+.1f}% "
          f"[{np.percentile(sh,5):+.1f}..{np.percentile(sh,95):+.1f}]")
    print(f"  p={p:.3f} -> {'есть временная структура' if p<0.05 else 'структуры нет'} "
          f"(осторожно: при нескольких тестах p~0.04 = look-elsewhere)")


def costs(d):
    g = (-d["intraday"]).dropna(); n = len(g); G = g.sum()
    print(f"ЧУВСТВИТЕЛЬНОСТЬ К ИЗДЕРЖКАМ (intraday_short, n={n}, валово {G:+.1f}%)")
    print(f"  {'round-trip':>11} | {'нетто':>8}")
    for rt in [0.04, 0.08, 0.10, 0.12, 0.16]:
        print(f"  {rt:>10.2f}% | {G - rt*n:>+7.1f}%")
    print(f"  БЕЗУБЫТОК round-trip = {G/n:.4f}% (= {G/n*100:.2f} б.п.)")
    print(f"  -> сравните с вашей комиссией ПЛЮС спред/проскальзывание. "
          f"Если безубыток <= all-in костов — стратегия не торгуема.")


def intraday_micro(path, cost_rt):
    intr = pd.read_csv(path); intr["dt"] = pd.to_datetime(intr["datetime"])
    intr["date"] = intr["dt"].dt.date; intr["mins"] = intr["dt"].dt.hour * 60 + intr["dt"].dt.minute
    intr = intr[(intr["mins"] >= 420) & (intr["mins"] <= 1379)].sort_values("dt")
    intr["c2c"] = intr.groupby("date")["close"].pct_change() * 100
    intr["ret"] = (intr["close"] / intr["open"] - 1) * 100
    intr["next"] = intr.groupby("date")["c2c"].shift(-1)
    markov(intr["c2c"].dropna(), "5-мин направление")
    v = intr.dropna(subset=["next", "ret"])
    print(f"\nОБЪЁМ как предиктор (n={len(v)}):")
    intr["vrel"] = intr["volume"] / intr.groupby("date")["volume"].transform(
        lambda x: x.rolling(12, min_periods=3).mean())
    vv = intr.dropna(subset=["vrel"]).join(intr["next"], rsuffix="_n")
    print(f"  corr(объём, знак след.бара) = {v['ret'].corr(np.sign(v['next'])):+.3f} (направление)")
    print(f"  corr(тек.доходность, след.) = {v['ret'].corr(v['next']):+.3f} (реверсия если <0)")
    bc = v["ret"].corr(v["next"])
    sig = -np.sign(v["ret"].values) if bc < 0 else np.sign(v["ret"].values)
    gross = (sig * v["next"].values).sum(); net = gross - cost_rt * len(v)
    be = gross / len(v)
    print(f"  Реверсия валово {gross:+.0f}% | нетто {net:+.0f}% | безубыток {be:.4f}% ({be*100:.2f} б.п.)")
    print(f"  -> если безубыток в б.п. много меньше costов, эдж РЕАЛЬНЫЙ но НЕТОРГУЕМЫЙ (микроструктура).")


def crosscheck(paths, kind, cost_rt):
    """Прогон одной дневной стратегии по нескольким бумагам — переносится ли эдж."""
    print(f"КРОСС-ПРОВЕРКА стратегии '{kind}' по {len(paths)} бумагам (round-trip {cost_rt}%):")
    print(f"  {'бумага':<22}{'валово':>9}{'нетто':>9}{'все OOS>0':>11}")
    survive = 0
    for p in paths:
        d = load_daily(p)
        d["overnight"] = (d["open"] / d["close"].shift(1) - 1) * 100
        series = {"intraday_short": -d["intraday"], "short_hold": -d["total"],
                  "long_overnight": d["overnight"], "long_intraday": d["intraday"]}[kind]
        g = series.dropna(); net = (g - cost_rt).dropna()
        h = len(net) // 3
        oos = [net.iloc[:h].sum(), net.iloc[h:2*h].sum(), net.iloc[2*h:].sum()]
        ok = (net.sum() > 0) and all(x > 0 for x in oos)
        survive += ok
        name = p.split("/")[-1].replace("_candles.csv", "")
        print(f"  {name:<22}{g.sum():>+8.1f}%{net.sum():>+8.1f}%{('ДА' if ok else 'нет'):>11}")
    print(f"  -> эдж переносится на {survive}/{len(paths)} бумаг. "
          f"{'Похоже на структурную аномалию.' if survive==len(paths) else 'НЕ универсален -> захват премии/режима, не альфа.'}")



def capacity(path, participation=0.10):
    """Оценка ёмкости: какой ОБЪЁМ можно исполнить, не двигая цену, по окнам входа/выхода.
    Допущение: безопасно быть не более participation (доля) от объёма окна.
    Ёмкость в рублях = participation * объём_окна(шт) * цена."""
    intr = pd.read_csv(path); intr["dt"] = pd.to_datetime(intr["datetime"])
    intr["date"] = intr["dt"].dt.date; intr["mins"] = intr["dt"].dt.hour * 60 + intr["dt"].dt.minute
    intr = intr[(intr["mins"] >= 420) & (intr["mins"] <= 1379)].sort_values("dt")
    g = intr.groupby("date")
    # объём в окнах исполнения (в штуках) и цена там же
    open_bar = g.first()                      # бар открытия (~07:00)
    close_bar = g.last()                       # бар закрытия
    fh = intr[intr["mins"] < 480].groupby("date")["volume"].sum()  # первый час
    fh_price = intr[intr["mins"] < 480].groupby("date")["close"].last()

    def cap(vol_series, price_series):
        v = vol_series.reindex(price_series.index)
        rub = participation * v * price_series
        return rub.dropna()

    windows = {
        "открытие (1 бар)": cap(open_bar["volume"], open_bar["open"]),
        "закрытие (1 бар)": cap(close_bar["volume"], close_bar["close"]),
        "первый час (fade_first_hour)": cap(fh, fh_price),
    }
    print(f"CAPACITY-АНАЛИЗ (макс. участие {participation*100:.0f}% от объёма окна):")
    print(f"  {'окно исполнения':<32}{'медиана ₽':>14}{'10-й перцентиль ₽':>20}")
    for name, rub in windows.items():
        med = rub.median(); p10 = rub.quantile(0.10)
        print(f"  {name:<32}{med:>13,.0f}{p10:>19,.0f}".replace(",", " "))
    print(f"  -> это потолок ОДНОЙ ноги без заметного импакта. Для fade_first_hour смотрите")
    print(f"     строку 'первый час': в неликвидное утро ёмкость низкая, стратегия не масштабируется.")
    print(f"     Для long_overnight ёмкость = минимум из 'открытие' и 'закрытие'.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True,
                   choices=["decompose", "significance", "costs", "intraday",
                            "crosscheck", "capacity",
                            "white_reality", "pbo", "regime", "tail_risk",
                            "news", "news_basket", "news_filter"])
    p.add_argument("--daily",    default="lukoil_candles.csv")
    p.add_argument("--intraday", default="lukoil_intraday.csv")
    p.add_argument("--cost-side", type=float, default=0.04)
    p.add_argument("--participation", type=float, default=0.10)
    p.add_argument("--files",    nargs="+", help="список CSV для --mode crosscheck")
    p.add_argument("--strategy", default="long_overnight")
    # --- Stage 8: новостной анализ ---
    p.add_argument("--ticker",   default=None,        help="тикер для --mode news*")
    p.add_argument("--db-host",  default="localhost",  help="PostgreSQL host")
    p.add_argument("--db-port",  type=int, default=5432)
    p.add_argument("--db-name",  default="market_data")
    p.add_argument("--db-user",  default="llmifistoll")
    p.add_argument("--db-pass",  default="")
    a = p.parse_args()
    cost_rt = 2 * a.cost_side

    # ── Stage 8 — новостной анализ (TG_ENABLED) ──────────────────────────────
    # ВРЕМЕННО ОТКЛЮЧЕНО: включить после настройки TG-мониторинга и накопления данных.
    # Для включения: раскомментировать весь блок ниже.
    #
    if a.mode in ("news", "news_basket", "news_filter"):
        print(
            "\n⚠️  Stage 8 (новостной анализ) временно отключён.\n"
            "   Настройте TG-мониторинг (run_monitor.py --auth) и накопите данные,\n"
            "   затем раскомментируйте TG_ENABLED-блок в stat_tests.py.\n"
        )
        return
    #
    # TG_ENABLED: раскомментировать блок ниже для включения Stage 8
    #
    # if a.mode in ("news", "news_basket", "news_filter"):
    #     try:
    #         from news_analysis import (
    #             get_conn, analyze_basket, analyze_ticker,
    #             analyze_sentiment_filter, load_news_candles, load_all_tickers,
    #         )
    #     except ImportError:
    #         import sys; sys.exit("Не найден news_analysis.py рядом с stat_tests.py")
    #
    #     conn = get_conn(a.db_host, a.db_port, a.db_name, a.db_user, a.db_pass)
    #     print("\n⚠️  Аналитика, не инвестиционная рекомендация.\n")
    #
    #     if a.mode == "news_basket":
    #         analyze_basket(conn)
    #     elif a.mode == "news_filter":
    #         if not a.ticker:
    #             import sys; sys.exit("Укажите --ticker")
    #         analyze_sentiment_filter(conn, a.ticker.upper(), a.strategy)
    #     else:  # news
    #         tickers = [a.ticker.upper()] if a.ticker else load_all_tickers(conn)
    #         for t in tickers:
    #             df = load_news_candles(conn, t)
    #             analyze_ticker(df, t)
    #     conn.close()
    #     return

    if a.mode == "capacity":
        capacity(a.intraday, a.participation); return
    if a.mode == "crosscheck":
        crosscheck(a.files or [a.daily], a.strategy, cost_rt); return
    if a.mode == "intraday":
        intraday_micro(a.intraday, cost_rt); return

    # ── Stage 4c, 4d, 2b, 5c — делегируем в advanced_stats.py ───────────────
    if a.mode in ("white_reality", "pbo", "regime", "tail_risk"):
        try:
            import advanced_stats as adv
        except ImportError:
            import sys
            sys.exit("Не найден advanced_stats.py рядом с stat_tests.py")
        d_adv = adv.load_daily(a.daily)
        ticker = a.daily.split("/")[-1].replace("_candles.csv","").upper()
        print(f"\n  Тикер: {ticker}  |  Дней: {len(d_adv)}\n"
              f"  ⚠️  Аналитика, не инвестиционная рекомендация.\n")
        if a.mode == "white_reality":
            adv.white_reality_check(d_adv, cost_rt, n_boot=10_000)
        elif a.mode == "pbo":
            adv.pbo_cscv(d_adv, cost_rt, S=16)
        elif a.mode == "regime":
            adv.regime_analysis(d_adv, cost_rt)
        elif a.mode == "tail_risk":
            adv.tail_risk(d_adv, cost_rt, strategy=a.strategy)
        return

    d = load_daily(a.daily)
    if a.mode == "decompose":
        decompose(d)
    elif a.mode == "significance":
        markov(d["intraday"].dropna())
        monte_carlo(d["intraday"], cost_rt)
        shuffle_test(d["intraday"], cost_rt)
    elif a.mode == "costs":
        costs(d)


if __name__ == "__main__":
    main()

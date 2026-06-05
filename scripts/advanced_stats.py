#!/usr/bin/env python3
"""
Продвинутые статистические тесты для Strategy Edge Validator.

Модули:
  --mode white_reality   Stage 4c: White's Reality Check (anti data-snooping)
  --mode pbo             Stage 4d: Probability of Backtest Overfitting (CSCV)
  --mode regime          Stage 2b: Определение рыночных режимов + P&L по режимам
  --mode tail_risk       Stage 5c: Хвостовые риски (VaR, CVaR, Skew, Kurt)

Запуск:
    python3 advanced_stats.py --mode white_reality --daily sber_candles.csv --cost-side 0.04
    python3 advanced_stats.py --mode pbo            --daily sber_candles.csv --cost-side 0.04
    python3 advanced_stats.py --mode regime         --daily sber_candles.csv
    python3 advanced_stats.py --mode tail_risk      --daily sber_candles.csv --strategy long_overnight

Зависимости:
    pip install pandas numpy scipy
    pip install hmmlearn  # опционально, для HMM-режимов
"""
from __future__ import annotations

import argparse
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from hmmlearn import hmm as hmmlib
    HAS_HMM = True
except ImportError:
    HAS_HMM = False


# ── Загрузка данных ───────────────────────────────────────────────────────────

def load_daily(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["date"]      = pd.to_datetime(d["date"]).dt.date
    d              = d.sort_values("date").reset_index(drop=True)
    d["intraday"]  = (d["close"] / d["open"]              - 1) * 100
    d["overnight"] = (d["open"]  / d["close"].shift(1)    - 1) * 100
    d["total"]     = (d["close"] / d["close"].shift(1)    - 1) * 100
    d["log_ret"]   = np.log(d["close"] / d["close"].shift(1))
    return d


# ── Вспомогательные стратегии (те же, что в top3_report.py) ───────────────────

STRATEGIES = {
    "intraday_short": lambda d, c: (-d["intraday"].dropna().sum(),
                                     -d["intraday"].dropna()),
    "long_overnight": lambda d, c: ( d["overnight"].dropna().sum(),
                                      d["overnight"].dropna()),
    "short_hold":     lambda d, c: (-d["total"].dropna().sum(),
                                     -d["total"].dropna()),
    "long_intraday":  lambda d, c: ( d["intraday"].dropna().sum(),
                                      d["intraday"].dropna()),
}

def net_pnl(returns: pd.Series, cost_rt: float) -> float:
    return returns.sum() - cost_rt * len(returns)


# ════════════════════════════════════════════════════════════════════════════════
# Stage 4c — White's Reality Check
# ════════════════════════════════════════════════════════════════════════════════

def white_reality_check(d: pd.DataFrame, cost_rt: float,
                         n_boot: int = 10_000, seed: int = 42) -> None:
    """
    White (2000) Reality Check.

    Отвечает на вопрос: «Лучшая стратегия в нашем наборе значимо лучше,
    чем лучшая стратегия в случайном наборе такого же размера?»

    Алгоритм:
      1. Вычисляем фактические net-PnL всех стратегий.
      2. Берём лучший net-PnL как test-stat.
      3. Генерируем N bootstrap-выборок (с заменой) для каждой стратегии,
         вычисляем max net-PnL в каждой выборке.
      4. p-value = доля bootstrap-максимумов ≥ фактического максимума.
    """
    print("═" * 64)
    print("  Stage 4c — WHITE'S REALITY CHECK (anti data-snooping)")
    print("═" * 64)

    # Фактические returns для каждой стратегии
    ret_map: dict[str, pd.Series] = {}
    net_map: dict[str, float]     = {}
    for name, fn in STRATEGIES.items():
        try:
            _, ret = fn(d, cost_rt)
            ret = ret.dropna()
            if len(ret) < 30:
                continue
            n = net_pnl(ret, cost_rt)
            ret_map[name] = ret.values
            net_map[name] = n
        except Exception:
            pass

    if not net_map:
        print("  Недостаточно данных"); return

    best_name = max(net_map, key=net_map.get)
    best_net  = net_map[best_name]

    print(f"\n  Стратегий в наборе: {len(net_map)}")
    for n, v in sorted(net_map.items(), key=lambda x: -x[1]):
        mark = " ← лучшая" if n == best_name else ""
        print(f"    {n:<20}: {v:+.2f}%{mark}")

    # Bootstrap
    rng = np.random.default_rng(seed)
    boot_max = []
    # Выравниваем длины массивов по минимальному
    min_T = min(len(v) for v in ret_map.values())
    ret_arrays = [v[:min_T] for v in ret_map.values()]
    T = min_T

    for _ in range(n_boot):
        idx = rng.integers(0, T, size=T)
        boot_nets = [arr[idx].sum() - cost_rt * T for arr in ret_arrays]
        boot_max.append(max(boot_nets))

    boot_max = np.array(boot_max)
    p_val    = np.mean(boot_max >= best_net)
    pct      = np.mean(boot_max < best_net) * 100

    print(f"\n  Тест (N bootstrap = {n_boot:,}):")
    print(f"  Лучшая стратегия '{best_name}': net = {best_net:+.2f}%")
    print(f"  Bootstrap-макс: ср = {boot_max.mean():+.2f}% | 95-й перц = {np.percentile(boot_max, 95):+.2f}%")
    print(f"  Перцентиль лучшей стратегии: {pct:.0f}-й (p = {p_val:.3f})")

    if p_val < 0.05:
        print(f"\n  ✅ Лучшая стратегия значимо превосходит случайный набор (p={p_val:.3f} < 0.05)")
        print(f"     Вывод: результат устойчив к data-snooping на {len(net_map)} стратегиях")
    elif p_val < 0.10:
        print(f"\n  ⚠️  Граничный результат (p={p_val:.3f}). Осторожно: look-elsewhere эффект")
    else:
        print(f"\n  ❌ Лучшая стратегия НЕ значимо лучше случайного набора (p={p_val:.3f} ≥ 0.05)")
        print(f"     Вывод: прибыль объясняется перебором {len(net_map)} стратегий, не эджем")


# ════════════════════════════════════════════════════════════════════════════════
# Stage 4d — Probability of Backtest Overfitting (CSCV)
# Bailey, López de Prado, Zhu (2016)
# ════════════════════════════════════════════════════════════════════════════════

def pbo_cscv(d: pd.DataFrame, cost_rt: float,
              S: int = 16, seed: int = 42) -> None:
    """
    Combinatorially Symmetric Cross-Validation (CSCV).

    Алгоритм:
      1. Делим временной ряд на S равных частей.
      2. Перебираем все C(S, S//2) разбиений на in-sample (IS) и out-of-sample (OOS).
      3. В каждом разбиении выбираем лучшую стратегию по IS.
      4. Смотрим её ранг в OOS.
      5. PBO = доля разбиений, где лучшая IS-стратегия хуже медианы в OOS.

    PBO ≈ 0.5 → стратегия отобрана случайно
    PBO < 0.1 → низкая вероятность переобучения
    PBO > 0.5 → скорее всего переобучена
    """
    from itertools import combinations

    print("═" * 64)
    print("  Stage 4d — PBO: PROBABILITY OF BACKTEST OVERFITTING (CSCV)")
    print("  Bailey, López de Prado, Zhu (2016)")
    print("═" * 64)

    # Получаем доходности всех стратегий
    ret_map: dict[str, np.ndarray] = {}
    for name, fn in STRATEGIES.items():
        try:
            _, ret = fn(d, cost_rt)
            ret = ret.dropna().values
            if len(ret) >= S * 4:
                ret_map[name] = ret
        except Exception:
            pass

    if len(ret_map) < 2:
        print("  Нужно ≥ 2 стратегии с достаточным числом наблюдений"); return

    # Выравниваем длины
    min_len = min(len(v) for v in ret_map.values())
    ret_matrix = np.vstack([v[:min_len] for v in ret_map.values()])  # (N_strat × T)
    N_strat, T = ret_matrix.shape
    names_list = list(ret_map.keys())

    chunk = T // S
    if chunk < 2:
        print(f"  Слишком мало данных для S={S} частей. Уменьшите S."); return

    T_use    = chunk * S
    ret_cut  = ret_matrix[:, :T_use]
    chunks   = [ret_cut[:, i*chunk:(i+1)*chunk] for i in range(S)]

    # Все комбинации S//2 из S
    S2 = S // 2
    all_combos = list(combinations(range(S), S2))
    # Ограничиваем до 1000 для скорости
    rng = np.random.default_rng(seed)
    if len(all_combos) > 1000:
        idx_sel = rng.choice(len(all_combos), 1000, replace=False)
        all_combos = [all_combos[i] for i in idx_sel]

    overfit_count = 0
    logit_vals    = []

    for is_idx in all_combos:
        oos_idx = tuple(i for i in range(S) if i not in is_idx)

        is_ret  = np.hstack([chunks[i] for i in is_idx])   # (N × T/2)
        oos_ret = np.hstack([chunks[i] for i in oos_idx])

        is_net  = is_ret.sum(axis=1)  - cost_rt * is_ret.shape[1]
        oos_net = oos_ret.sum(axis=1) - cost_rt * oos_ret.shape[1]

        best_is  = int(np.argmax(is_net))
        rank_oos = int(np.sum(oos_net > oos_net[best_is]))  # сколько стратегий лучше
        pct_rank = rank_oos / (N_strat - 1) if N_strat > 1 else 0.5

        if pct_rank >= 0.5:
            overfit_count += 1

        # logit для распределения
        eps   = 1e-6
        omega = np.clip(pct_rank, eps, 1 - eps)
        logit_vals.append(np.log(omega / (1 - omega)))

    n_combos = len(all_combos)
    pbo      = overfit_count / n_combos
    logit_arr = np.array(logit_vals)

    print(f"\n  Стратегий: {N_strat}  |  Разбиений: {n_combos}  |  S={S}")
    print(f"  Лучшие IS-стратегии: {', '.join(names_list)}")
    print(f"\n  PBO = {pbo:.3f}  ({overfit_count}/{n_combos} разбиений переобучены)")
    print(f"  Логит-среднее: {logit_arr.mean():+.3f}  (< 0 = больше не-overfit)")

    if pbo < 0.10:
        verdict = "✅ Низкая вероятность переобучения"
    elif pbo < 0.30:
        verdict = "⚠️  Умеренная вероятность переобучения"
    elif pbo < 0.50:
        verdict = "🔴 Высокая вероятность переобучения"
    else:
        verdict = "🚨 Стратегия, скорее всего, переобучена (PBO ≥ 0.5)"

    print(f"\n  {verdict}")
    print(f"  Интерпретация: при случайном выборе лучшей IS-стратегии")
    print(f"  PBO = 0.50. Ваш результат PBO = {pbo:.3f}.")


# ════════════════════════════════════════════════════════════════════════════════
# Stage 2b — Режимный анализ
# ════════════════════════════════════════════════════════════════════════════════

def regime_analysis(d: pd.DataFrame, cost_rt: float,
                     atr_window: int = 14, vol_window: int = 20) -> None:
    """
    Определяет рыночные режимы и рассчитывает P&L стратегий по каждому.

    Метод A (ATR + тренд — основной):
      - Bull:      Close > SMA50 И ATR < медианы ATR
      - Bear:      Close < SMA50 И ATR < медианы ATR
      - High-Vol:  ATR > 1.5 × медианы ATR
      - Sideways:  |Close − SMA50| < 2% И ATR < медианы

    Метод B (HMM — если установлен hmmlearn):
      - 2-state Gaussian HMM на реализованной волатильности
      - State 0 / State 1 интерпретируется по средней волатильности
    """
    print("═" * 64)
    print("  Stage 2b — АНАЛИЗ РЫНОЧНЫХ РЕЖИМОВ")
    print("═" * 64)

    d = d.copy()
    d["sma50"]  = d["close"].rolling(50).mean()
    d["sma20"]  = d["close"].rolling(20).mean()

    # ATR
    d["prev_close"] = d["close"].shift(1)
    d["tr"] = np.maximum(
        d["high"] - d["low"],
        np.maximum(
            (d["high"] - d["prev_close"]).abs(),
            (d["low"]  - d["prev_close"]).abs()
        )
    )
    d["atr"] = d["tr"].rolling(atr_window).mean()
    d["rvol"] = d["log_ret"].rolling(vol_window).std() * np.sqrt(252) * 100  # годовая вол, %

    d = d.dropna(subset=["sma50", "atr", "overnight", "intraday"])
    if len(d) < 100:
        print("  Недостаточно данных для режимного анализа"); return

    atr_med = d["atr"].median()
    sma50_dev = (d["close"] - d["sma50"]).abs() / d["sma50"] * 100

    # ── Метод A: ATR + тренд ──────────────────────────────────────────────────
    conditions = [
        (d["atr"] > 1.5 * atr_med),                                         # High-Vol
        (d["close"] > d["sma50"]) & (d["atr"] <= atr_med),                  # Bull
        (d["close"] < d["sma50"]) & (d["atr"] <= atr_med),                  # Bear
    ]
    choices = ["High-Vol", "Bull", "Bear"]
    d["regime_atr"] = np.select(conditions, choices, default="Sideways")

    _print_regime_stats(d, "regime_atr", cost_rt, "Метод A: ATR + тренд (SMA50)")

    # ── Метод B: HMM ─────────────────────────────────────────────────────────
    if HAS_HMM:
        _hmm_regimes(d, cost_rt, vol_window)
    else:
        print(f"\n  Метод B (HMM): не установлен hmmlearn.")
        print(f"  Установите: pip install hmmlearn")
        # Fallback: простой квантильный режим по волатильности
        _vol_quantile_regimes(d, cost_rt)


def _print_regime_stats(d: pd.DataFrame, regime_col: str,
                         cost_rt: float, title: str) -> None:
    """Выводит P&L стратегий по режимам."""
    print(f"\n  {title}")
    print(f"  {'─'*60}")

    regime_counts = d[regime_col].value_counts()
    print(f"  {'Режим':<12} {'Дней':>6}  {'%':>5}  "
          f"{'On%/д':>8}  {'Id%/д':>8}  "
          f"{'On нетто':>10}  {'Id нетто':>10}")
    print(f"  {'─'*72}")

    for regime in ["Bull", "Bear", "High-Vol", "Sideways",
                   "Low-Vol", "State-0", "State-1"]:
        sub = d[d[regime_col] == regime]
        if len(sub) < 5:
            continue
        n   = len(sub)
        pct = n / len(d) * 100
        on_avg  = sub["overnight"].mean()
        id_avg  = sub["intraday"].mean()
        on_net  = sub["overnight"].sum() - cost_rt * n
        id_net  = -sub["intraday"].sum() - cost_rt * n  # intraday_short

        on_flag = "✅" if on_net > 0 else "❌"
        id_flag = "✅" if id_net > 0 else "❌"

        print(f"  {regime:<12} {n:>6}  {pct:>4.0f}%  "
              f"{on_avg:>+7.3f}%  {id_avg:>+7.3f}%  "
              f"{on_flag}{on_net:>+8.1f}%  {id_flag}{id_net:>+8.1f}%")

    print(f"\n  On нетто = long_overnight нетто за режим (0.08% rt)")
    print(f"  Id нетто = intraday_short нетто за режим (0.08% rt)")

    # Ключевой вывод
    regimes_df = d.groupby(regime_col).agg(
        on_net=("overnight", lambda x: x.sum() - cost_rt * len(x)),
        count=("overnight", "count")
    ).sort_values("on_net", ascending=False)

    best_r  = regimes_df.index[0]
    worst_r = regimes_df.index[-1]
    print(f"\n  Overnight-эдж максимален в режиме: {best_r}")
    print(f"  Overnight-эдж минимален в режиме:  {worst_r}")


def _hmm_regimes(d: pd.DataFrame, cost_rt: float, window: int = 20) -> None:
    """2-state Gaussian HMM на реализованной волатильности."""
    print(f"\n  Метод B: HMM (Hidden Markov Model, 2 состояния)")
    print(f"  {'─'*60}")

    X = d["rvol"].dropna().values.reshape(-1, 1)
    idx = d.index[d["rvol"].notna()]

    try:
        model = hmmlib.GaussianHMM(n_components=2, covariance_type="full",
                                    n_iter=100, random_state=42)
        model.fit(X)
        states = model.predict(X)

        # Определяем "Low-Vol" / "High-Vol" по средней волатильности состояний
        means = [X[states == s].mean() if (states == s).any() else 0 for s in range(2)]
        low_state  = int(np.argmin(means))
        high_state = int(np.argmax(means))

        d2 = d.loc[idx].copy()
        d2["hmm_state"] = states
        d2["regime_hmm"] = d2["hmm_state"].map(
            {low_state: "Low-Vol", high_state: "High-Vol"}
        )

        print(f"  State {low_state}: Low-Vol  ср.вол = {means[low_state]:.1f}%  (n={int((states==low_state).sum())})")
        print(f"  State {high_state}: High-Vol ср.вол = {means[high_state]:.1f}%  (n={int((states==high_state).sum())})")
        print(f"  Transition matrix:")
        for row in model.transmat_:
            print(f"    {row[0]:.3f}  {row[1]:.3f}")

        _print_regime_stats(d2, "regime_hmm", cost_rt, "HMM-режимы")

    except Exception as e:
        print(f"  HMM ошибка: {e}. Используем fallback.")
        _vol_quantile_regimes(d, cost_rt)


def _vol_quantile_regimes(d: pd.DataFrame, cost_rt: float) -> None:
    """Fallback: квантильный режим по реализованной волатильности."""
    print(f"\n  Метод B (fallback): квантили волатильности")
    q33 = d["rvol"].quantile(0.33)
    q67 = d["rvol"].quantile(0.67)
    d2  = d.copy()
    d2["regime_vol"] = pd.cut(d2["rvol"], bins=[-np.inf, q33, q67, np.inf],
                               labels=["Low-Vol", "Mid-Vol", "High-Vol"])
    _print_regime_stats(d2, "regime_vol", cost_rt, "Квантили волатильности")


# ════════════════════════════════════════════════════════════════════════════════
# Stage 5c — Tail Risk Analysis
# ════════════════════════════════════════════════════════════════════════════════

def tail_risk(d: pd.DataFrame, cost_rt: float, strategy: str = "long_overnight") -> None:
    """
    Анализ хвостовых рисков стратегии:
      VaR 95/99%, CVaR (Expected Shortfall) 95/99%,
      Skewness, Excess Kurtosis, Max Drawdown, Calmar Ratio,
      распределение по децилям.
    """
    print("═" * 64)
    print(f"  Stage 5c — TAIL RISK ANALYSIS: {strategy}")
    print("═" * 64)

    if strategy not in STRATEGIES:
        print(f"  Неизвестная стратегия '{strategy}'."); return

    _, ret_series = STRATEGIES[strategy](d, cost_rt)
    ret = ret_series.dropna()
    if len(ret) < 30:
        print("  Недостаточно данных (<30 сделок)."); return

    arr = ret.values

    # Базовая статистика
    mean  = arr.mean()
    med   = np.median(arr)
    std   = arr.std()
    n     = len(arr)

    print(f"\n  Сделок: {n}  |  Период: {d['date'].iloc[0]} → {d['date'].iloc[-1]}")
    print(f"\n  БАЗОВАЯ СТАТИСТИКА:")
    print(f"  Среднее       : {mean:+.4f}%")
    print(f"  Медиана       : {med:+.4f}%")
    print(f"  Std           : {std:.4f}%")

    # VaR и CVaR
    for conf in [0.95, 0.99]:
        var  = np.percentile(arr, (1 - conf) * 100)
        cvar = arr[arr <= var].mean() if (arr <= var).any() else var
        print(f"\n  {'─'*40}")
        print(f"  VaR  {conf*100:.0f}%: {var:+.4f}%  (в {conf*100:.0f}% дней потеря ≤ |VaR|)")
        print(f"  CVaR {conf*100:.0f}%: {cvar:+.4f}%  (ср. потеря в худших {(1-conf)*100:.0f}% дней)")

    # Форма распределения
    if HAS_SCIPY:
        skew = sp_stats.skew(arr)
        kurt = sp_stats.kurtosis(arr)  # excess kurtosis
        _, p_norm = sp_stats.normaltest(arr)
        print(f"\n  ФОРМА РАСПРЕДЕЛЕНИЯ:")
        print(f"  Skewness (асимметрия): {skew:+.3f}", end="  ")
        if skew < -0.5:
            print("← левый хвост (редкие крупные убытки)")
        elif skew > 0.5:
            print("← правый хвост (редкие крупные прибыли)")
        else:
            print("← приблизительно симметрично")
        print(f"  Kurtosis (эксцесс):    {kurt:+.3f}", end="  ")
        if kurt > 1:
            print("← «жирные хвосты» (leptokurtic — хвостовые события чаще нормального)")
        elif kurt < -1:
            print("← «тонкие хвосты» (platykurtic)")
        else:
            print("← близко к нормальному распределению")
        print(f"  Тест нормальности:     p={p_norm:.4f}", end="  ")
        print("← НЕ нормальное" if p_norm < 0.05 else "← близко к нормальному")
    else:
        skew = float(pd.Series(arr).skew())
        kurt = float(pd.Series(arr).kurtosis())
        print(f"\n  Skewness: {skew:+.3f}  |  Kurtosis: {kurt:+.3f}")

    # Max Drawdown на equity curve
    equity  = np.cumsum(arr)
    running = np.maximum.accumulate(equity)
    dd      = equity - running
    max_dd  = dd.min()
    calmar  = (mean * 252) / abs(max_dd) if max_dd != 0 else 0

    print(f"\n  DRAWDOWN:")
    print(f"  Max Drawdown   : {max_dd:+.2f}%")
    print(f"  Calmar Ratio   : {calmar:.3f}  (годовой доход / |MaxDD|)")

    # Profit Factor
    wins    = arr[arr > 0]
    losses  = arr[arr < 0]
    pf      = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.inf
    wr      = len(wins) / n
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_los = losses.mean() if len(losses) > 0 else 0

    print(f"\n  СООТНОШЕНИЕ ВЫИГРЫШЕЙ:")
    print(f"  Win rate       : {wr:.1%}")
    print(f"  Avg win        : {avg_win:+.4f}%  |  Avg loss: {avg_los:+.4f}%")
    print(f"  Win/Loss ratio : {abs(avg_win/avg_los):.3f}" if avg_los != 0 else "")
    print(f"  Profit Factor  : {pf:.3f}  (>1 = прибыльно)")

    # Хвостовое соотношение
    p95 = np.percentile(arr, 95)
    p05 = np.percentile(arr, 5)
    tail_ratio = abs(p95 / p05) if p05 != 0 else 0
    print(f"\n  ХВОСТОВОЕ СООТНОШЕНИЕ (95/5 перцентили):")
    print(f"  95-й перц: {p95:+.4f}%  |  5-й перц: {p05:+.4f}%  |  Ratio: {tail_ratio:.3f}")

    # Децильное распределение
    print(f"\n  ДЕЦИЛЬНОЕ РАСПРЕДЕЛЕНИЕ доходности:")
    print(f"  {'Дециль':>8}  {'Порог':>10}  {'Кол-во':>7}  {'Доля':>7}")
    print(f"  {'─'*40}")
    deciles = np.percentile(arr, np.arange(10, 100, 10))
    bins    = [-np.inf] + list(deciles) + [np.inf]
    labels  = [f"D{i}" for i in range(1, 11)]
    buckets = pd.cut(arr, bins=bins, labels=labels)
    for lbl, thresh in zip(labels, list(deciles) + [None]):
        cnt  = (buckets == lbl).sum()
        t_str = f"{thresh:+.4f}%" if thresh is not None else "> D9"
        print(f"  {lbl:>8}  {t_str:>10}  {cnt:>7}  {cnt/n:>6.0%}")

    # Итоговая оценка
    print(f"\n  {'─'*60}")
    print(f"  ОЦЕНКА ХВОСТОВОГО РИСКА:")
    risks = []
    if skew < -0.5:
        risks.append("левосторонняя асимметрия — редкие крупные убытки")
    if kurt > 2:
        risks.append(f"kurtosis={kurt:.1f} — «жирные хвосты», реальные потери > VaR")
    if abs(max_dd) > 20:
        risks.append(f"MaxDD={max_dd:.1f}% — значительная просадка")
    if pf < 1.2:
        risks.append(f"Profit Factor={pf:.2f} — слабый буфер прибыльности")
    if tail_ratio < 1.0:
        risks.append("хвост убытков больше хвоста прибылей")

    if risks:
        print("  ⚠️  Риски:")
        for r in risks:
            print(f"    • {r}")
    else:
        print("  ✅ Хвостовые риски в норме")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Продвинутые статистические тесты: White Reality Check, PBO, Regime, Tail Risk"
    )
    p.add_argument("--mode", required=True,
                   choices=["white_reality", "pbo", "regime", "tail_risk", "all"],
                   help=(
                       "white_reality — Stage 4c, anti data-snooping; "
                       "pbo          — Stage 4d, вероятность переобучения; "
                       "regime       — Stage 2b, анализ рыночных режимов; "
                       "tail_risk    — Stage 5c, VaR/CVaR/Skew/Kurt; "
                       "all          — все четыре теста"
                   ))
    p.add_argument("--daily",     default=None,              help="Путь к *_candles.csv")
    p.add_argument("--cost-side", type=float, default=0.04,  help="Издержки/сторона, %%")
    p.add_argument("--strategy",  default="long_overnight",  help="Для tail_risk")
    p.add_argument("--pbo-splits", type=int, default=16,     help="S для CSCV (чётное, ≥4)")
    p.add_argument("--n-boot",    type=int, default=10_000,  help="Симуляций для White RC")
    a = p.parse_args()

    if not a.daily:
        # Ищем первый *_candles.csv в папке скрипта
        import glob, os
        found = sorted(glob.glob(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "*_candles.csv"
        )))
        if not found:
            sys.exit("Укажите --daily путь к *_candles.csv")
        a.daily = found[0]
        print(f"Автовыбор файла: {a.daily}")

    cost_rt = a.cost_side * 2
    d = load_daily(a.daily)
    ticker = a.daily.split("/")[-1].replace("_candles.csv", "").upper()

    print(f"\n  Тикер: {ticker}  |  Дней: {len(d)}  |  Издержки: {a.cost_side}%/сторона")
    print(f"  ⚠️  Аналитика, не инвестиционная рекомендация.\n")

    modes = (["white_reality", "pbo", "regime", "tail_risk"]
             if a.mode == "all" else [a.mode])

    for mode in modes:
        print()
        if mode == "white_reality":
            white_reality_check(d, cost_rt, n_boot=a.n_boot)
        elif mode == "pbo":
            pbo_cscv(d, cost_rt, S=a.pbo_splits)
        elif mode == "regime":
            regime_analysis(d, cost_rt)
        elif mode == "tail_risk":
            tail_risk(d, cost_rt, strategy=a.strategy)


if __name__ == "__main__":
    main()

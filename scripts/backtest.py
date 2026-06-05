#!/usr/bin/env python3
"""
Stage 3: бэктест с реалистичными издержками, интрабарным стопом и OOS-сплитом.

Встроенные стратегии (--strategy):
  intraday_short   шорт по open, покрытие на close (флэт ночью)
  short_hold       шорт buy&hold (включая овернайт)
  fade_first_hour  шорт по 08:00, если 1-й час вырос > --threshold; стоп над макс 1-го часа
  short_open_tp    шорт по open, тейк-профит при -TP%, иначе выход на close

Опции: --cost-side (издержки на сторону, %), --sma (фильтр тренда, 0=выкл),
        --threshold, --tp, --stop-extra, --oos {thirds,halves,none}, --last-n.

    python3 backtest.py --strategy intraday_short --cost-side 0.04 --oos thirds
"""
import argparse
import pandas as pd
import numpy as np


def load(daily_path, intraday_path):
    d = pd.read_csv(daily_path)
    d["date"] = pd.to_datetime(d["date"]).dt.date
    d = d.sort_values("date").reset_index(drop=True)
    d["intraday"] = (d["close"] / d["open"] - 1) * 100
    d["total"] = (d["close"] / d["close"].shift(1) - 1) * 100
    intr = None
    if intraday_path:
        try:
            intr = pd.read_csv(intraday_path)
            intr["dt"] = pd.to_datetime(intr["datetime"])
            intr["date"] = intr["dt"].dt.date
            intr["mins"] = intr["dt"].dt.hour * 60 + intr["dt"].dt.minute
            intr = intr[(intr["mins"] >= 420) & (intr["mins"] <= 1379)]
            cnt = intr.groupby("date").size()
            full = cnt[cnt >= 150].index
            intr = intr[intr["date"].isin(full)].copy()
        except FileNotFoundError:
            intr = None
    return d, intr


def regime_filter(d, sma):
    if sma <= 0:
        return pd.Series(True, index=d.index)
    s = d["close"].rolling(sma).mean()
    return d["close"].shift(1) < s.shift(1)


def daily_pnl(d, sma, cost_rt, kind):
    reg = regime_filter(d, sma)
    d = d.copy()
    d["overnight"] = (d["open"] / d["close"].shift(1) - 1) * 100  # close->open
    if kind == "intraday_short":            # шорт open->close, флэт ночью
        pnl = (-d["intraday"] - cost_rt).where(reg)
    elif kind == "short_hold":              # шорт close->close (с овернайтом)
        pnl = (-d["total"] - cost_rt).where(reg)
    elif kind == "long_overnight":          # купить close, продать open (захват овернайт-премии)
        pnl = (d["overnight"] - cost_rt).where(reg)
    elif kind == "long_intraday":           # купить open, продать close
        pnl = (d["intraday"] - cost_rt).where(reg)
    else:
        raise ValueError(kind)
    return pnl


def intraday_pnl(intr, d, threshold, stop_extra, tp, cost_rt, kind, last_n):
    reg = regime_filter(d, 0)  # filter applied via daily map if needed (omitted for brevity)
    dates = sorted(intr["date"].unique())
    if last_n:
        dates = dates[-last_n:]
    trades = []
    for dt in dates:
        day = intr[intr["date"] == dt].sort_values("mins")
        if kind == "fade_first_hour":
            fh = day[day["mins"] < 480]; rest = day[day["mins"] >= 480]
            if len(fh) < 6 or len(rest) < 10:
                continue
            fh_ret = fh["close"].iloc[-1] / fh["open"].iloc[0] - 1
            if fh_ret <= threshold / 100:
                continue
            entry = rest["open"].iloc[0]
            stop = fh["high"].max() * (1 + stop_extra / 100)
            exitp, reason = None, "close"
            hi_held, lo_held = entry, entry
            for _, b in rest.iterrows():
                hi_held = max(hi_held, b["high"]); lo_held = min(lo_held, b["low"])
                if b["high"] >= stop:
                    exitp, reason = stop, "stop"; break
            if exitp is None:
                exitp = rest["close"].iloc[-1]
            gross = (entry - exitp) / entry * 100
        elif kind == "short_open_tp":
            if len(day) < 10:
                continue
            o = day["open"].iloc[0]; tgt = o * (1 - tp / 100)
            sl = o * (1 + stop_extra / 100) if stop_extra > 0 else None
            exitp, reason = None, "close"
            hi_held, lo_held = o, o
            for _, b in day.iterrows():
                hi_held = max(hi_held, b["high"]); lo_held = min(lo_held, b["low"])
                if sl and b["high"] >= sl:
                    exitp, reason = sl, "stop"; break
                if b["low"] <= tgt:
                    exitp, reason = tgt, "tp"; break
            if exitp is None:
                exitp = day["close"].iloc[-1]
            gross = (o - exitp) / o * 100; entry = o
        else:
            raise ValueError(kind)
        # MAE/MFE для шорта: adverse = рост против, favorable = падение в пользу
        mae = (hi_held - entry) / entry * 100
        mfe = (entry - lo_held) / entry * 100
        trades.append({"date": dt, "gross": gross, "net": gross - cost_rt,
                       "reason": reason, "mae": mae, "mfe": mfe})
    return pd.DataFrame(trades)


def mae_mfe_report(trades):
    """MAE (макс. ход против) / MFE (макс. ход в пользу) — диагностика стопов/тейков."""
    t = trades.dropna(subset=["mae", "mfe"])
    if t.empty:
        return
    win = t[t["net"] > 0]; loss = t[t["net"] <= 0]
    print("  MAE/MFE (экскурсии внутри сделки, % от входа):")
    print(f"    средн MAE {t['mae'].mean():.2f}% | средн MFE {t['mfe'].mean():.2f}%")
    if len(win):
        print(f"    у ПРИБЫЛЬНЫХ: средн MAE {win['mae'].mean():.2f}%, медиана {win['mae'].median():.2f}%, "
              f"90-й перцентиль {win['mae'].quantile(0.9):.2f}%")
        print(f"      -> стоп теснее ~{win['mae'].quantile(0.9):.2f}% выбил бы 10%+ будущих победителей")
    if len(loss):
        print(f"    у УБЫТОЧНЫХ: средн MFE {loss['mfe'].mean():.2f}% "
              f"(сколько недобрали до разворота — ориентир для тейка)")


def period_returns(net, dates):
    """Доходность за период, средняя за месяц и годовых (аддитивная аппроксимация %)."""
    df = pd.DataFrame({"net": net.values, "date": pd.to_datetime(pd.Series(dates).values)})
    df = df.dropna()
    if df.empty:
        return None
    df["ym"] = df["date"].dt.to_period("M")
    by_m = df.groupby("ym")["net"].agg(["sum", "size"])
    full = by_m[by_m["size"] >= 15]["sum"]  # полные месяцы
    monthly = full.mean() if len(full) else df["net"].mean() * 21
    return {"total": df["net"].sum(), "n_months_full": len(full),
            "monthly_avg": monthly, "monthly_median": full.median() if len(full) else float("nan"),
            "annualized": monthly * 12, "months_positive": int((full > 0).sum()),
            "months_total": len(full)}


def report(pnl, label, oos, dates=None):
    pnl = pnl.dropna()
    idx = pnl.index
    pnl = pnl.reset_index(drop=True)
    if len(pnl) == 0:
        print(f"{label}: нет сделок"); return
    eq = pnl.cumsum(); mdd = (eq - eq.cummax()).min()
    pf = pnl[pnl > 0].sum() / abs(pnl[pnl <= 0].sum()) if (pnl <= 0).any() else float("inf")
    print(f"\n{label}")
    print(f"  сделок={len(pnl)} win={(pnl>0).mean()*100:.0f}% ср={pnl.mean():+.3f}% "
          f"медиана={pnl.median():+.3f}% ИТОГО={pnl.sum():+.1f}%")
    print(f"  maxDD={mdd:.1f}% PF={pf:.2f} Sharpe/тр={pnl.mean()/pnl.std():.2f} "
          f"лучшая={pnl.max():+.2f}% худшая={pnl.min():+.2f}%")
    if dates is not None:
        pr = period_returns(pnl, pd.Series(dates).iloc[idx] if len(idx) == len(pnl) else dates)
        if pr:
            print(f"  ДОХОДНОСТЬ: ~{pr['monthly_avg']:+.2f}%/мес (медиана {pr['monthly_median']:+.2f}%), "
                  f"~{pr['annualized']:+.1f}% годовых* | прибыльных месяцев {pr['months_positive']}/{pr['months_total']}")
            print(f"    *аддитивная аппроксимация без реинвестирования; за {pr['months_total']} полных мес.")
    if len(pnl) > 5:
        without_top = pnl.sort_values(ascending=False).iloc[1:]
        print(f"  без лучшей сделки: ИТОГО={without_top.sum():+.1f}% (проверка на выброс)")
    if oos == "thirds":
        h = len(pnl) // 3
        q = [pnl.iloc[:h].sum(), pnl.iloc[h:2 * h].sum(), pnl.iloc[2 * h:].sum()]
        print(f"  OOS по третям: {q[0]:+.1f}% / {q[1]:+.1f}% / {q[2]:+.1f}%  "
              f"(все >0? {'ДА' if all(x > 0 for x in q) else 'НЕТ -> возможен переобучение/режим'})")
    elif oos == "halves":
        h = len(pnl) // 2
        print(f"  OOS по половинам: {pnl.iloc[:h].sum():+.1f}% / {pnl.iloc[h:].sum():+.1f}%")


def screen(d, sma, cost_rt):
    """Прогоняет все дневные стратегии и выводит ПРИБЫЛЬНЫЕ, ранжируя по доходности/мес."""
    kinds = ["intraday_short", "short_hold", "long_overnight", "long_intraday"]
    rows = []
    for k in kinds:
        pnl = daily_pnl(d, sma, cost_rt, k).dropna()
        if pnl.empty:
            continue
        idx = pnl.index
        pr = period_returns(pnl.reset_index(drop=True), d["date"].iloc[idx])
        eq = pnl.cumsum(); mdd = (eq.reset_index(drop=True) - eq.reset_index(drop=True).cummax()).min()
        h = len(pnl) // 3
        q = [pnl.iloc[:h].sum(), pnl.iloc[h:2*h].sum(), pnl.iloc[2*h:].sum()]
        oos_ok = all(x > 0 for x in q)
        rows.append({"стратегия": k, "нетто%": pnl.sum(), "мес%": pr["monthly_avg"] if pr else 0,
                     "годовых%": pr["annualized"] if pr else 0, "maxDD%": mdd,
                     "OOS_ok": oos_ok, "профит": pnl.sum() > 0})
    res = pd.DataFrame(rows).sort_values("мес%", ascending=False)
    print(f"СКРИНИНГ дневных стратегий (издержки {cost_rt}% round-trip, SMA-фильтр={sma or 'выкл'}):")
    print(f"  {'стратегия':<16}{'нетто':>9}{'%/мес':>8}{'годовых':>9}{'maxDD':>8}{'OOS✓':>6}")
    for _, r in res.iterrows():
        print(f"  {r['стратегия']:<16}{r['нетто%']:>+8.1f}%{r['мес%']:>+7.2f}%{r['годовых%']:>+8.1f}%"
              f"{r['maxDD%']:>+7.1f}%{('ДА' if r['OOS_ok'] else 'нет'):>6}")
    prof = res[res["профит"]]
    print(f"\n  ПРИБЫЛЬНЫЕ (нетто>0): {', '.join(prof['стратегия']) if len(prof) else 'нет'}")
    robust = res[res["профит"] & res["OOS_ok"]]
    print(f"  ПРИБЫЛЬНЫЕ + устойчивые по OOS: {', '.join(robust['стратегия']) if len(robust) else 'нет'}")
    print("  -> устойчивые всё равно прогоните через Stage 4 (значимость) и Stage 4b (кросс-проверка).")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--daily", default="lukoil_candles.csv")
    p.add_argument("--intraday", default="lukoil_intraday.csv")
    p.add_argument("--strategy", default="intraday_short",
                   choices=["intraday_short", "short_hold", "long_overnight", "long_intraday",
                            "fade_first_hour", "short_open_tp", "screen"])
    p.add_argument("--cost-side", type=float, default=0.04, help="издержки на одну сторону, %%")
    p.add_argument("--sma", type=int, default=0, help="SMA-фильтр тренда (0=выкл)")
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--tp", type=float, default=0.3)
    p.add_argument("--stop-extra", type=float, default=0.05)
    p.add_argument("--oos", default="thirds", choices=["thirds", "halves", "none"])
    p.add_argument("--last-n", type=int, default=0, help="последние N дней (0=все)")
    a = p.parse_args()
    cost_rt = 2 * a.cost_side

    d, intr = load(a.daily, a.intraday)
    print(f"Стратегия={a.strategy} | издержки={a.cost_side}%/сторона ({cost_rt}% round-trip) | "
          f"SMA-фильтр={a.sma or 'выкл'}")
    d["date"] = pd.to_datetime(d["date"])
    if a.strategy == "screen":
        screen(d, a.sma, cost_rt)
    elif a.strategy in ("intraday_short", "short_hold", "long_overnight", "long_intraday"):
        pnl = daily_pnl(d, a.sma, cost_rt, a.strategy)
        report(pnl, f"{a.strategy} (дневной)", a.oos, dates=d["date"])
        # MAE/MFE для держащихся ВНУТРИ дня стратегий (есть путь low/high от открытия)
        if a.strategy in ("intraday_short", "long_intraday") and "min_from_open_%" in d.columns:
            if a.strategy == "intraday_short":      # шорт от открытия
                mae = d["max_from_open_%"]; mfe = -d["min_from_open_%"]
            else:                                    # long_intraday
                mae = -d["min_from_open_%"]; mfe = d["max_from_open_%"]
            tr = pd.DataFrame({"net": pnl, "mae": mae, "mfe": mfe}).dropna()
            mae_mfe_report(tr)
    else:
        if intr is None:
            raise SystemExit("Для этой стратегии нужен интрадей-файл")
        last = a.last_n or None
        tr = intraday_pnl(intr, d, a.threshold, a.stop_extra, a.tp, cost_rt, a.strategy, last)
        if not tr.empty:
            stops = (tr["reason"] == "stop").mean() * 100
            tps = (tr["reason"] == "tp").mean() * 100
            print(f"  стоп выбит: {stops:.0f}% | тейк: {tps:.0f}%")
        report(tr["net"] if not tr.empty else pd.Series(dtype=float),
               f"{a.strategy} (интрадей)", a.oos)
        if not tr.empty:
            mae_mfe_report(tr)


if __name__ == "__main__":
    main()

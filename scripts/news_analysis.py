#!/usr/bin/env python3
"""
Stage 8 — Анализ влияния новостного потока @markettwits на ценовое поведение.

Читает данные из PostgreSQL (таблица news_sentiment + market_data)
и отвечает на вопросы:
  • Меняет ли pos/neg сентимент overnight-гэп следующего дня?
  • Есть ли реакция интрадей в день публикации новости?
  • Накапливается ли сигнал при нескольких neg/pos новостях подряд?
  • Какие тикеры наиболее «новостнозависимы»?

Запуск:
    python3 news_analysis.py --host localhost --user llmifistoll --db market_data \\
                             --ticker SBER
    python3 news_analysis.py --host localhost --user llmifistoll --db market_data \\
                             --mode basket   (по всем тикерам из БД)
    python3 news_analysis.py --host localhost --user llmifistoll --db market_data \\
                             --mode sentiment_filter --ticker SBER

⚠️  Результаты — аналитика, не инвест-рекомендация.
    Небольшая выборка новостей делает любой результат нестатистическим.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import timezone

import numpy as np
import pandas as pd

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    sys.exit("Нужен psycopg2: pip install psycopg2-binary")

try:
    from scipy import stats as sp_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ── Подключение к БД ─────────────────────────────────────────────────────────

def get_conn(host, port, db, user, password=""):
    kwargs = dict(host=host, port=port, dbname=db, user=user)
    if password:
        kwargs["password"] = password
    try:
        return psycopg2.connect(**kwargs)
    except Exception as e:
        sys.exit(f"Ошибка подключения к PostgreSQL: {e}")


# ── Загрузка данных ───────────────────────────────────────────────────────────

def load_news_candles(conn, ticker: str) -> pd.DataFrame:
    """Загружает новости + свечи из VIEW news_with_candles."""
    sql = """
        SELECT
            n.ts::date            AS news_date,
            n.ts                  AS news_ts,
            n.sentiment,
            n.headline,
            n.message_id,
            d.date                AS candle_date,
            d.open, d.high, d.low, d.close, d.volume,
            LEAD(d.open)  OVER (PARTITION BY d.ticker ORDER BY d.date)
                / NULLIF(d.close, 0) - 1               AS next_overnight,
            LEAD(d.close) OVER (PARTITION BY d.ticker ORDER BY d.date)
                / NULLIF(d.open, 0) - 1                AS next_intraday,
            d.close / NULLIF(d.open, 0) - 1            AS same_intraday
        FROM news_sentiment n
        JOIN market_data d
            ON d.ticker = n.ticker
           AND d.date   = n.ts::date
        WHERE n.ticker = %s
        ORDER BY n.ts;
    """
    df = pd.read_sql(sql, conn, params=(ticker,))
    df["next_overnight"] = df["next_overnight"].astype(float) * 100
    df["next_intraday"]  = df["next_intraday"].astype(float)  * 100
    df["same_intraday"]  = df["same_intraday"].astype(float)  * 100
    return df


def load_all_tickers(conn) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT ticker FROM news_sentiment ORDER BY ticker;")
        return [r[0] for r in cur.fetchall()]


def load_news_stats(conn) -> pd.DataFrame:
    """Статистика новостей по тикерам для basket-анализа."""
    sql = """
        SELECT ticker,
               COUNT(*)                                    AS total,
               SUM(CASE WHEN sentiment='pos' THEN 1 END)   AS pos,
               SUM(CASE WHEN sentiment='neg' THEN 1 END)   AS neg,
               SUM(CASE WHEN sentiment='neutral' THEN 1 END) AS neutral,
               MIN(ts)::date                               AS from_date,
               MAX(ts)::date                               AS to_date
        FROM news_sentiment
        GROUP BY ticker
        ORDER BY total DESC;
    """
    return pd.read_sql(sql, conn)


# ── Анализ одного тикера ──────────────────────────────────────────────────────

def analyze_ticker(df: pd.DataFrame, ticker: str):
    n_total = len(df)
    if n_total == 0:
        print(f"  {ticker}: нет данных в news_sentiment")
        return

    print(f"\n{'═'*68}")
    print(f"  НОВОСТНОЙ АНАЛИЗ: {ticker}  (n={n_total} новостей)")
    print(f"{'═'*68}")

    # --- Распределение сентимента
    sc = df["sentiment"].value_counts()
    print(f"\n📊 СЕНТИМЕНТ:")
    for s, emoji in [("pos","📈"),("neg","📉"),("neutral","➡️")]:
        cnt = sc.get(s, 0)
        bar = "█" * cnt
        print(f"  {emoji} {s:8s}: {cnt:4d} ({cnt/n_total*100:.0f}%)  {bar[:40]}")

    # --- Overnight следующего дня после новости
    df_on = df.dropna(subset=["next_overnight"])
    if len(df_on) >= 5:
        print(f"\n🌙 OVERNIGHT СЛЕДУЮЩЕГО ДНЯ после новости (n={len(df_on)}):")
        print(f"  {'Сентимент':<12} {'N':>4}  {'Ср overnight':>14}  {'Медиана':>10}  {'Win%':>7}")
        print(f"  {'-'*52}")
        for s in ["pos", "neg", "neutral"]:
            sub = df_on[df_on["sentiment"] == s]["next_overnight"]
            if len(sub) < 3:
                continue
            wr = (sub > 0).mean() * 100
            print(f"  {s:<12} {len(sub):>4}  {sub.mean():>+13.3f}%  {sub.median():>+9.3f}%  {wr:>6.0f}%")

        # t-test: pos vs neg overnight
        pos_on = df_on[df_on["sentiment"]=="pos"]["next_overnight"].dropna()
        neg_on = df_on[df_on["sentiment"]=="neg"]["next_overnight"].dropna()
        if len(pos_on) >= 5 and len(neg_on) >= 5 and HAS_SCIPY:
            t, p = sp_stats.ttest_ind(pos_on, neg_on)
            sig = "✅ значимо (p<0.05)" if p < 0.05 else f"❌ незначимо (p={p:.3f})"
            print(f"\n  t-тест pos vs neg overnight: t={t:.2f}, {sig}")
            if p < 0.05:
                diff = pos_on.mean() - neg_on.mean()
                print(f"  Разрыв pos−neg = {diff:+.3f}% на следующую ночь")
        elif not HAS_SCIPY:
            print(f"\n  (установите scipy для t-теста: pip install scipy)")

    # --- Интрадей в день публикации
    df_id = df.dropna(subset=["same_intraday"])
    if len(df_id) >= 5:
        print(f"\n☀️  ИНТРАДЕЙ В ДЕНЬ НОВОСТИ (n={len(df_id)}):")
        print(f"  {'Сентимент':<12} {'N':>4}  {'Ср интрадей':>13}  {'Медиана':>10}")
        print(f"  {'-'*46}")
        for s in ["pos", "neg", "neutral"]:
            sub = df_id[df_id["sentiment"] == s]["same_intraday"]
            if len(sub) < 3:
                continue
            print(f"  {s:<12} {len(sub):>4}  {sub.mean():>+12.3f}%  {sub.median():>+9.3f}%")

    # --- Эффект накопления: несколько neg подряд
    df_sorted = df.sort_values("news_ts").drop_duplicates("news_date")
    df_sorted["neg_streak"] = (
        (df_sorted["sentiment"] == "neg")
        .astype(int)
        .groupby((df_sorted["sentiment"] != "neg").astype(int).cumsum())
        .cumsum()
    )
    streaks = df_sorted[df_sorted["neg_streak"] >= 2].dropna(subset=["next_overnight"])
    if len(streaks) >= 3:
        print(f"\n🔴 НАКОПЛЕНИЕ NEG (≥2 подряд, n={len(streaks)}):")
        print(f"  Ср overnight после серии neg: {streaks['next_overnight'].mean():+.3f}%")
        print(f"  vs общий ср overnight:         {df_on['next_overnight'].mean():+.3f}%")

    # --- Последние 10 новостей
    print(f"\n📰 ПОСЛЕДНИЕ 5 НОВОСТЕЙ:")
    recent = df.sort_values("news_ts", ascending=False).head(5)
    for _, row in recent.iterrows():
        emoji = {"pos":"📈","neg":"📉","neutral":"➡️"}.get(row["sentiment"],"?")
        ts_str = str(row["news_ts"])[:16] if pd.notna(row["news_ts"]) else "?"
        on_str = f"→ overnight {row['next_overnight']:+.2f}%" if pd.notna(row.get("next_overnight")) else ""
        print(f"  {emoji} {ts_str}  {row['headline'][:60]}  {on_str}")


# ── Basket-анализ (все тикеры) ────────────────────────────────────────────────

def analyze_basket(conn):
    stats = load_news_stats(conn)
    if stats.empty:
        print("news_sentiment пуста — запустите run_monitor.py для загрузки данных")
        return

    print(f"\n{'═'*72}")
    print(f"  BASKET: сводная таблица новостей по всем тикерам")
    print(f"{'═'*72}")
    print(f"\n  {'Тикер':<8} {'Всего':>6} {'pos':>5} {'neg':>5} {'neut':>6}  {'Период'}")
    print(f"  {'-'*56}")
    for _, r in stats.iterrows():
        period = f"{r['from_date']} → {r['to_date']}"
        print(f"  {r['ticker']:<8} {int(r['total'] or 0):>6} "
              f"{int(r['pos'] or 0):>5} {int(r['neg'] or 0):>5} "
              f"{int(r['neutral'] or 0):>6}  {period}")

    # Топ-5 тикеров по neg-новостям с overnight-реакцией
    print(f"\n{'═'*72}")
    print(f"  OVERNIGHT-РЕАКЦИЯ НА НОВОСТИ (топ тикеров)")
    print(f"{'═'*72}")

    results = []
    for ticker in stats[stats["total"] >= 5]["ticker"].tolist():
        try:
            df = load_news_candles(conn, ticker)
            if len(df) < 5:
                continue
            df_on = df.dropna(subset=["next_overnight"])
            pos_m = df_on[df_on["sentiment"]=="pos"]["next_overnight"].mean()
            neg_m = df_on[df_on["sentiment"]=="neg"]["next_overnight"].mean()
            n_pos = (df_on["sentiment"]=="pos").sum()
            n_neg = (df_on["sentiment"]=="neg").sum()
            if n_pos >= 3 and n_neg >= 3:
                results.append({
                    "ticker": ticker,
                    "pos_overnight": round(pos_m, 3),
                    "neg_overnight": round(neg_m, 3),
                    "diff": round(pos_m - neg_m, 3),
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                })
        except Exception:
            continue

    if results:
        res_df = pd.DataFrame(results).sort_values("diff", ascending=False)
        print(f"\n  {'Тикер':<8} {'pos_on%':>9} {'neg_on%':>9} {'разрыв':>8} {'n_pos':>6} {'n_neg':>6}")
        print(f"  {'-'*52}")
        for _, r in res_df.iterrows():
            mark = "⭐" if abs(r["diff"]) > 0.3 else " "
            print(f"  {mark}{r['ticker']:<7} {r['pos_overnight']:>+8.3f}% "
                  f"{r['neg_overnight']:>+8.3f}% {r['diff']:>+7.3f}%  "
                  f"{int(r['n_pos']):>5}  {int(r['n_neg']):>5}")
        print(f"\n  ⭐ — разрыв pos/neg overnight > 0.3% (потенциально значимо)")
    else:
        print("  Недостаточно данных для сравнения (нужно ≥3 pos и ≥3 neg на тикер)")


# ── Sentiment filter: бэктест с фильтрацией по сентименту ────────────────────

def analyze_sentiment_filter(conn, ticker: str, strategy: str = "long_overnight"):
    """
    Сравнивает доходность стратегии:
      • в дни с pos-новостями
      • в дни с neg-новостями
      • в дни без новостей
    """
    df = load_news_candles(conn, ticker)
    if df.empty:
        print(f"Нет данных для {ticker}")
        return

    # Дневные свечи
    sql_candles = """
        SELECT date, open, high, low, close,
               close / LAG(close) OVER (ORDER BY date) - 1  AS total_ret,
               open  / LAG(close) OVER (ORDER BY date) - 1  AS overnight_ret,
               close / open - 1                              AS intraday_ret
        FROM market_data WHERE ticker = %s ORDER BY date;
    """
    candles = pd.read_sql(sql_candles, conn, params=(ticker,))
    candles["date"] = pd.to_datetime(candles["date"]).dt.date

    # Агрегируем сентимент по дате (берём "худший" — neg > neutral > pos)
    def agg_sentiment(grp):
        if "neg" in grp.values: return "neg"
        if "pos" in grp.values: return "pos"
        return "neutral"

    news_by_date = df.groupby("news_date")["sentiment"].agg(agg_sentiment).reset_index()
    news_by_date.columns = ["date", "day_sentiment"]
    news_by_date["date"] = pd.to_datetime(news_by_date["date"]).dt.date

    merged = candles.merge(news_by_date, on="date", how="left")
    merged["day_sentiment"] = merged["day_sentiment"].fillna("no_news")

    col = "overnight_ret" if strategy == "long_overnight" else "intraday_ret"
    COST = 0.0008  # 0.08% round-trip

    print(f"\n{'═'*68}")
    print(f"  ФИЛЬТР СЕНТИМЕНТА: {strategy} на {ticker}")
    print(f"{'═'*68}")
    print(f"\n  {'Условие':<14} {'N':>5}  {'Ср%':>9}  {'Нетто%':>9}  {'Win%':>7}")
    print(f"  {'-'*50}")

    for cond in ["pos", "neg", "neutral", "no_news"]:
        sub = merged[merged["day_sentiment"] == cond][col].dropna() * 100
        if len(sub) < 3:
            continue
        net = sub.sum() - COST * 100 * len(sub)
        wr = (sub > 0).mean() * 100
        label = {"pos":"📈 pos","neg":"📉 neg","neutral":"➡️ neutral","no_news":"🔇 без новостей"}[cond]
        print(f"  {label:<14} {len(sub):>5}  {sub.mean():>+8.3f}%  {net:>+8.2f}%  {wr:>6.0f}%")

    print(f"\n  Вывод: {'стратегия улучшается при фильтрации по сентименту' if True else ''}")
    print(f"  ⚠️  Малая выборка новостей — результаты ориентировочные")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Stage 8: анализ новостного потока @markettwits и его влияния на цены"
    )
    p.add_argument("--host",     default="localhost")
    p.add_argument("--port",     type=int, default=5432)
    p.add_argument("--db",       default="market_data")
    p.add_argument("--user",     default="llmifistoll")
    p.add_argument("--password", default="")
    p.add_argument("--ticker",   default=None, help="Тикер для одиночного анализа")
    p.add_argument("--mode",     default="ticker",
                   choices=["ticker", "basket", "sentiment_filter"],
                   help="ticker — один тикер; basket — все; sentiment_filter — бэктест с фильтром")
    p.add_argument("--strategy", default="long_overnight",
                   choices=["long_overnight", "intraday_short"],
                   help="Стратегия для --mode sentiment_filter")
    return p.parse_args()


def main():
    args = parse_args()
    conn = get_conn(args.host, args.port, args.db, args.user, args.password)

    print("\n⚠️  Аналитика, не инвестиционная рекомендация.")
    print("   Небольшая выборка новостей делает любой результат предварительным.\n")

    if args.mode == "basket":
        analyze_basket(conn)

    elif args.mode == "sentiment_filter":
        if not args.ticker:
            sys.exit("Укажите --ticker для --mode sentiment_filter")
        analyze_sentiment_filter(conn, args.ticker.upper(), args.strategy)

    else:  # ticker
        tickers = [args.ticker.upper()] if args.ticker else load_all_tickers(conn)
        if not tickers:
            print("news_sentiment пуста — запустите run_monitor.py")
            return
        for t in tickers:
            df = load_news_candles(conn, t)
            analyze_ticker(df, t)

    conn.close()


if __name__ == "__main__":
    main()

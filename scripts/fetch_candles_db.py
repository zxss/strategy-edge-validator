#!/usr/bin/env python3
"""
Stage 1 (альтернативный источник): загрузка свечей из PostgreSQL.
Отдаёт те же CSV, что fetch_candles.py -> остальной пайплайн работает без изменений.

Поддерживает два режима:

  Режим A — интрадей-агрегация (как раньше):
    --query "SELECT ts, open, high, low, close, volume FROM market_data_5m WHERE ticker='SBER' ORDER BY ts"
    → читает 5-мин бары → агрегирует в дневной CSV + сохраняет интрадей CSV

  Режим B — раздельные источники (рекомендуется для 24 мес анализа):
    --daily-query  "SELECT date, open, high, low, close, volume FROM market_data WHERE ticker='SBER' ORDER BY date"
    --intraday-query "SELECT ts, open, high, low, close, volume FROM market_data_5m WHERE ticker='SBER' ORDER BY ts"
    → дневной CSV из market_data (24 мес), интрадей CSV из market_data_5m (6 мес)
    → пайплайн получает максимальную историю для статистики + 5-мин для стопов

Запуск (режим B):
    export PGPASSWORD=
    python3 fetch_candles_db.py \\
        --host localhost --user llmifistoll --db market_data \\
        --ticker SBER \\
        --daily-query "SELECT date, open, high, low, close, volume FROM market_data WHERE ticker='SBER' ORDER BY date" \\
        --intraday-query "SELECT ts, open, high, low, close, volume FROM market_data_5m WHERE ticker='SBER' ORDER BY ts"

ПРИМЕЧАНИЕ: пароль берётся только из переменной окружения PGPASSWORD или ~/.pgpass.
"""
import os, sys, csv, argparse
from datetime import datetime, timedelta, timezone

try:
    import psycopg2
except ImportError:
    sys.exit("Нужен драйвер: pip install psycopg2-binary")

from fetch_candles import aggregate_daily, write  # noqa

MSK = timezone(timedelta(hours=3))


# ── Нормализация строк интрадей (5-мин бары) ─────────────────────────────────

def to_intraday_rows(records):
    """records: (ts, open, high, low, close, volume) — 5-мин бары."""
    rows = []
    for ts, o, h, l, c, v in records:
        if o in (None, 0):
            continue
        if not isinstance(ts, datetime):
            ts = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=MSK)
        else:
            ts = ts.astimezone(MSK)
        rows.append({
            "datetime": ts.strftime("%Y-%m-%d %H:%M"),
            "date":     ts.strftime("%Y-%m-%d"),
            "time":     ts.strftime("%H:%M"),
            "open":     round(float(o), 4),
            "high":     round(float(h), 4),
            "low":      round(float(l), 4),
            "close":    round(float(c), 4),
            "volume":   int(v or 0),
        })
    return rows


# ── Нормализация дневных строк из market_data ─────────────────────────────────

def to_daily_rows(records):
    """
    records: (date, open, high, low, close, volume) — уже дневные свечи.
    Вычисляет min_from_open_%, max_from_open_%; time_of_low/high = 'n/a' (нет 5-мин).
    """
    rows = []
    for date, o, h, l, c, v in records:
        if o in (None, 0):
            continue
        date_str = str(date)[:10]
        o, h, l, c = float(o), float(h), float(l), float(c)
        rows.append({
            "date":            date_str,
            "open":            round(o, 4),
            "high":            round(h, 4),
            "low":             round(l, 4),
            "close":           round(c, 4),
            "volume":          int(v or 0),
            "min_from_open_%": round((l - o) / o * 100, 3),
            "max_from_open_%": round((h - o) / o * 100, 3),
            "time_of_low":     "n/a",
            "time_of_high":    "n/a",
        })
    return rows


# ── Подключение к БД ──────────────────────────────────────────────────────────

def connect(host, port, user, db):
    return psycopg2.connect(
        host=host, port=port, user=user, dbname=db,
        password=os.getenv("PGPASSWORD", ""),
    )


def query_db(conn, sql, params=()):
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


# ── Режим A: legacy (один запрос, агрегация из 5-мин) ────────────────────────

def mode_a(conn, a, intraday_out, daily_out):
    """Читает 5-мин бары → агрегирует в дневной CSV."""
    if a.query:
        sql, params = a.query, ()
    else:
        cols = f"{a.ts_col},{a.o_col},{a.h_col},{a.l_col},{a.c_col},{a.v_col}"
        sql = f"SELECT {cols} FROM {a.table} WHERE {a.ticker_col}=%s"
        params = [a.ticker]
        if a.interval:
            sql += f" AND {a.interval_col}=%s"; params.append(a.interval)
        if a.frm:
            sql += f" AND {a.ts_col}>=%s"; params.append(a.frm)
        if a.to:
            sql += f" AND {a.ts_col}<=%s"; params.append(a.to)
        sql += f" ORDER BY {a.ts_col}"
        params = tuple(params)

    records = query_db(conn, sql, params)
    if not records:
        sys.exit("Запрос вернул 0 строк — проверьте имена таблицы/колонок и тикер")

    rows = to_intraday_rows(records)
    print(f"Загружено {len(rows)} баров по {a.ticker}")
    write(intraday_out, rows, ["datetime", "open", "high", "low", "close", "volume"])
    write(daily_out, aggregate_daily(rows),
          ["date", "open", "high", "low", "close", "volume",
           "min_from_open_%", "max_from_open_%", "time_of_low", "time_of_high"])


# ── Режим B: раздельные источники (24 мес дневные + 6 мес 5-мин) ─────────────

def mode_b(conn, a, intraday_out, daily_out):
    """
    Дневной CSV — из market_data (24 мес).
    Интрадей CSV — из market_data_5m (6 мес).
    """
    # 1. Дневные свечи (24 мес)
    daily_records = query_db(conn, a.daily_query)
    if not daily_records:
        sys.exit(f"daily-query вернул 0 строк для {a.ticker}")
    daily_rows = to_daily_rows(daily_records)
    write(daily_out, daily_rows,
          ["date", "open", "high", "low", "close", "volume",
           "min_from_open_%", "max_from_open_%", "time_of_low", "time_of_high"])
    print(f"[1D] {a.ticker}: {len(daily_rows)} дней → {daily_out}")

    # 2. Интрадей-бары (6 мес, для MAE/MFE и стопов)
    intra_records = query_db(conn, a.intraday_query)
    if not intra_records:
        print(f"[5M] {a.ticker}: нет данных → {intraday_out} не создан")
        return
    intra_rows = to_intraday_rows(intra_records)
    write(intraday_out, intra_rows,
          ["datetime", "open", "high", "low", "close", "volume"])
    print(f"[5M] {a.ticker}: {len(intra_rows)} баров → {intraday_out}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Stage 1: экспорт свечей из PostgreSQL в CSV для скилла"
    )
    p.add_argument("--host",   default="localhost")
    p.add_argument("--port",   type=int, default=5432)
    p.add_argument("--user",   required=True)
    p.add_argument("--db",     required=True)
    p.add_argument("--ticker", required=True)

    # ── Режим B: раздельные запросы (рекомендуется) ───────────────────────────
    p.add_argument("--daily-query",
                   help="SQL для дневных свечей из market_data (date,o,h,l,c,v)")
    p.add_argument("--intraday-query",
                   help="SQL для 5-мин свечей из market_data_5m (ts,o,h,l,c,v)")

    # ── Режим A: legacy (один --query, агрегация из 5-мин) ───────────────────
    p.add_argument("--query",
                   help="legacy: один SQL → ts,o,h,l,c,v (агрегируется в дневной)")
    p.add_argument("--table",        default="candles")
    p.add_argument("--ticker-col",   default="ticker")
    p.add_argument("--interval",     default=None)
    p.add_argument("--interval-col", default="interval")
    p.add_argument("--ts-col",       default="ts")
    p.add_argument("--o-col",        default="open")
    p.add_argument("--h-col",        default="high")
    p.add_argument("--l-col",        default="low")
    p.add_argument("--c-col",        default="close")
    p.add_argument("--v-col",        default="volume")
    p.add_argument("--frm",          default=None)
    p.add_argument("--to",           default=None)

    p.add_argument("--intraday-out", default=None)
    p.add_argument("--daily-out",    default=None)
    a = p.parse_args()

    intraday_out = a.intraday_out or f"{a.ticker.lower()}_intraday.csv"
    daily_out    = a.daily_out    or f"{a.ticker.lower()}_candles.csv"

    conn = connect(a.host, a.port, a.user, a.db)
    try:
        if a.daily_query and a.intraday_query:
            mode_b(conn, a, intraday_out, daily_out)
        else:
            mode_a(conn, a, intraday_out, daily_out)
    finally:
        conn.close()


if __name__ == "__main__":
    main()

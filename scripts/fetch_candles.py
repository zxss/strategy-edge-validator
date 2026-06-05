#!/usr/bin/env python3
"""
Stage 1: загрузка свечей по любому тикеру через T-Invest API (REST).
Выгружает интрадей-бары + дневную агрегацию с производными полями.

    export INVEST_TOKEN="t.ВАШ_ТОКЕН"
    python3 fetch_candles.py --ticker SBER --interval 5min --months 24

Оговорки: volume отдаётся в лотах; рублёвый оборот метод не возвращает.
Для не-MOEX рынков подайте готовые CSV в этой же схеме и начинайте со Stage 2.
"""
import os, sys, csv, time, logging, argparse
from datetime import datetime, timezone, timedelta
import requests

BASE = "https://invest-public-api.tbank.ru/rest"
SVC = "tinkoff.public.invest.api.contract.v1"
MSK = timezone(timedelta(hours=3))
INTERVALS = {
    "1min": ("CANDLE_INTERVAL_1_MIN", timedelta(days=1)),
    "5min": ("CANDLE_INTERVAL_5_MIN", timedelta(days=1)),
    "10min": ("CANDLE_INTERVAL_10_MIN", timedelta(days=1)),
    "15min": ("CANDLE_INTERVAL_15_MIN", timedelta(days=1)),
    "hour": ("CANDLE_INTERVAL_HOUR", timedelta(days=7)),
    "day": ("CANDLE_INTERVAL_DAY", timedelta(days=365)),
}
RETRYABLE = {429, 500, 502, 503, 504}
log = logging.getLogger("fetch")


def q2f(q):
    return 0.0 if not q else int(q.get("units", 0)) + int(q.get("nano", 0)) / 1e9


def parse_msk(s):
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        head, _, tail = s.partition(".")
        off = tail[-6:] if ("+" in tail or "-" in tail) else "+00:00"
        dt = datetime.fromisoformat(head + off)
    return dt.astimezone(MSK)


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def post(method, payload, sess, retries, sleep):
    url = f"{BASE}/{SVC}.{method}"
    for a in range(1, retries + 1):
        try:
            r = sess.post(url, json=payload, timeout=30)
        except requests.RequestException as e:
            if a == retries:
                sys.exit(f"Сеть {method}: {e}")
            time.sleep(sleep * 2 ** a); continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in RETRYABLE and a < retries:
            time.sleep(float(r.headers.get("Retry-After", sleep * 2 ** a))); continue
        sys.exit(f"Ошибка {method}: HTTP {r.status_code} {r.text}")


def find_instrument(ticker, sess, retries, sleep):
    data = post("InstrumentsService/FindInstrument",
                {"query": ticker, "instrumentKind": "INSTRUMENT_TYPE_SHARE"},
                sess, retries, sleep)
    items = data.get("instruments", [])
    for it in items:
        if it.get("ticker") == ticker and it.get("classCode") == "TQBR":
            return it
    if items:
        return items[0]
    sys.exit(f"Инструмент {ticker} не найден")


def get_candles(uid, enum, window, frm, to, sess, retries, sleep):
    by_time, cur, nreq = {}, frm, 0
    while cur < to:
        ct = min(cur + window, to)
        data = post("MarketDataService/GetCandles",
                    {"instrumentId": uid, "from": iso(cur), "to": iso(ct), "interval": enum},
                    sess, retries, sleep)
        nreq += 1
        for c in data.get("candles", []):
            if c.get("isComplete", True):
                by_time[c["time"]] = c
        cur = ct
        time.sleep(sleep)
    log.info("Запросов: %d, свечей: %d", nreq, len(by_time))
    return [by_time[t] for t in sorted(by_time)]


def to_rows(candles):
    rows = []
    for c in candles:
        o = q2f(c["open"])
        if o == 0:
            continue
        dt = parse_msk(c["time"])
        rows.append({"datetime": dt.strftime("%Y-%m-%d %H:%M"), "date": dt.strftime("%Y-%m-%d"),
                     "time": dt.strftime("%H:%M"), "open": round(o, 2),
                     "high": round(q2f(c["high"]), 2), "low": round(q2f(c["low"]), 2),
                     "close": round(q2f(c["close"]), 2), "volume": int(c.get("volume", 0))})
    return rows


def aggregate_daily(rows):
    days = {}
    for r in rows:
        days.setdefault(r["date"], []).append(r)
    out = []
    for d in sorted(days):
        b = days[d]
        o, close = b[0]["open"], b[-1]["close"]
        lo = min(b, key=lambda x: x["low"]); hi = max(b, key=lambda x: x["high"])
        out.append({"date": d, "open": o, "high": hi["high"], "low": lo["low"], "close": close,
                    "volume": sum(x["volume"] for x in b),
                    "min_from_open_%": round((lo["low"] - o) / o * 100, 3),
                    "max_from_open_%": round((hi["high"] - o) / o * 100, 3),
                    "time_of_low": lo["time"], "time_of_high": hi["time"]})
    return out


def write(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    log.info("%d строк -> %s", len(rows), path)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--ticker", default="LKOH")
    p.add_argument("--interval", default="5min", choices=list(INTERVALS))
    p.add_argument("--months", type=int, default=24)
    p.add_argument("--intraday-out", default=None)
    p.add_argument("--daily-out", default=None)
    p.add_argument("--sleep", type=float, default=0.25)
    p.add_argument("--max-retries", type=int, default=4)
    a = p.parse_args()
    intraday_out = a.intraday_out or f"{a.ticker.lower()}_intraday.csv"
    daily_out = a.daily_out or f"{a.ticker.lower()}_candles.csv"

    token = os.getenv("INVEST_TOKEN")
    if not token:
        sys.exit("Установите INVEST_TOKEN")
    sess = requests.Session()
    sess.headers.update({"Authorization": f"Bearer {token}", "Content-Type": "application/json"})

    enum, window = INTERVALS[a.interval]
    to = datetime.now(timezone.utc); frm = to - timedelta(days=a.months * 31)
    instr = find_instrument(a.ticker, sess, a.max_retries, a.sleep)
    uid = instr.get("uid") or instr.get("figi")
    log.info("Инструмент %s %s | %s -> %s", instr.get("ticker"), uid, frm.date(), to.date())

    candles = get_candles(uid, enum, window, frm, to, sess, a.max_retries, a.sleep)
    if not candles:
        sys.exit("Свечи не получены (проверьте права токена)")
    rows = to_rows(candles)
    write(intraday_out, rows, ["datetime", "open", "high", "low", "close", "volume"])
    write(daily_out, aggregate_daily(rows),
          ["date", "open", "high", "low", "close", "volume",
           "min_from_open_%", "max_from_open_%", "time_of_low", "time_of_high"])


if __name__ == "__main__":
    main()

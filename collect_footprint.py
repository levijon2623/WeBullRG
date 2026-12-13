"""
collect_footprint.py
====================
Collects Webull STOCK FOOTPRINTS (aggressor buy / sell volume and delta per
bar, with per-price detail) for SPY, QQQ, IWM -- the underlying's VOLUME
DELTA, for the MA5-cross absorption test (check_ma5_delta.py, user
2026-10-07). Webull keeps only the latest 1,200 bars per timespan (1m ~3
sessions, 5s ~100 minutes), so history exists only if it is collected.

    --m1   after the close: the day's 1-minute bars (count 1200 -> also
           refills any session a missed run left behind)
    --s5   intraday, every ~90 minutes: the last 1,200 5-second bars
           (100 minutes), merged into the day's file

FUTURES (2026-11-27, user: explore Webull's new endpoints): the same pulls for the ES / NQ / RTY front month
+ CME BITCOIN (2026-12-13): BTC and MBT monthly front contracts, all sessions (see CRYPTO_ROOTS) --
(get_futures_footprint, category US_FUTURES; works on the current plan -- per-minute aggressor buy / sell with volume
at every price, the futures absorption picture). Same files, keyed by contract symbol (e.g. ESZ6). The front month
rolls 8 days before the quarterly expiry (third Friday of Mar / Jun / Sep / Dec). A futures failure is reported but
never fails the stock collection. OWN FILES (FUT-{M1|S5}-DATE.json): the stock files stay stock-only -- the order-flow
forward test reads every M1 file as a stock session (futures trade on stock holidays, e.g. Thanksgiving 11-26).

Output: _footprint_cache/{M1|S5}-YYYY-MM-DD.json  {symbol: {bar time: bar}}
(git-ignored). Bars are merged by time, so overlapping pulls are harmless and
a re-run never loses anything. REST only, from the bot folder (the shared
token); never a streaming connection. Runs from systemd timers on the box
(footprint-m1.timer, footprint-s5.timer); exits quietly on non-trading days.

FIRST LOOK (2026-10-07 probe): 1m totals are 19-26% of the bar volume (a
classified subset of the tape, not all of it); same-minute delta vs price
change Spearman SPY +0.19, QQQ +0.16, IWM +0.05; timestamps align at lag 0.

Usage:  python collect_footprint.py --m1 | --s5
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

NY = ZoneInfo("America/New_York")
TICKERS = "SPY,QQQ,IWM"
OUT = "_footprint_cache"


def _et(t):
    return dt.datetime.fromisoformat(t.replace("+0000", "+00:00")).astimezone(NY)


def pull(timespan):
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    import webull_viewer_data as WV
    _quiet_sdk()
    r = WV._client().market_data.get_footprint(
        symbols=TICKERS, category="US_STOCK", timespan=timespan, count=1200,
        real_time_required=False, trading_sessions="RTH")
    return r.json() if hasattr(r, "json") else r


FUT_ROOTS = ("ES", "NQ", "RTY")
MONTH_CODE = {3: "H", 6: "M", 9: "U", 12: "Z"}
# CME BITCOIN (user, 2026-12-13): BTC (5 BTC) and MBT (micro, 0.1 BTC) -- MONTHLY contracts expiring the last Friday of the
# month; the footprint is the only CME BTC data the current Webull plan serves (snapshot / bars / ticks are refused, ES too).
# Webull keeps the latest 1,200 1-min bars; BTC bars exist only for traded minutes (~30-50% of minutes), so one daily pull
# covers more than a day. All sessions (bitcoin trades ~23 h).
CRYPTO_ROOTS = ("BTC", "MBT")
ALL_MONTHS = {1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M", 7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z"}
CRYPTO_ROLL_DAYS = 5


def _quiet_sdk():
    """the Webull SDK logs a refused request with its full headers (app key, access token) -- mute it (12-13)."""
    import logging
    for name in ("webull", "webull.core", "webull.core.client"):
        logging.getLogger(name).setLevel(logging.CRITICAL)


def crypto_front(today):
    """the monthly contract in front: this month's until CRYPTO_ROLL_DAYS before its last-Friday expiry, then next month's."""
    y, m = today.year, today.month
    for _ in range(2):
        nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
        last = nxt - dt.timedelta(days=1)
        last_fri = last - dt.timedelta(days=(last.weekday() - 4) % 7)
        if today < last_fri - dt.timedelta(days=CRYPTO_ROLL_DAYS):
            return f"{ALL_MONTHS[m]}{y % 10}"
        y, m = nxt.year, nxt.month
    return f"{ALL_MONTHS[m]}{y % 10}"


def pull_crypto(timespan, today):
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    _quiet_sdk()
    import webull_viewer_data as WV
    code = crypto_front(today)
    fm = getattr(WV._client(), "futures_market_data")
    r = fm.get_futures_footprint(",".join(f"{root}{code}" for root in CRYPTO_ROOTS), "US_FUTURES", timespan, count=1200,
                                 real_time_required=False)
    return r.json() if hasattr(r, "json") else r


def front_month(today):
    """the quarterly contract in front: the first expiry (third Friday) whose roll (expiry - 8 days) is still ahead."""
    for y in (today.year, today.year + 1):
        for m in (3, 6, 9, 12):
            exp = dt.date(y, m, 15) + dt.timedelta(days=(4 - dt.date(y, m, 15).weekday()) % 7)
            if today < exp - dt.timedelta(days=8):
                return f"{MONTH_CODE[m]}{y % 10}"
    return None


def pull_futures(timespan, today):
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
    _quiet_sdk()
    import webull_viewer_data as WV
    code = front_month(today)
    fm = getattr(WV._client(), "futures_market_data")
    r = fm.get_futures_footprint(",".join(f"{root}{code}" for root in FUT_ROOTS), "US_FUTURES", timespan, count=1200,
                                 real_time_required=False, trading_sessions="RTH")
    return r.json() if hasattr(r, "json") else r


def merge(timespan, body, prefix=""):
    """Split the pull by ET session date and merge into the per-day files."""
    by_day = {}
    for x in body or []:
        sym = x.get("symbol")
        for b in x.get("result") or []:
            if b.get("trading_session") not in (None, "RTH"):
                continue
            t = _et(b["time"])
            by_day.setdefault(t.date().isoformat(), {}).setdefault(sym, {})[t.isoformat()] = b
    os.makedirs(OUT, exist_ok=True)
    for day, syms in sorted(by_day.items()):
        p = os.path.join(OUT, f"{prefix}{timespan}-{day}.json")
        have = {}
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                have = json.load(f)
        added = 0
        for sym, bars in syms.items():
            cur = have.setdefault(sym, {})
            added += sum(1 for k in bars if k not in cur)
            cur.update(bars)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(have, f, separators=(",", ":"))
        os.replace(tmp, p)
        n = {s: len(v) for s, v in have.items()}
        print(f"  {timespan} {day}: +{added} new bars -> {n}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--m1", action="store_true")
    g.add_argument("--s5", action="store_true")
    g.add_argument("--crypto", action="store_true",
                   help="CME BTC / MBT 1-min only, EVERY day (they trade weekends; 1,200 bars ~ 2.5 days of MBT)")
    a = ap.parse_args()
    from market_calendar import is_trading_day
    today = dt.datetime.now(NY).date()
    if a.crypto:
        try:
            merge("M1", pull_crypto("M1", today), prefix="FUT-")
        except Exception as e:                  # noqa: BLE001
            print(f"  M1 CME BTC pull failed: {type(e).__name__}: {str(e)[-200:]}")
            sys.exit(1)
        return
    ts = "M1" if a.m1 else "S5"
    if not is_trading_day(today):
        print(f"  {today}: not a trading day -- nothing to collect")
        return
    failed = False
    try:
        merge(ts, pull(ts))
    except Exception as e:                      # noqa: BLE001 -- report, never dump headers
        print(f"  {ts} pull failed: {type(e).__name__}: {str(e)[-200:]}")
        failed = True
    try:
        merge(ts, pull_futures(ts, today), prefix="FUT-")
    except Exception as e:                      # noqa: BLE001 -- the futures are extra: report, never fail the run
        print(f"  {ts} FUTURES pull failed: {type(e).__name__}: {str(e)[-200:]}")
    try:
        merge(ts, pull_crypto(ts, today), prefix="FUT-")
    except Exception as e:                      # noqa: BLE001 -- extra, like the index futures
        print(f"  {ts} CME BTC pull failed: {type(e).__name__}: {str(e)[-200:]}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

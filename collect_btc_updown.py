"""
collect_btc_updown.py -- Polymarket "Bitcoin Up or Down" 5-minute and 15-minute markets: every trade inside a SAMPLE of
windows (user, 2026-12-11: "the first 60 seconds of the 5 and 15 min are completely irrational price action -- pull the data
and test like the other events"). LOCAL ONLY (Polymarket work is never pushed). Public endpoints, no key.

MARKETS  slug = btc-updown-{5m|15m}-{window start unix}; 15m from 2025-10-10, 5m from 2025-12-18. Resolution: "Up" if the
         Chainlink BTC/USD 60-second TWAP at the END >= the 60-s TWAP at the START (so the reference is an average).
         Fee: taker-only, fee = shares x 0.05 x p x (1 - p) USDC (docs.polymarket.com/trading/fees); makers pay 0.
SAMPLE   per kind, per calendar month, N_PER_MONTH windows drawn at random (seeded) from every window of the month.
         --months odd (default) or even (the holdout -- collected only when its locked check is written).
TRADES   Data API /v2/trades?condition= (newest first, 500/page, cursor); paging stops once a page reaches 120 s before the
         window start (pre-window trading is not needed). Kept: trades from start - 120 s to end + 30 s.
OUT      _btc_updown_cache/{kind}_{odd|even}_markets.jsonl  (slug, start, end, winner Up/Down, condition, volume, n trades)
         _btc_updown_cache/{kind}_{odd|even}_trades.parquet (slug, ts, outcome_index, price, size, side)
         resumable: a slug already in markets.jsonl is skipped.

    python -X utf8 collect_btc_updown.py [--months odd] [--n 150] [--kinds 5m,15m]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "_btc_updown_cache")
G = "https://gamma-api.polymarket.com"
D = "https://data-api.polymarket.com"
H = {"User-Agent": "research-client/1.0", "Accept": "application/json"}
FIRST = {"15m": dt.date(2025, 10, 10), "5m": dt.date(2025, 12, 18)}
STEP = {"5m": 300, "15m": 900}
LAST = dt.date(2026, 12, 10)
_lock = threading.Lock()
_sess = threading.local()


def S():
    if not hasattr(_sess, "s"):
        _sess.s = requests.Session()
        _sess.s.headers.update(H)
    return _sess.s


def get(url, params, tries=4):
    for a in range(tries):
        try:
            r = S().get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 + 3 * a)
                continue
            return None
        except (requests.RequestException, ValueError):
            time.sleep(2 + 3 * a)
    return None


def windows(kind, months):
    rng = random.Random(f"{kind}-{months}-20261211")
    by_month = {}
    d = FIRST[kind]
    while d <= LAST:
        if (d.month % 2 == 1) == (months == "odd"):
            day0 = int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp())
            by_month.setdefault((d.year, d.month), []).extend(range(day0, day0 + 86400, STEP[kind]))
        d += dt.timedelta(days=1)
    return by_month, rng


def one(kind, ts):
    slug = f"btc-updown-{kind}-{ts}"
    ev = get(f"{G}/events", {"slug": slug})
    if not ev:
        return None, []
    m = (ev[0].get("markets") or [{}])[0]
    try:
        prices = json.loads(m.get("outcomePrices") or "[]")
        outs = json.loads(m.get("outcomes") or "[]")
    except ValueError:
        return None, []
    if not m.get("closed") or len(prices) != 2 or set(prices) != {"0", "1"}:
        return {"slug": slug, "start": ts, "status": "unresolved"}, []
    winner = outs[prices.index("1")]
    end = ts + STEP[kind]
    trades, cur, pages = [], None, 0
    while pages < 60:
        p = {"condition": m["conditionId"], "limit": 500}
        if cur:
            p["cursor"] = cur
        j = get(f"{D}/v2/trades", p)
        if j is None:
            break
        pages += 1
        rows = j.get("data") or []
        for x in rows:
            t = int(x["timestamp"])
            if ts - 120 <= t <= end + 30:
                trades.append((slug, t, int(x.get("outcome_index", -1)), float(x["price"]), float(x["size"]), x.get("side")))
        pg = j.get("pagination") or {}
        if not rows or not pg.get("has_more") or min(int(x["timestamp"]) for x in rows) < ts - 120:
            break
        cur = pg.get("next_cursor")
    meta = {"slug": slug, "kind": kind, "start": ts, "end": end, "winner": winner, "outcomes": outs,
            "condition": m["conditionId"], "volume": m.get("volume"), "n_trades": len(trades), "pages": pages,
            "fee": m.get("feeSchedule"), "status": "ok"}
    return meta, trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", default="odd", choices=["odd", "even"])
    ap.add_argument("--n", type=int, default=150, help="windows per kind per month")
    ap.add_argument("--kinds", default="5m,15m")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    import polars as pl
    for kind in a.kinds.split(","):
        mp = os.path.join(OUT, f"{kind}_{a.months}_markets.jsonl")
        tp = os.path.join(OUT, f"{kind}_{a.months}_trades.parquet")
        done = set()
        if os.path.exists(mp):
            done = {json.loads(l)["slug"] for l in open(mp)}
        by_month, rng = windows(kind, a.months)
        todo = []
        for mo, ws in sorted(by_month.items()):
            pick = rng.sample(ws, min(a.n, len(ws)))
            todo += [t for t in sorted(pick) if f"btc-updown-{kind}-{t}" not in done]
        print(f"{kind} {a.months}: {len(by_month)} months, {len(todo)} windows to fetch", flush=True)
        buf, t0, n_ok = [], time.time(), 0
        with ThreadPoolExecutor(a.threads) as ex, open(mp, "a") as fm:
            for i, (meta, trades) in enumerate(ex.map(lambda t: one(kind, t), todo), 1):
                if meta:
                    fm.write(json.dumps(meta) + "\n")
                    n_ok += meta.get("status") == "ok"
                buf += trades
                if i % 100 == 0 or i == len(todo):
                    fm.flush()
                    if buf:
                        df = pl.DataFrame(buf, schema=["slug", "ts", "outcome_index", "price", "size", "side"], orient="row")
                        if os.path.exists(tp):
                            df = pl.concat([pl.read_parquet(tp), df])
                        df.write_parquet(tp + ".tmp", compression="zstd")
                        os.replace(tp + ".tmp", tp)
                        buf = []
                    print(f"  {kind} {i}/{len(todo)} ok {n_ok} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

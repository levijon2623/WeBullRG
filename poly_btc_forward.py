"""
poly_btc_forward.py -- FORWARD PAPER LOG of the BTC Up/Down 5m "late near-certain side" rule with REALISTIC fills (user,
2026-12-12, after the locked holdout FAILED: +1.73c [-0.44, +3.69]; realistic fill +0.47c). LOCAL ONLY (never pushed).

Every 5m window from 2026-12-12 00:00 UTC (none of them read by any study; the holdout sample ended 12-10): once a window has ended (+3 min), fetch its
event (Gamma) and every in-window trade (Data API /v2/trades, paging stops before start - 120 s), then log the rule:
  per side, per level L in {0.93, 0.94, 0.95}: the side's FIRST trade at price >= L; if it happens with <= 60 s left -> an
  ENTRY. Fills: REAL = that trade's own price (what a buyer chasing the touch pays), REAL+1 = +1c more; taker fee
  0.05 p (1 - p); held to resolution (no stop). Also logs the discovery convention (entry at L) for comparison.
Writes  live/poly_forward/btc5m_rule.jsonl     one line per window: slug, start, winner, n_trades, entries[...]
        lake/bronze/poly-btc5m/date=D/part-*.parquet   every in-window trade (slug, ts, outcome_index, price, size, side)
        live/poly_forward/state.json            last window start processed
Read    check_btc_updown_forward.py (locked read date there). Oneshot via cleanbot-polyfwd.timer every 15 min.

    python poly_btc_forward.py
"""
from __future__ import annotations

import json
import os
import time

import polars as pl
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(ROOT, "live", "poly_forward")
LAKE = os.path.join(ROOT, "lake", "bronze", "poly-btc5m")
G = "https://gamma-api.polymarket.com"
D = "https://data-api.polymarket.com"
H = {"User-Agent": "research-client/1.0", "Accept": "application/json"}
START = 1797033600                     # 2026-12-12 00:00:00 UTC
STEP = 300
LEVELS = (0.93, 0.94, 0.95)
LEFT, FEE = 60, 0.05
MAX_PER_RUN = 150
S = requests.Session()
S.headers.update(H)


def get(url, params):
    for a in range(4):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 + 3 * a); continue
            return None
        except (requests.RequestException, ValueError):
            time.sleep(2 + 3 * a)
    return None


def window(ts):
    slug = f"btc-updown-5m-{ts}"
    ev = get(f"{G}/events", {"slug": slug})
    if ev is None:
        return "retry", None, []
    if not ev:
        return "missing", None, []
    m = (ev[0].get("markets") or [{}])[0]
    try:
        prices, outs = json.loads(m.get("outcomePrices") or "[]"), json.loads(m.get("outcomes") or "[]")
    except ValueError:
        return "retry", None, []
    if not m.get("closed") or len(prices) != 2 or set(prices) != {"0", "1"}:
        return "retry", None, []
    winner = outs[prices.index("1")]
    trades, cur, pages = [], None, 0
    while pages < 60:
        p = {"condition": m["conditionId"], "limit": 500}
        if cur:
            p["cursor"] = cur
        j = get(f"{D}/v2/trades", p)
        if j is None:
            return "retry", None, []
        pages += 1
        rows = j.get("data") or []
        for x in rows:
            t = int(x["timestamp"])
            if ts - 120 <= t <= ts + STEP + 30:
                trades.append((slug, t, int(x.get("outcome_index", -1)), float(x["price"]), float(x["size"]), x.get("side")))
        pg = j.get("pagination") or {}
        if not rows or not pg.get("has_more") or min(int(x["timestamp"]) for x in rows) < ts - 120:
            break
        cur = pg.get("next_cursor")
    return "ok", winner, trades


def rule(ts, winner, trades):
    by_sec = {}
    for _slug, t, oi, price, _size, _side in sorted(trades, key=lambda x: x[1]):
        if ts <= t <= ts + STEP:
            by_sec[t - ts] = price if oi == 0 else 1 - price          # last trade per second, Up price
    secs = sorted(by_sec)
    out = []
    for side in ("Up", "Down"):
        px = [by_sec[s] if side == "Up" else 1 - by_sec[s] for s in secs]
        won = 1.0 if winner == side else 0.0
        for lv in LEVELS:
            i = next((k for k, v in enumerate(px) if v >= lv - 1e-9), None)
            if i is None or STEP - secs[i] > LEFT:
                continue
            real = px[i]
            e = {"side": side, "level": lv, "sec": secs[i], "fill": round(real, 4), "won": won}
            for name, p0 in (("pnl_level", lv), ("pnl_real", real), ("pnl_real1", min(real + 0.01, 0.999))):
                e[name] = round(won - p0 - FEE * p0 * (1 - p0), 5)
            out.append(e)
    return out


def main():
    os.makedirs(LIVE, exist_ok=True)
    sp = os.path.join(LIVE, "state.json")
    state = json.load(open(sp)) if os.path.exists(sp) else {"next": START}
    now = int(time.time())
    ts, done, buf = state["next"], 0, []
    with open(os.path.join(LIVE, "btc5m_rule.jsonl"), "a") as fh:
        while ts + STEP + 180 <= now and done < MAX_PER_RUN:
            status, winner, trades = window(ts)
            if status == "retry":
                break                                   # not resolved yet / API trouble: try again next run
            rec = {"slug": f"btc-updown-5m-{ts}", "start": ts, "status": status, "winner": winner,
                   "n_trades": len(trades), "entries": rule(ts, winner, trades) if status == "ok" else []}
            fh.write(json.dumps(rec) + "\n")
            buf += trades
            ts += STEP
            done += 1
            time.sleep(0.2)
    if buf:
        df = pl.DataFrame(buf, schema=["slug", "ts", "outcome_index", "price", "size", "side"], orient="row")
        df = df.with_columns(pl.from_epoch(pl.col("slug").str.split("-").list.last().cast(pl.Int64), time_unit="s").dt.date().alias("d"))
        for (d,), g in df.group_by(["d"]):
            p = os.path.join(LAKE, f"date={d}")
            os.makedirs(p, exist_ok=True)
            f = os.path.join(p, f"part-{int(time.time())}.parquet")
            g.drop("d").write_parquet(f + ".tmp", compression="zstd")
            os.replace(f + ".tmp", f)
    state["next"] = ts
    json.dump(state, open(sp + ".tmp", "w")); os.replace(sp + ".tmp", sp)
    print(f"poly btc fwd: {done} windows logged, next {ts}", flush=True)


if __name__ == "__main__":
    main()

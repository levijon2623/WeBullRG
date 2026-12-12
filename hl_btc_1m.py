"""
hl_btc_1m.py -- forward collector: Hyperliquid BTC perp 1-minute candles (user, 2026-12-11: "the Hyperliquid perp may be a viable
proxy for overall market participation"). Checked 12-11: hourly volume tracks Coinbase / Kraken as well as they track each
other (rhythm-removed log volume corr 0.82 / 0.81 vs Coinbase-Kraken 0.85; hour-to-hour changes 0.68 vs 0.65), 2.7-4.6x
Coinbase spot volume. Hyperliquid's API keeps only the latest ~5,000 candles per interval (~3.5 days of minutes), so
history exists only if it is collected forward.

Oneshot (cleanbot-hlbtc.timer, 06:10 + 18:10 ET): fetch from the last stored minute (or 5,000 minutes back) to now - 1 min,
append into lake/bronze/hl-btc-1m/date=YYYY-MM-DD/candles.parquet (UTC dates; de-duplicated on t). Columns: t (unix s,
minute start), o, h, l, c, v (BTC), n (trades). Public endpoint, generic client name, no key. Feeds nothing.

    python hl_btc_1m.py
"""
from __future__ import annotations

import datetime as dt
import glob
import os
import time

import polars as pl
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
LAKE = os.path.join(ROOT, "lake", "bronze", "hl-btc-1m")
H = {"User-Agent": "research-client/1.0", "Accept": "application/json", "Content-Type": "application/json"}


def last_t():
    fs = sorted(glob.glob(os.path.join(LAKE, "date=*", "candles.parquet")))
    return int(pl.read_parquet(fs[-1])["t"].max()) if fs else None


def fetch(start_ms, end_ms):
    out, s = [], start_ms
    while s < end_ms:
        for k in range(4):
            try:
                r = requests.post("https://api.hyperliquid.xyz/info", timeout=30, headers=H,
                                  json={"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "1m", "startTime": s, "endTime": end_ms}})
                if r.status_code == 200:
                    rows = r.json()
                    break
            except (requests.RequestException, ValueError):
                pass
            time.sleep(2 + 3 * k)
        else:
            raise SystemExit("hyperliquid unreachable")
        if not rows:
            break
        out += rows
        nxt = rows[-1]["t"] + 1
        if nxt <= s or len(rows) < 500:
            break
        s = nxt
        time.sleep(0.3)
    return out


def main():
    now = int(time.time())
    lt = last_t()
    start = (lt + 60) if lt else (now - 5000 * 60)
    end = now - 60
    rows = fetch(start * 1000, end * 1000)
    if not rows:
        print("hl btc 1m: nothing new"); return
    df = (pl.DataFrame([{"t": r["t"] // 1000, "o": float(r["o"]), "h": float(r["h"]), "l": float(r["l"]), "c": float(r["c"]),
                         "v": float(r["v"]), "n": int(r["n"])} for r in rows])
          .filter(pl.col("t") + 60 <= now).unique("t").sort("t")
          .with_columns(pl.from_epoch("t", time_unit="s").dt.date().alias("d")))
    n = 0
    for (d,), g in df.group_by(["d"]):
        p = os.path.join(LAKE, f"date={d}", "candles.parquet")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        g = g.drop("d")
        if os.path.exists(p):
            g = pl.concat([pl.read_parquet(p), g]).unique("t").sort("t")
        g.write_parquet(p + ".tmp", compression="zstd")
        os.replace(p + ".tmp", p)
        n += 1
    print(f"hl btc 1m: {df.height} minutes {dt.datetime.fromtimestamp(df['t'].min(), dt.timezone.utc):%m-%d %H:%M}.."
          f"{dt.datetime.fromtimestamp(df['t'].max(), dt.timezone.utc):%m-%d %H:%M} UTC into {n} day file(s)")


if __name__ == "__main__":
    main()

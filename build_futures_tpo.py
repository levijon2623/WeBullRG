"""
build_futures_tpo.py -- write live/futures_tpo/DATE.json for PAST sessions from the lake's per-second futures tape
(lake/silver/futures-1s, written nightly by cleanbot-futures), in the format futures_live.py writes live (es_tpo.html).
Used so es_tpo.html has a prior session on its first day; afterwards futures_live's own files are the archive.
Approximation: each second's aggressor volume is put at that second's last price (the live file uses every print's price).

    python build_futures_tpo.py                 (the latest lake session missing from live/futures_tpo)
    python build_futures_tpo.py 2026-12-08 ...  (given dates; an existing live file is never overwritten)
    python build_futures_tpo.py --patch DATE .. (add 1-min bars + prior-day SPY GEX to EXISTING files that lack them;
                                                 brackets / per-price are left as they are)
Bars (12-09, es_tpo.html chart): 1-min OHLC of the front contract from the per-second last price; stamps = ET wall clock
as UTC, minute start (futures_live's convention).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import datetime as dt

import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
SILVER = os.path.join(ROOT, "lake", "silver", "futures-1s")
OUT = os.path.join(ROOT, "live", "futures_tpo")
PRODUCTS = ("ES", "NQ", "RTY")
RTH0 = 9 * 3600 + 30 * 60
RTH1 = 16 * 3600


def bars_for(d, day):
    """[[stamp, o, h, l, c]] from per-second rows (sec, last) of one contract."""
    base = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp())
    b = (d.sort("sec").with_columns(m=(pl.col("sec") // 60 * 60))
         .group_by("m", maintain_order=True)
         .agg(pl.col("last").first().alias("o"), pl.col("last").max().alias("h"), pl.col("last").min().alias("l"),
              pl.col("last").last().alias("c")).sort("m"))
    return [[base + int(r[0])] + [float(x) for x in r[1:]] for r in b.iter_rows()]


def gex(day):
    import futures_live as FL
    return FL.gex_prior(dt.date.fromisoformat(day), force=True)


def build(day):
    doc = {"ts": time.time(), "day": day, "src": "lake-1s", "products": {}, "gex_prior": gex(day)}
    for p in PRODUCTS:
        f = os.path.join(SILVER, f"date={day}", f"{p}.parquet")
        if not os.path.exists(f):
            continue
        d = pl.read_parquet(f).filter((pl.col("sec") >= RTH0) & (pl.col("sec") < RTH1))
        if d.is_empty():
            continue
        d = d.with_columns(k=((pl.col("sec") - RTH0) // 1800))
        br = (d.group_by("k").agg(pl.col("last").min().alias("lo"), pl.col("last").max().alias("hi"),
                                  pl.col("buy").sum(), pl.col("sell").sum()).sort("k"))
        px = d.group_by("last").agg(pl.col("buy").sum(), pl.col("sell").sum()).sort("last")
        doc["products"][p] = {"sym": d["sym"][0], "brackets": [list(r) for r in br.iter_rows()],
                              "px": [list(r) for r in px.iter_rows()], "bars": bars_for(d, day)}
    return doc


def patch(day):
    path = os.path.join(OUT, f"{day}.json")
    doc = json.load(open(path))
    did = []
    if not doc.get("gex_prior"):
        doc["gex_prior"] = gex(day)
        did.append("gex")
    for p, v in doc.get("products", {}).items():
        if v.get("bars"):
            continue
        f = os.path.join(SILVER, f"date={day}", f"{p}.parquet")
        if not os.path.exists(f):
            continue
        d = pl.read_parquet(f).filter((pl.col("sec") >= RTH0) & (pl.col("sec") < RTH1))
        if "sym" in d.columns and v.get("sym"):
            d = d.filter(pl.col("sym") == v["sym"]) if (d["sym"] == v["sym"]).any() else d
        if not d.is_empty():
            v["bars"] = bars_for(d, day)
            did.append(p)
    with open(path + ".tmp", "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    print(f"{day}: patched {', '.join(did) or 'nothing'}")


def main():
    os.makedirs(OUT, exist_ok=True)
    have = {os.path.basename(x)[:10] for x in glob.glob(os.path.join(OUT, "*.json")) if os.path.basename(x)[:4].isdigit()}
    lake = sorted(os.path.basename(x)[5:] for x in glob.glob(os.path.join(SILVER, "date=*")))
    if sys.argv[1:2] == ["--patch"]:
        for day in sys.argv[2:]:
            patch(day)
        return
    days = sys.argv[1:] or [d for d in lake[-1:] if d not in have]
    for day in days:
        if day in have:
            print(f"{day}: live file exists, left alone")
            continue
        doc = build(day)
        if not doc["products"]:
            print(f"{day}: no lake data")
            continue
        with open(os.path.join(OUT, f"{day}.json.tmp"), "w") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        os.replace(os.path.join(OUT, f"{day}.json.tmp"), os.path.join(OUT, f"{day}.json"))
        print(f"{day}: wrote " + ", ".join(f"{p} {len(v['px'])} prices" for p, v in doc["products"].items()))
    days_all = sorted(os.path.basename(x)[:10] for x in glob.glob(os.path.join(OUT, "*.json")) if os.path.basename(x)[:4].isdigit())
    with open(os.path.join(OUT, "index.json.tmp"), "w") as fh:
        json.dump({"days": days_all}, fh)
    os.replace(os.path.join(OUT, "index.json.tmp"), os.path.join(OUT, "index.json"))


if __name__ == "__main__":
    main()

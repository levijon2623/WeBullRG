"""
build_futures_tpo.py -- write live/futures_tpo/DATE.json for PAST sessions from the lake's per-second futures tape
(lake/silver/futures-1s, written nightly by cleanbot-futures), in the format futures_live.py writes live (es_tpo.html).
Used so es_tpo.html has a prior session on its first day; afterwards futures_live's own files are the archive.
Approximation: each second's aggressor volume is put at that second's last price (the live file uses every print's price).

    python build_futures_tpo.py                 (the latest lake session missing from live/futures_tpo)
    python build_futures_tpo.py 2026-12-08 ...  (given dates; an existing live file is never overwritten)
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
SILVER = os.path.join(ROOT, "lake", "silver", "futures-1s")
OUT = os.path.join(ROOT, "live", "futures_tpo")
PRODUCTS = ("ES", "NQ", "RTY")
RTH0 = 9 * 3600 + 30 * 60
RTH1 = 16 * 3600


def build(day):
    doc = {"ts": time.time(), "day": day, "src": "lake-1s", "products": {}}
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
                              "px": [list(r) for r in px.iter_rows()]}
    return doc


def main():
    os.makedirs(OUT, exist_ok=True)
    have = {os.path.basename(x)[:10] for x in glob.glob(os.path.join(OUT, "*.json")) if os.path.basename(x)[:4].isdigit()}
    lake = sorted(os.path.basename(x)[5:] for x in glob.glob(os.path.join(SILVER, "date=*")))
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

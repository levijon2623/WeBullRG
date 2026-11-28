"""
freeze_fut_delta_base.py -> futures_delta_base.json: the TYPICAL per-minute futures aggressor delta by clock minute, for
the viewer's futures-delta RVOL tags (user, 2026-11-28: "es delta rvol, of sorts, tagging bars like our volume is on the
underlying"). DISPLAY ONLY.

Per product (ES / NQ / RTY), from the last 40 FULL sessions in lake/silver/futures-1s (the same tape rules as
futures_live.py: front contract, blocks excluded, aggressor side): |buy - sell| per RTH minute, averaged over sessions
(MEAN, so the heavy tail is inside the yardstick -- a median would tag a fifth of all minutes) and smoothed over +-2
clock minutes (the open and the close keep their own scale: the window never crosses 09:30 / 16:00). RVOL of a live
minute = |delta| / this. Printed: the share of all minutes at >= 1.5 / 2 / 3x (so the bands mean "unusual").

    python freeze_fut_delta_base.py         (refresh monthly; futures_live.py reloads it each session)
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
LAKE = os.path.join(ROOT, "lake", "silver", "futures-1s")
OUT = os.path.join(ROOT, "futures_delta_base.json")
N = 40


def minutes(p):
    x = pl.read_parquet(p).with_columns(m=pl.col("sec") // 60).filter((pl.col("m") >= 570) & (pl.col("m") < 960))
    g = x.group_by("m").agg(d=(pl.col("buy") - pl.col("sell")).sum())
    a = np.full(390, np.nan)
    for m, d in g.iter_rows():
        a[m - 570] = abs(d)
    return a


def main():
    out = {"built": None, "sessions": N, "products": {}}
    for prod in ("ES", "NQ", "RTY"):
        files = sorted(glob.glob(os.path.join(LAKE, "date=*", f"{prod}.parquet")))
        A, used = [], []
        for p in reversed(files):
            a = minutes(p)
            if np.isfinite(a).sum() >= 380:                         # full sessions only (no half days / fragments)
                A.append(a)
                used.append(p.split("date=")[1][:10])
            if len(A) == N:
                break
        A = np.array(A)
        mean = np.nanmean(A, 0)
        sm = np.array([np.nanmean(mean[max(0, i - 2):min(390, i + 3)]) for i in range(390)])
        r = A / sm
        shares = {k: round(float(np.nanmean(r >= k)) * 100, 1) for k in (1.5, 2, 3)}
        out["products"][prod] = {"from": min(used), "to": max(used), "typical": [round(float(v), 1) for v in sm]}
        out["built"] = max(used)
        print(f"{prod}: {len(A)} sessions {min(used)} .. {max(used)} | typical |delta| 09:30 {sm[0]:,.0f}, 09:35 {sm[5]:,.0f}, "
              f"10:30 {sm[60]:,.0f}, 12:30 {sm[180]:,.0f}, 15:50 {sm[380]:,.0f} | minutes at >= 1.5x {shares[1.5]}%, "
              f">= 2x {shares[2]}%, >= 3x {shares[3]}%")
    json.dump(out, open(OUT, "w"), separators=(",", ":"))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

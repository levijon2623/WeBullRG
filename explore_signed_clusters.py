"""
explore_signed_clusters.py -- EXPLORATORY: rejection-setup levels split by the TRUE aggressor delta of their volume cluster
(user, 2026-11-29: "sign/directionalize the volume clusters" -- the positions opened in a cluster get challenged when
price returns). validate_bvc showed an estimated delta cannot sign clusters (33% sign agreement), so this uses only TRUE
aggressor data: UW's futures tape -- RTH per second (lake/silver/futures-1s) and overnight per minute
(lake/silver/futures-overnight-1m), from 2026-07-27. EXPLORATORY ON SEEN EVENTS (these turns were in check_rejection_levels'
samples): a description and a count, nothing tested.

EVENTS: check_rejection_levels' turns / levels / touches / random walk, ES NQ RTY, t_r on 2026-07-28 or later.
CLUSTER DELTA over the turn window (30-minute bars p-2 .. min(p+2, r)), only volume INSIDE the zone's price band:
  RTH minute   the seconds whose last price is in the band: sum(buy - sell)
  other minute that minute's true (buy - sell) x the share of its high-low range inside the band
  signed by the turn: + = WITH the reversal ("INITIATIVE": aggressors drove the turn), - = AGAINST it ("ABSORPTION":
  aggressors were absorbed by passive orders). Kept if true data covers >= 80% of the window's minutes.

    python explore_signed_clusters.py
"""
from __future__ import annotations

import os

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
import check_rejection_levels as R                                # noqa: E402

START = "2026-07-28"


def day_of(tmin):
    return str(np.datetime64(int(tmin), "m").astype("datetime64[D]"))


class Tape:
    def __init__(self, prod):
        self.prod, self.rth, self.on = prod, {}, {}

    def rth_day(self, d):
        if d not in self.rth:
            p = f"lake/silver/futures-1s/date={d}/{self.prod}.parquet"
            self.rth[d] = pl.read_parquet(p).with_columns(m=pl.col("sec") // 60) if os.path.exists(p) else None
        return self.rth[d]

    def on_minutes(self, d):
        """overnight file for the night ending on session d -> {ET wall-clock minute: (low, high, buy - sell)}."""
        if d not in self.on:
            p = f"lake/silver/futures-overnight-1m/date={d}/{self.prod}.parquet"
            out = {}
            if os.path.exists(p):
                x = pl.read_parquet(p)
                ts = x["minute"]
                if ts.dtype != pl.Datetime:
                    ts = ts.cast(pl.Datetime)
                if getattr(ts.dtype, "time_zone", None):
                    ts = ts.dt.convert_time_zone("America/New_York").dt.replace_time_zone(None)
                mins = ts.cast(pl.Int64).to_numpy() // 60_000_000
                for m, lo, hi, b, s in zip(mins, x["low"].to_list(), x["high"].to_list(), x["buy"].to_list(), x["sell"].to_list()):
                    out[int(m)] = (lo, hi, (b or 0) - (s or 0))
            self.on[d] = out
        return self.on[d]


def cluster_delta(tape, D, i0, i1, lo_b, hi_b):
    tot, covered = 0.0, 0
    for k in range(i0, i1):
        tm = int(D["t"][k]); d = day_of(tm); mod = tm % 1440
        if 570 <= mod < 960:
            x = tape.rth_day(d)
            if x is None:
                continue
            y = x.filter((pl.col("m") == mod) & (pl.col("last") >= lo_b) & (pl.col("last") <= hi_b))
            tot += float((y["buy"] - y["sell"]).sum()); covered += 1
        else:
            nd = d if mod < 570 else day_of(tm + 1440)                 # evening minutes belong to the next session's night
            row = tape.on_minutes(nd).get(tm)
            if row is None:
                continue
            lo, hi, dl = row
            share = 1.0 if hi == lo and lo_b <= lo <= hi_b else max(0.0, min(hi, hi_b) - max(lo, lo_b)) / max(hi - lo, 1e-9)
            tot += dl * share; covered += 1
    return tot, covered / max(i1 - i0, 1)


def main():
    rng = np.random.default_rng(7)
    rows = []
    for prod in ("ES", "NQ", "RTY"):
        D = R.load(prod)
        seg, adr, B = R.prepare(D)
        tape = Tape(prod)
        n_turn = 0
        for p, r, side, A in R.turns(B, adr):
            lv = R.level_for(D, seg, B, p, r, side, A)
            if lv is None:
                continue
            L, F, rv, end, t_r = lv
            if day_of(t_r) < START:
                continue
            n_turn += 1
            i0, i1 = B["a"][max(p - 2, 0)], B["b"][min(p + 2, r)]
            dl, cov = cluster_delta(tape, D, i0, i1, min(L, F), max(L, F))
            if cov < 0.8:
                continue
            j0 = end
            j1 = min(int(np.searchsorted(D["t"], t_r + R.WEEK, side="right")), int(np.searchsorted(seg, seg[end - 1], side="right")))
            if j1 - j0 < 60:
                continue
            r1, r2 = R.touch_outcomes(D["h"][j0:j1][None, :], D["l"][j0:j1][None, :], L, F, side, 0.10 * A, 0.02 * A)
            nh, nl = R.null_paths(D, j0, j1, rng)
            n1, n2 = R.touch_outcomes(nh, nl, L, F, side, 0.10 * A, 0.02 * A)
            rows.append(dict(prod=prod, d=day_of(t_r), side=side, sd=dl * side, rv=rv, r1=int(r1[0]), r2=int(r2[0]), n1=n1, n2=n2))
        print(f"{prod}: {n_turn} levels since {START}, {sum(r['prod'] == prod for r in rows)} with true-delta coverage >= 80%")

    def rate(v):
        v = [x for x in v if x >= 0]
        return sum(v), len(v)
    print("\nby the cluster's TRUE delta (signed by the turn): INITIATIVE = with the reversal, ABSORPTION = against it")
    for lab, g in (("INITIATIVE", [r for r in rows if r["sd"] > 0]), ("ABSORPTION", [r for r in rows if r["sd"] < 0])):
        print(f"  {lab}: {len(g)} levels ({', '.join(f'{p} {sum(r[chr(112) + chr(114) + chr(111) + chr(100)] == p for r in g)}' for p in ('ES', 'NQ', 'RTY'))})")
        for t in (1, 2):
            rh, rn = rate([r[f"r{t}"] for r in g]); nh, nn = rate([x for r in g for x in r[f"n{t}"]])
            if rn and nn:
                print(f"     touch {t}: HOLD {rh / rn * 100:5.1f}% (n {rn}) vs random walk {nh / nn * 100:5.1f}% -> {(rh / rn - nh / nn) * 100:+.1f} pts")
    sh = np.mean([r["sd"] < 0 for r in rows]) * 100 if rows else float("nan")
    print(f"\nabsorption clusters: {sh:.0f}% of {len(rows)} signed clusters")
    for lab, g in (("heavy turns (RVOL >= 1.5)", [r for r in rows if r["rv"] and r["rv"] >= 1.5]), ("light turns (< 1.0)", [r for r in rows if r["rv"] and r["rv"] < 1.0])):
        if g:
            print(f"  {lab}: absorption {np.mean([r['sd'] < 0 for r in g]) * 100:.0f}% of {len(g)}")


if __name__ == "__main__":
    main()

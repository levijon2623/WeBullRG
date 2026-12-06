"""
check_volume_climax_holdout.py -- PRE-REGISTERED 2026-12-06 (user: "They're in, go ahead and lock it."), committed BEFORE
the pre-2019 Stooq history is read for any volume-climax question.

CLAIM (explore_volume_climax, odd months, seen): a SELLING CLIMAX -- a new 20-session closing low on heavy volume --
bounces more over the next session than an ordinary new 20-session low. Odd months, lows, 1 session, RVOL >= 1.5:
futures climax +0.514 (n 64) vs other +0.086 -> +0.428; ETF +0.585 (n 35) vs +0.417 -> +0.168.

DATA     Stooq daily SPY / QQQ / IWM (spy_us_d.csv, qqq_us_d.csv, iwm_us_d.csv in _stooq_cache/, downloaded by the user
         2026-12-06; split/dividend adjusted; consolidated volume). Stooq's history starts 2005-02-25 for SPY and IWM
         and 1999-03-10 for QQQ, so the holdout is QQQ 2000 .. 2018 and SPY / IWM 2005 .. 2018. Never used by any
         discovery (those used ETF 2023-10 .. and futures 2019-01 ..).
DEFINITIONS (imported unchanged from the discovery code):
  explore_obv_divergence.enrich  -- P = close (no roll on ETFs), forward z-return over k sessions = log return /
                                    (20-session daily log-return sd x sqrt(k)).
  explore_volume_climax.events   -- new 20-session closing LOW = close below the min of the prior 19 closes (HIGH
                                    mirror); RVOL = volume / median volume of the 20 prior sessions.
SAMPLE   event sessions 2000-01-01 .. 2018-12-31, three tickers pooled. Read ONCE.
PRIMARY  LOWS only, k = 1 session: mean f1 of climax lows (RVOL >= 1.5) minus mean f1 of other new lows (RVOL < 1.5).
         95% interval by resampling calendar MONTHS (all tickers' events in a month move together; 2,000, seed
         20261206). PASS = the whole interval ABOVE 0.
REPORTED, not tested: k = 5 and 10; RVOL >= 2.0; by ticker; excluding 2008-2009; excluding quarterly expiry Fridays
         (3rd Friday of Mar / Jun / Sep / Dec -- mechanical volume); climax HIGHS (climax - other, < 0 = fade).
MACHINERY (first; a failure stops the run) the same code on the discovery ODD months reproduces futures +0.428 and
         ETF +0.168 (+-0.005). DATA CHECK: each file has Date/Open/High/Low/Close/Volume, unique increasing dates,
         positive volume in the window.
WHAT A PASS BUYS: a "selling climax" tag on the viewer's daily context (next-session bounce lean), with its own
  forward check before it touches any sizing or entry. A FAIL closes the volume-climax lead.

RESULT (run once, 2026-12-06): machinery OK (futures +0.428, ETF +0.168); data checks OK. HOLDOUT 2000-01 .. 2018-12,
  1,061 new 20-session lows (422 at RVOL >= 1.5), 2,291 new highs. PRIMARY lows 1d: climax +0.047 (n 422) vs other
  +0.147 (n 639) = -0.100 [-0.325, +0.121] -> FAIL, and the wrong sign. Reported: 5d -0.033, 10d -0.040; RVOL >= 2.0
  +0.035 [-0.238, +0.308] (n 160); SPY -0.106 / QQQ -0.147 / IWM -0.045; excl 2008-09 -0.144; excl expiry Fridays
  -0.087; climax highs -0.011 (no fade). VERDICT: new lows bounce a little either way (+0.05 .. +0.15 sd next day),
  heavy volume adds nothing. The odd-month selling-climax lead was noise; the volume-climax lead is closed.

    python check_volume_climax_holdout.py      (writes _cue_cache/volume_climax_RESULT.txt; refuses to run twice)
"""
from __future__ import annotations

import datetime as dt
import glob
import os

import numpy as np
import pandas as pd

from explore_obv_divergence import CACHE, enrich
from explore_volume_climax import boot, events

RESULT = os.path.join("_cue_cache", "volume_climax_RESULT.txt")
SEED = 20261206
START, END = dt.date(2000, 1, 1), dt.date(2018, 12, 31)
FILES = {"SPY": "spy_us_d.csv", "QQQ": "qqq_us_d.csv", "IWM": "iwm_us_d.csv"}


def contrast(sub, f, kind, thr):
    s = sub[sub.kind == kind]
    a, b = s[s.rvol >= thr][f], s[s.rvol < thr][f]
    return (a.mean() - b.mean() if len(a) and len(b) else np.nan), len(a), len(b), a.mean(), b.mean()


def load(tk):
    path = glob.glob(os.path.join("_stooq_cache", FILES[tk]))[0]
    d = pd.read_csv(path)
    assert list(d.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"], (tk, list(d.columns))
    d["day"] = pd.to_datetime(d["Date"]).dt.date
    assert d["day"].is_monotonic_increasing and not d["day"].duplicated().any(), tk
    d = d.rename(columns={"Open": "O", "High": "H", "Low": "L", "Close": "C", "Volume": "V"})
    d["ctr"], d["VWNET"], d["ND"] = 0, 0.0, np.nan
    return enrich(d[["day", "O", "H", "L", "C", "V", "ctr", "VWNET", "ND"]].copy(), tk, "STQ")


def quad_witch(d):
    return d.month in (3, 6, 9, 12) and d.weekday() == 4 and 15 <= d.day <= 21


def main():
    if os.path.exists(RESULT):
        raise SystemExit(f"{RESULT} exists -- this test is read ONCE.")
    lines = []

    def say(s=""):
        print(s, flush=True); lines.append(s)

    def finish():
        os.makedirs("_cue_cache", exist_ok=True)
        open(RESULT, "w").write("\n".join(lines) + "\n")

    disc = events(pd.read_pickle(CACHE)).dropna(subset=["rvol"])
    disc = disc[disc["day"].map(lambda d: d.month % 2 == 1)].dropna(subset=["f1"])
    mf = contrast(disc[disc.asset == "FUT"], "f1", "LOW", 1.5)[0]
    me = contrast(disc[disc.asset == "ETF"], "f1", "LOW", 1.5)[0]
    ok = abs(mf - 0.428) <= 0.005 and abs(me - 0.168) <= 0.005
    say(f"MACHINERY odd months lows 1d RVOL>=1.5: futures {mf:+.3f} (exp +0.428), ETF {me:+.3f} (exp +0.168)  "
        f"{'OK' if ok else 'FAILED'}")
    if not ok:
        return finish()

    df = pd.concat([load(tk) for tk in FILES], ignore_index=True)
    for tk, g in df.groupby("name"):
        w = g[(g.day >= START) & (g.day <= END)]
        say(f"DATA {tk}: {g.day.min()} .. {g.day.max()}, window rows {len(w)}, non-positive volume {(w.V <= 0).sum()}")
        if (w.V <= 0).any():
            say("DATA CHECK FAILED"); return finish()
    ev = events(df).dropna(subset=["rvol", "f1"])
    ev = ev[(ev.day >= START) & (ev.day <= END)].copy()
    rng = np.random.default_rng(SEED)
    L = ev[ev.kind == "LOW"]
    d, na, nb, ca, ob = contrast(ev, "f1", "LOW", 1.5)
    lo, hi = boot(ev, lambda s: contrast(s, "f1", "LOW", 1.5)[0], rng)
    say(f"\nHOLDOUT {ev.day.min()} .. {ev.day.max()}: {len(L)} new 20-session lows, {na} climax (RVOL >= 1.5), "
        f"{len(ev) - len(L)} new highs")
    say(f"PRIMARY lows 1d: climax {ca:+.3f} (n {na}) - other {ob:+.3f} (n {nb}) = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
        f"-> {'PASS' if lo > 0 else 'FAIL'}")

    say("\nreported, not tested:")
    rows = [("lows 5d RVOL>=1.5", ev.dropna(subset=["f5"]), "f5", "LOW", 1.5),
            ("lows 10d RVOL>=1.5", ev.dropna(subset=["f10"]), "f10", "LOW", 1.5),
            ("lows 1d RVOL>=2.0", ev, "f1", "LOW", 2.0)]
    rows += [(f"lows 1d {tk}", ev[ev.name == tk], "f1", "LOW", 1.5) for tk in FILES]
    rows += [("lows 1d excl 2008-2009", ev[~ev.day.map(lambda x: x.year in (2008, 2009))], "f1", "LOW", 1.5),
             ("lows 1d excl expiry Fridays", ev[~ev.day.map(quad_witch)], "f1", "LOW", 1.5),
             ("HIGHS 1d RVOL>=1.5 (<0 = fade)", ev, "f1", "HIGH", 1.5)]
    for lab, S, f, kind, thr in rows:
        d2, a2, b2, c2, o2 = contrast(S, f, kind, thr)
        l2, h2 = boot(S, lambda s: contrast(s, f, kind, thr)[0], rng)
        say(f"   {lab:32} climax {c2:+.3f} (n {a2:>3}) other {o2:+.3f} (n {b2:>4})  diff {d2:+.3f} [{l2:+.3f}, {h2:+.3f}]")
    finish()


if __name__ == "__main__":
    main()

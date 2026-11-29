"""
calibrate_london_odds.py -- does the overnight-extreme HOLD-ODDS table (explore_london_odds, ES discovery) hold up out of
sample before the viewer shows it? (user, 2026-11-28: "Sounds good, please do" -- calibrate, then chart London levels.)
Rule written and committed BEFORE the holdout samples below are read.

TABLE (--freeze, ES ODD months = discovery, already read): P(the overnight extreme holds as the session's extreme
through 16:59) per WHO set it (Asia 18:00-01:59 / London 02:00-04:59 / NY pre 05:00-09:29) x DISTANCE from the 09:30
open in 5-day ADR units (0-0.05, 0.05-0.10, 0.10-0.20, 0.20-0.35, >= 0.35); a cell with fewer than 15 discovery cases
uses the bucket's all-window rate. Highs and lows pooled. -> london_odds_frozen.json (also what the viewer will show).
CHECK (--check, ONCE): three samples, each read once -- ES EVEN months, NQ all sessions, RTY all sessions.
  Per cell with >= 30 holdout cases: WITHIN if |realized - frozen| <= max(2 x sqrt(p (1 - p) / n), 5 pts), p = frozen.
  A sample PASSES if >= 90% of its eligible cells are WITHIN. CALIBRATED = all three pass -> the viewer shows the odds.
  Reported, not scored: Brier score of the frozen table vs the random-walk odds vs a distance-only (all-window) table.
NQ / RTY note: they were read once already for the UNCONDITIONAL London-extreme test (check_london_extreme); this
conditional table has never been applied to them.

RESULT (checked once, 2026-11-28): NOT CALIBRATED -- cells within tolerance ES even 8/11 (73%), NQ 9/13 (69%), RTY 8/13
(62%); the middle-distance London premium shrank or reversed out of sample (NQ / RTY London 0.05-0.20 held LESS than the
table). Brier: table ~ distance-only (0.190-0.198); the random walk's 0.178-0.182 uses that day's REALIZED RTH volatility
(not knowable at 09:30) -- an implied-move version is the knowable analogue (not built). Viewer shows levels WITHOUT odds.

    python calibrate_london_odds.py --freeze
    python calibrate_london_odds.py --check        (writes _london_cache/CALIBRATION.txt; refuses to run again)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import explore_london_odds as E                                    # noqa: E402

FROZEN = os.path.join(ROOT, "london_odds_frozen.json")
OUT = os.path.join(ROOT, "_london_cache", "CALIBRATION.txt")
WINS = ("Asia", "London", "NY pre")


def bucket(d):
    for k, (a, b) in enumerate(E.BUCKETS):
        if a <= d < b:
            return k
    return None


def freeze():
    rows = [r for r in E.collect("ES", lambda s: s.month % 2 == 1) if r["above"]]
    tab = {}
    for k in range(len(E.BUCKETS)):
        allb = [r["hold"] for r in rows if bucket(r["dist"]) == k]
        for w in WINS:
            g = [r["hold"] for r in rows if r["win"] == w and bucket(r["dist"]) == k]
            src = g if len(g) >= 15 else allb
            tab[f"{w}|{k}"] = dict(p=round(float(np.mean(src)), 4), n=len(g), pooled=len(g) < 15)
        tab[f"all|{k}"] = dict(p=round(float(np.mean(allb)), 4), n=len(allb), pooled=False)
    json.dump(dict(built="2026-11-28", source="ES odd months 2019-2026 (explore_london_odds)", buckets=E.BUCKETS,
                   windows=list(WINS), table=tab), open(FROZEN, "w"), indent=1)
    for w in WINS:
        print(f"{w:<7} " + "  ".join(f"{tab[f'{w}|{k}']['p'] * 100:5.1f}%{'*' if tab[f'{w}|{k}']['pooled'] else ' '}(n{tab[f'{w}|{k}']['n']})" for k in range(len(E.BUCKETS))))
    print(f"-> {FROZEN}  (* = fewer than 15 cases: the bucket's all-window rate)")


def check():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists -- checked once")
    T = json.load(open(FROZEN))["table"]
    L = []
    ok_all = True
    for prod, keep, lab in (("ES", lambda s: s.month % 2 == 0, "ES even months"), ("NQ", lambda s: True, "NQ all"),
                            ("RTY", lambda s: True, "RTY all")):
        rows = [r for r in E.collect(prod, keep) if r["above"] and bucket(r["dist"]) is not None]
        L.append(f"== {lab}: {len(rows)} overnight extremes")
        within = elig = 0
        for w in WINS:
            cells = []
            for k in range(len(E.BUCKETS)):
                g = [r["hold"] for r in rows if r["win"] == w and bucket(r["dist"]) == k]
                p = T[f"{w}|{k}"]["p"]
                if len(g) >= 30:
                    real = float(np.mean(g))
                    tol = max(2 * np.sqrt(p * (1 - p) / len(g)), 0.05)
                    ok = abs(real - p) <= tol
                    elig += 1; within += ok
                    cells.append(f"{real * 100:5.1f} vs {p * 100:5.1f} (n{len(g)}){'' if ok else ' X'}")
                else:
                    cells.append(f"(n{len(g)})")
            L.append(f"   {w:<7} " + " | ".join(cells))
        frac = within / elig if elig else 0
        passed = frac >= 0.90
        ok_all &= passed
        y = np.array([r["hold"] for r in rows], float)
        pt = np.array([T[f"{r['win']}|{bucket(r['dist'])}"]["p"] for r in rows])
        pa = np.array([T[f"all|{bucket(r['dist'])}"]["p"] for r in rows])
        prw = np.array([r["rw"] for r in rows])
        L.append(f"   cells within tolerance {within}/{elig} ({frac * 100:.0f}%) -> {'PASS' if passed else 'FAIL'} | Brier: table "
                 f"{np.mean((pt - y) ** 2):.4f}, distance-only {np.mean((pa - y) ** 2):.4f}, random walk {np.mean((prw - y) ** 2):.4f}")
    L.append(f"VERDICT: {'CALIBRATED -- the viewer may show the odds' if ok_all else 'NOT calibrated -- show the levels without odds'}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    freeze() if "--freeze" in sys.argv else check() if "--check" in sys.argv else sys.exit(__doc__)

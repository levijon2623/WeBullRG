"""
iv_watch.py -- the EVENT-WEEK IV WATCH (user, 2026-11-29: "let's also keep an eye on IV" into the 12-04 jobs report,
the 12-09 FOMC and the 12-10 CPI). Reads the daily probe_event_window.py snapshots in _event_iv_cache/asof-D.json
(one per session close) and lines them up: per family, per expiry, the ETF's ATM IV and the PRICED 1-sigma move for
that day (forward variance between consecutive expiries, calendar time -- the probe's definition), with
  x typ   = the priced move / a typical day (RV21 / sqrt(252), RV21 from that morning's positioning map)
  prem    = the priced move / the median priced move of the window's NON-event weekdays in the same snapshot
            (> 1 = the day carries extra variance: the event premium the market is paying for)
Day over day the columns show the premium building into an event and the crush after it.

    python probe_event_window.py --asof D --expiries <window> --out _event_iv_cache/asof-D.json    (after each close)
    python iv_watch.py [--family SP]
CONTEXT, NOT A SIGNAL (our tests: event / VIX conditioning never improved the implied-move band; options price events).
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "_event_iv_cache")


def event_days(doc):
    out = {}
    for e in doc.get("events", []):
        if e.get("tier") == 1:
            out.setdefault(e["d"], []).append(e.get("short") or e["name"][:8])
    return {d: "/".join(sorted(set(v))) for d, v in out.items()}


def main():
    want = sys.argv[sys.argv.index("--family") + 1] if "--family" in sys.argv else None
    snaps = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(CACHE, "asof-*.json")))]
    if not snaps:
        sys.exit(f"no snapshots in {CACHE}")
    ev = {}
    for s in snaps:
        ev.update(event_days(s))
    for key in snaps[-1]["families"]:
        if want and key != want:
            continue
        exps = sorted({x["e"] for s in snaps for x in s["families"].get(key, {}).get("days", []) if x["in_window"]})
        f0 = snaps[-1]["families"][key]
        print(f"\n{key}: {f0['etf']} / {f0['idx']}   cells = ATM IV % | priced move % | x typical day | x non-event median")
        print(f"  {'expiry':<16}" + "".join(f"{'asof ' + s['asof'][5:]:>26}" for s in snaps))
        for e in exps:
            wd = dt.date.fromisoformat(e).strftime("%a")
            row = f"  {e[5:]} {wd} {ev.get(e, ''):<6}"
            for s in snaps:
                F = s["families"].get(key) or {}
                days = [x for x in F.get("days", []) if x["in_window"]]
                x = next((d for d in days if d["e"] == e), None)
                if not x or e <= s["asof"] or x.get("move") is None:
                    row += f"{'-':>26}"
                    continue
                # non-event weekdays after the first expiry (the first carries the weekend / overnight from the as-of)
                base = [d["move"] for d in days[1:] if d.get("move") and d["e"] not in ev]
                med = statistics.median(base) if base else None
                typ = (F.get("rv21") or 0) / (252 ** 0.5)          # rv21 is annualised, in percent
                cell = f"{x['atm_iv'] or 0:5.1f} | {x['move']:4.2f}"
                cell += f" | {x['move'] / typ:3.1f}x" if typ else " |  -  "
                cell += f" | {x['move'] / med:3.1f}x" if med else " |  -  "
                row += f"{cell:>26}"
            print(row)
    print("\n(first expiry after each as-of includes the weekend / overnight; prem baseline excludes it and event days)")


if __name__ == "__main__":
    main()

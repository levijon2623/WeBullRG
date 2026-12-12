"""
check_btc_updown_forward.py -- LOCKED forward read of poly_btc_forward.py's log (user, 2026-12-12). LOCAL ONLY.
Committed BEFORE any forward window was logged.

RULE     5m BTC Up/Down, a side's first touch of 93 / 94 / 95c with <= 60 s left, held to resolution, no stop.
SAMPLE   every 5m window from 2026-12-12 00:00 UTC (unread by any study; the holdout sample ended 12-10).
READ     ONCE, on or after 2027-03-12 (~26,000 windows). Before that the script prints only counts (windows, entries) --
         no P&L, win rate or interval, so nothing can be tuned or stopped early on the result.
PRIMARY  mean P&L per entry at the REALISTIC fill (the touching trade's own price, taker fee 0.05 p(1-p)), pooled over the
         three levels; 95% day-block bootstrap (seed 20261212). PASS = lower bound > 0.
SECONDARY fill +1c; the discovery convention (entry at the level); per level; worst day; weekly P&L curve.

    python -X utf8 check_btc_updown_forward.py             (counts only before the read date)
    python -X utf8 check_btc_updown_forward.py --read      (refused before 2027-03-12; runs once, writes the RESULT file)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, "live", "poly_forward", "btc5m_rule.jsonl")
OUT = os.path.join(ROOT, "check_btc_updown_forward_RESULT.txt")
READ_ON = dt.date(2027, 3, 12)
SEED = 20261212


def boot(v, d, nb=2000):
    rng = np.random.default_rng(SEED)
    v, d = np.asarray(v, float), np.asarray(d)
    ud = np.unique(d)
    sums = np.array([v[d == x].sum() for x in ud]); cnt = np.array([(d == x).sum() for x in ud])
    pk = rng.integers(0, len(ud), (nb, len(ud)))
    bs = sums[pk].sum(1) / cnt[pk].sum(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    if not os.path.exists(LOG):
        sys.exit("no forward log yet")
    W = [json.loads(l) for l in open(LOG)]
    ok = [w for w in W if w.get("status") == "ok"]
    E = [dict(e, day=w["start"] // 86400) for w in ok for e in w["entries"]]
    print(f"forward log: {len(W)} windows ({len(ok)} resolved with trades), {len(E)} entries, "
          f"{dt.datetime.fromtimestamp(W[0]['start'], dt.timezone.utc):%Y-%m-%d} .. "
          f"{dt.datetime.fromtimestamp(W[-1]['start'], dt.timezone.utc):%Y-%m-%d %H:%M} UTC")
    if "--read" not in sys.argv:
        print(f"P&L hidden until {READ_ON} (locked read)."); return
    if dt.date.today() < READ_ON:
        sys.exit(f"locked: the read is on or after {READ_ON}")
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists -- the forward test has been read once.")
    d = [e["day"] for e in E]
    lines = [f"windows {len(ok)}, entries {len(E)}"]
    m, lo, hi = boot([e["pnl_real"] for e in E], d)
    lines.append(f"PRIMARY realistic fill: {m * 100:+.2f}c [{lo * 100:+.2f}, {hi * 100:+.2f}] -> {'PASS' if lo > 0 else 'FAIL'}")
    for k, lab in (("pnl_real1", "fill +1c"), ("pnl_level", "entry at the level")):
        m, lo, hi = boot([e[k] for e in E], d)
        lines.append(f"  {lab}: {m * 100:+.2f}c [{lo * 100:+.2f}, {hi * 100:+.2f}]")
    for lv in (0.93, 0.94, 0.95):
        g = [e for e in E if e["level"] == lv]
        if g:
            m, lo, hi = boot([e["pnl_real"] for e in g], [e["day"] for e in g])
            lines.append(f"  {lv * 100:.0f}c: n {len(g)} win {np.mean([e['won'] for e in g]) * 100:.1f}% realistic {m * 100:+.2f}c [{lo * 100:+.2f}, {hi * 100:+.2f}]")
    txt = "\n".join(lines)
    print(txt)
    open(OUT, "w").write(txt + "\n")


if __name__ == "__main__":
    main()

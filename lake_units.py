"""
lake_units.py -- which UNITS the lake's option-contracts-1m iv_close is in, per DAY and TICKER (found 2026-11-28).

The vendor's iv_close is annualised on some days and a DAILY (calendar-day) vol on others, and the switch is NOT one
date for everyone: SPY daily 2024-09-23 .. 2025-12-31; IWM daily 2024-09-20 .. 2026-06-18; QQQ flips day to day through
2026-01 .. 2026-05 -- and on those QQQ days CALLS are daily while PUTS are annualised (2026-01-14 ATM 0.0145 vs 0.297).
So the unit is decided per DAY, TICKER and OPTION TYPE. A date rule (the first fix, 11-27) mis-converted IWM / QQQ for
months. Decide by the market itself: the ATM 0DTE straddle's mid implies a daily vol (mid / (sqrt(2/pi) S sqrt(T_days))); the raw iv_close is
~1x that when daily and ~19x (sqrt(365)) when annualised -- a factor no market move can bridge.

    u = iv_units(rows, spot_by_minute)    # {'call': True/False/None, 'put': ...}  True = annualised (divide by sqrt(365))
"""
from __future__ import annotations

import math

import numpy as np

SAMPLE = range(630, 691, 5)          # 10:30 .. 11:30 (quotes settled, plenty of time to 16:00)


def iv_units(rows, spot, close_m=960):
    """rows: iterable of (option_type 'call'/'put', strike, minute, bid, ask, iv) for ONE ticker's 0DTE on one day;
    spot: {minute: underlying close}. Per type: median over the sample minutes of the raw ATM iv / the straddle-implied
    daily vol. True = annualised, False = daily, None = no usable sample (fall back to the date rule)."""
    q = {}
    for ty, k, mm, b, a, iv in rows:
        if mm in SAMPLE and b is not None and a is not None and a >= b and a > 0 and iv:
            q[(ty, round(k, 1), int(mm))] = ((b + a) / 2, iv)
    ratios = {"call": [], "put": []}
    for mm in SAMPLE:
        S = spot.get(mm)
        if not S:
            continue
        K = round(S)
        c, p = q.get(("call", float(K), mm)), q.get(("put", float(K), mm))
        if not c or not p:
            continue
        implied = (c[0] + p[0]) / (math.sqrt(2 / math.pi) * S * math.sqrt((close_m - mm) / 1440))
        if implied > 0:
            ratios["call"].append(c[1] / implied)
            ratios["put"].append(p[1] / implied)
    out = {}
    for ty, rs in ratios.items():
        r = float(np.median(rs)) if len(rs) >= 3 else None
        out[ty] = None if r is None else True if r > 5 else False if r < 2.5 else None
    return out


def date_rule(d):
    """the 11-27 fallback (SPY's eras) -- only when the straddle check has no sample."""
    return d < "2024-09-23" or d >= "2026-01-02"

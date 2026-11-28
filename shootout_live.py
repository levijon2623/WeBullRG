"""
shootout_live.py -- the live SHOOTOUT pill (user, 2026-11-27). DISPLAY ONLY; run from strike_cue.py once a minute.

THE SHOOTOUT IS ON while the tape moves faster than the ATM 0DTE options priced in -- explore_shootout_end.py's
definition A, computed the same way:
  VR(m)   mean of the squared overlapping 5-minute log returns over the trailing 15 minutes (from 09:35; one return at
          09:35, three or more from 09:37) / what the ATM 0DTE IV at the window start priced for 5 minutes,
          iv_daily^2 x 5 / 1440. ATM = the strike nearest the minute's close, IV = mean of call and put (a quote up to
          3 minutes old), DAILY units (live UW implied_volatility is annualised: / sqrt(365)).
  OVER    at the first minute m >= 09:35 from which VR stays < 1 for 5 straight minutes -- known 4 minutes later.
The pill shows the live VR, minutes below 1 so far ("cooling 2/5"), and the HISTORY (shootout_typical.json): the
ticker's median end, and what sessions still on at this point usually did. COUNTDOWN (holdout PASS 2026-11-27,
check_shootout_countdown.py -> shootout_countdown_frozen.json): "likely to ~HH:MM" with that checkpoint's holdout error,
refreshed only at 09:35 / 09:40 / 09:45 / 09:50 / 10:00 / 10:15 / 10:30 as validated; live == scored on 219/219
replayed holdout checkpoint rows (within 0.1 min).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "shootout_typical.json")
M0, M_END, CAP, SHOW_UNTIL = 570, 575, 660, 660


def load_table():
    try:
        return json.load(open(TABLE))
    except (OSError, ValueError):
        return None


def iv_by_minute(bars, quotes):
    """{minute: ATM IV, daily}. bars = (m, open, high, low, close, volume); quotes = {minute: {(K, 'C'|'P'): (mid, iv_ANNUAL)}}."""
    out = {}
    if bars is None:
        return out
    for mm, cl in zip(bars[:, 0].astype(int), bars[:, 4]):
        K = int(round(cl))
        for back in range(0, 4):
            sn = quotes.get(int(mm) - back) or {}
            c, p = sn.get((K, "C")), sn.get((K, "P"))
            if c and p and c[1] and p[1]:
                out[int(mm)] = (_daily(c[1]) + _daily(p[1])) / 2
                break
    return out


def _daily(iv):
    """live UW iv is annualised (checked 2026-11-28, calls and puts); the LAKE mixes units by day / ticker / type
    (lake_units.py), so guard anyway: an ETF 0DTE never prices under 6% annualised -> anything below is already daily."""
    return iv if iv < 0.06 else iv / math.sqrt(365)


def vr_series(bars, ivd, upto):
    """explore_shootout_end's VR for minutes 09:35 .. upto."""
    if bars is None:
        return {}
    m, c = bars[:, 0].astype(int), bars[:, 4]
    idx = {mm: i for i, mm in enumerate(m)}
    vr = {}
    for mm in range(M_END, upto + 1):
        k0 = max(M0 + 5, mm - 10)
        r5 = [math.log(c[idx[k]] / c[idx[k - 5]]) for k in range(k0, mm + 1) if k in idx and (k - 5) in idx]
        base = ivd.get(k0 - 5) or ivd.get(k0 - 4) or ivd.get(M0 + 1)
        if len(r5) >= min(3, mm - M_END + 1) and base:
            vr[mm] = float(np.mean(np.square(r5)) / (base ** 2 * 5 / 1440))
    return vr


def end_of(vr, upto, thr=1.0, sustain=5):
    """the end minute if already known by `upto` (needs sustain minutes below thr), else None."""
    for m_ in range(M_END, upto - sustain + 2):
        if all(vr.get(k) is not None and vr[k] < thr for k in range(m_, m_ + sustain)):
            return m_
    return None


FROZEN = os.path.join(HERE, "shootout_countdown_frozen.json")


def load_countdown():
    try:
        return json.load(open(FROZEN))
    except (OSError, ValueError):
        return None


def forecast(cd, tk, bars, ivd, vr, t30, M):
    """check_shootout_countdown's frozen model (holdout PASS 2026-11-27) at the latest checkpoint <= M: the predicted
    end and that checkpoint's holdout error. Updated ONLY at the checkpoints, as validated. None when not computable."""
    if not cd or tk not in cd.get("coef", {}) or bars is None or not t30:
        return None
    cks = [c for c in cd["checks"] if c <= M]
    if not cks:
        return None
    c0 = cks[-1]
    m = bars[:, 0].astype(int)
    f5 = bars[(m >= M0) & (m < M0 + 5)]
    o = bars[m == M0]
    if not len(f5) or not len(o) or ivd.get(M0 + 1) is None or vr.get(c0) is None:
        return None
    x = dict(RNG5=(f5[:, 2].max() - f5[:, 3].min()) / (t30 * o[0, 1]), IV0=ivd[M0 + 1], VRm=vr[c0])
    row = []
    for f in cd["inputs"]:
        a = cd["refs"][tk][f]
        row.append((np.searchsorted(a, x[f], "left") + np.searchsorted(a, x[f], "right")) / (2 * len(a)) if a else 0.5)
    row += [1.0 if c == c0 else 0.0 for c in cd["checks"]]
    rem = float(np.clip(np.expm1(np.dot(row, cd["coef"][tk])), 0, cd["cap"] - c0))
    end = int(round(c0 + rem))
    return dict(end_m=end, end=f"{end // 60}:{end % 60:02d}", as_of=f"{c0 // 60}:{c0 % 60:02d}", rem=round(rem, 1),
                mae=cd["holdout_mae"].get(str(c0)), inputs={k: round(float(v), 4) for k, v in x.items()})


def state(tk, bars, quotes, M, table, cd=None, t30=None):
    """the pill's object for ticker tk at the last closed minute M, or None outside 09:30 .. 11:00."""
    if M < M0 or M > SHOW_UNTIL:
        return None
    hm = lambda x: f"{x // 60}:{x % 60:02d}"                     # noqa: E731
    T = (table or {}).get("tickers", {}).get(tk) or {}
    typ = dict(median=hm(T["median"]), q25=hm(T["q25"]), q75=hm(T["q75"])) if T else None
    if M < M_END:
        return dict(state="opening", mins=M - M0 + 1, typical=typ)
    ivd = iv_by_minute(bars, quotes)
    vr = vr_series(bars, ivd, M)
    if M not in vr:
        return dict(state="no data", typical=typ)
    end = end_of(vr, M)
    if end is not None:
        return dict(state="over", end=hm(end), end_m=end, vr=round(vr[M], 2), typical=typ)
    cool = 0
    for k in range(M, M_END - 1, -1):
        if vr.get(k) is not None and vr[k] < 1:
            cool += 1
        else:
            break
    cp = str(max(M_END, (M // 5) * 5))
    so = T.get("still_on", {}).get(cp) if T else None
    return dict(state="on", vr=round(vr[M], 2), cool=cool, mins=M - M0 + 1, typical=typ,
                still_on=dict(at=hm(int(cp)), median=hm(so["median"]), q25=hm(so["q25"]), q75=hm(so["q75"]),
                              n=so["n"], past_cap=so["past_cap"]) if so else None,
                forecast=forecast(cd, tk, bars, ivd, vr, t30, M))


# ---------------------------------------------------------------------------------------------------------------------
# CLOCK STAGES (user, 2026-11-28: "Go with option 1"). Replaces the per-day Shootout end in the pill: no per-day end marks
# a regime boundary (explore_stage2; explore_shootout_redef confirmation FAIL). The stages come from each ticker's
# CLOCK-TIME curve (freeze_stage_clock.py -> stage_clock_frozen.json, discovery months):
#   SHOOTOUT -> SETTLING -> MIDDAY -> CLIFF -> LAST 30, with this 15-minute window's typical tape-vs-priced pace, ATM
#   theta per 15 min and the median cost of a 15-minute stall.
# TODAY'S HEAT = today's bounce-corrected 1-minute realized since 09:31 / what a typical session's pace (the curve x the
# ATM IV's flat rate) would have produced by now; 1.0 = typical. HOT / CALM = above / below the discovery terciles at the
# last 15-minute checkpoint (from 09:45). Descriptive; heat at 10:00 ranks the rest of the day's pace (Spearman SPY ~0.35,
# QQQ / IWM ~0.6 on discovery -- volatility clusters), it says nothing about direction.
STAGE_FROZEN = os.path.join(HERE, "stage_clock_frozen.json")
STAGES = (("shootout", "SHOOTOUT"), ("settling", "SETTLING"), ("midday", "MIDDAY"), ("cliff", "CLIFF"))


def load_stage():
    try:
        return json.load(open(STAGE_FROZEN))
    except (OSError, ValueError):
        return None


def heat_of(bars, ivd, norm, M):
    """today's corrected realized 09:31 .. M over the typical pace's expectation; None with < 10 usable minutes."""
    if bars is None:
        return None
    m = bars[:, 0].astype(int)
    cl = {int(a): float(b) for a, b in zip(m, bars[:, 4])}
    c, iv, last_c, last_iv = [], [], None, None
    for mm in range(M0, M + 1):
        last_c = cl.get(mm, last_c)
        last_iv = ivd.get(mm, last_iv)
        c.append(last_c)
        iv.append(last_iv)
    if c[0] is None:
        return None
    num = den = 0.0
    used = 0
    r_prev = None
    for i in range(1, len(c)):
        if c[i] is None or c[i - 1] is None:
            r_prev = None
            continue
        r = math.log(c[i] / c[i - 1])
        t = r * r + (2 * r * r_prev if r_prev is not None else 0.0)
        r_prev = r
        nv = norm[i] if i < len(norm) else None
        if iv[i - 1] is None or nv is None:
            continue
        num += t
        den += iv[i - 1] ** 2 / 1440 * nv
        used += 1
    return num / den if used >= 10 and den > 0 else None


def stage_state(tk, bars, quotes, M, F):
    """the clock-stage pill for ticker tk at the last closed minute M (09:30 .. 15:59), or None."""
    T = (F or {}).get("tickers", {}).get(tk)
    if not T or M < M0 or M > 959:
        return None
    hm = lambda x: f"{x // 60}:{x % 60:02d}"                     # noqa: E731
    b = T["bounds"]
    edges = [(k, lab, b[k]) for k, lab in STAGES] + [("last30", "LAST 30", 960)]
    key, lab, until = next(((k, l_, u) for k, l_, u in edges if M < u), edges[-1])
    ws = M0 + 15 * ((M - M0) // 15)
    win = next((w for w in T["windows"] if w["ws"] == ws), None)
    heat = tag = tag_at = None
    if M >= 580:
        heat = heat_of(bars, iv_by_minute(bars, quotes), T["norm"], M)
    cks = [c for c in F["checks"] if c <= M]
    if heat is not None and cks:
        lo, hi = T["heat_terciles"][str(cks[-1])]
        tag = "HOT" if heat > hi else "CALM" if heat < lo else "NORMAL"
        tag_at = hm(cks[-1])
    return dict(stage=key, label=lab, until=hm(until) if until < 960 else "16:00",
                bounds={k: hm(v) for k, v in b.items()},
                window=dict(at=hm(ws), **{k: win[k] for k in ("vr", "theta_pct", "stall_pct")}) if win else None,
                heat=None if heat is None else round(heat, 2), tag=tag, tag_at=tag_at,
                persistence=T.get("persistence"))

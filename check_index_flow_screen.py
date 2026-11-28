"""
check_index_flow_screen.py -- INDEX 0DTE FLOW AT THRU BREACHES: an IC screen beyond everything already tested (user,
2026-11-28: "Are we able to perform the same screen, with everything already tested as controls, with the SPXW?" ->
"Yes on both [SPXW for all three tickers; NDX / RUT for QQQ / IWM] ... Write and lock").
PRE-REGISTERED 2026-11-28, committed before any input below was computed for any event.

QUESTION. THRUSTRIKE's screen (check_breach_ic, 28 inputs -> breach_model_frozen.json) used each ticker's OWN 0DTE
chain; index 0DTE flow (SPXW / NDXP / RUTW) was never an input. explore_sp_alignment (11-28, descriptive) found SPX 0DTE
flow tracks SPY's price more closely than SPY's 0DTE flow (same side 90% vs 86% of minutes) and breaks with price less
often. Does index 0DTE flow at a confirmed breach say anything about how it turns out, on its own and BEYOND the frozen
score and all 28 inputs already screened? A screen only: a pass earns a frozen forward read, never a deployment.

EVENTS (unchanged, nothing re-detected): _breach_cache/events -- confirmed $1-strike breaches, SPY / QQQ / IWM,
t_in 09:45-15:30 (seconds after ET midnight), side +1 up / -1 down, with the 28 inputs already stored.
  TARGET Y (as registered in check_breach_ic): +1 next strike before falling back through K by $0.10, -1 the reverse,
  0 neither in 15 min.
  SAMPLE every session in the event cache that also has the index family's 0DTE in lake/silver/option-contracts-1m:
  2024-08-20 .. 2026-11-13 (552 cached sessions; days without the option lake drop out). HALVES = the first / second
  half of the sessions in date order.
  STATUS: these sessions were check_breach_ic's discovery + holdout + fresh and the futures screen's sample; their
  outcomes and the 28 inputs are known. No index-flow input has ever been computed on them -- the index side is clean.
  Nothing already frozen is refit.

INPUTS (minute bars only when CLOSED: minute m usable iff (m + 1) x 60 <= t_in; the last closed minute mk =
floor(t_in / 60) - 1; "signed" = x side, so + means "with the breach"; 0DTE = expiry == the session date)
  delta flow D(m)   = sum over the family's 0DTE contracts of (ask_volume - bid_volume) x delta_close x 100
  premium flow P(m) = sum over 0DTE calls of (ask_volume - bid_volume) x price x 100 minus the same over puts
                      (price = the bar's vwap, its close when vwap is missing)
  MARKET-WIDE (SPXW, every event):
    x_sd5     signed sum of SPXW D over the last 5 closed minutes
    x_sd15    the same over 15 minutes
    x_sprem15 signed sum of SPXW P over the last 15 closed minutes
    x_agree5  +1 if x_sd5 > 0 and the stored f_delta5 > 0 (both with the breach), -1 if both < 0, else 0
  STRIKE-EQUIVALENT (SPY events only):
    x_sk5     signed sum over the last 5 closed minutes of SPXW (ask - bid volume) x delta x 100 at K* (call and put),
              K* = K x (SPXW underlying_close / SPY close at minute mk), rounded to the nearest 5
  OWN INDEX (QQQ -> NDXP, IWM -> RUTW; QQQ + IWM events only -- SPY's own index is SPXW, covered above):
    i_sd5, i_sd15, i_sprem15, i_agree5   the same definitions on the own-index family (i_agree5 with f_delta5)
  9 tests: x_sd5, x_sd15, x_sprem15, x_agree5 (all events); x_sk5 (SPY); i_sd5, i_sd15, i_sprem15, i_agree5 (QQQ+IWM).
  An input that cannot be computed for an event (no 0DTE bars in the window) leaves that event out of that test.

STATISTICS (pooled across the tickers in each test)
  S1 IC       Spearman(input, Y). p from a day-block bootstrap (2,000 resamples of sessions, two-sided).
  S2 BEYOND   partial Spearman(input, Y | CONTROLS), CONTROLS = the frozen breach score (check_breach_forward.score)
              AND all 28 stored inputs: ranks of input, Y and each control (missing control values at the median
              rank), input and Y each residualised on the controls by least squares, correlation of the residuals.
              Ranks are taken once on the test's sample; the bootstrap resamples sessions. 95% CI reported.
  S3 HALVES   the S1 sign in each half.
  Also reported, not scored: Spearman(input, frozen score), the within-day IC (input and Y minus their session means),
  Y by input quintile.
MACHINERY (before the verdict; a failure stops the run):
  M1 a planted input (Y + noise, IC ~0.10) must reach IC >= 0.05 with bootstrap p < 0.01 on all events;
  M2 the same planted input shuffled across ALL events must give |IC| < 0.03 (the 11-19 lesson: never within session);
  M3 knowability: the latest minute any input reads satisfies (m + 1) x 60 <= t_in for every event;
  M4 delta signs: in every family, the median delta_close of 0DTE calls > 0 and of puts < 0 on >= 99% of sessions;
  M5 the controls work: a planted input equal to the frozen score + small noise must give |partial| < 0.03.
PASS (per test): S1 BH q < 0.10 across the 9 AND S2 95% CI excludes 0 with the same sign as S1 AND the same sign in
  both halves. Power: ~27,000 events over ~550 day-blocks -- an IC near 0.03 is detectable; a miss means "not there".
WHAT A PASS BUYS: the passing input(s) frozen (definition, sign) for a forward read on new sessions (lake refreshes after
  2026-11-13) at 60 and 125 sessions. Nothing on the viewer or the bot.

RUN LOG
  2026-11-28 scored once: 27,126 events, 547 sessions. Machinery OK (M1 planted +0.098, M2 +0.004, M3 knowable, M4
    100% delta signs, M5 score-as-input partial -0.001). PASSES: NONE. Largest beyond-controls partials +0.015
    (x_sd15, CI -0.001..+0.030) and +0.014 (x_sprem15); every beyond CI spans 0. x_agree5 IC -0.024 (q 0.000, both
    halves -) but beyond the controls -0.004 [-0.017, +0.009]: corr with the frozen score -0.44 -- the same 'flow into
    the strike = stall' the 28 inputs already carry. i_agree5 -0.016 (q 0.108), beyond -0.009. READ: index 0DTE flow
    (SPX, NDX, RUT) adds nothing detectable to THRU breaches beyond what THRUSTRIKE already uses. Nothing frozen.

Usage:  python check_index_flow_screen.py --build   (inputs per event -> _idxscreen_cache/inputs.json; no target read)
        python check_index_flow_screen.py --score   (once: writes _idxscreen_cache/RESULT.txt, refuses to run again)
"""
# =====================================================================================================================
# CODE (written 2026-11-28 AFTER the text above was committed in f33392a, to that text; the text is unchanged).
# Notes on choices the text left open, fixed before any input was computed:
#   * "no 0DTE bars in the window" = the family had no 0DTE rows at all in the window's minutes -> None.
#   * SPY close at mk for K* comes from lake ext-1m (RTH close of minute mk); SPXW underlying = the median
#     underlying_close of that minute's SPXW 0DTE rows.
#   * per-test planted / shuffled machinery runs on the "all events" sample; M4 reads every session's 0DTE rows at
#     10:00-15:00 for the three families.
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
LAKE = os.path.join(ROOT, "lake", "silver")
EVENTS = os.path.join(ROOT, "_breach_cache", "events")
CACHE = os.path.join(ROOT, "_idxscreen_cache")
FAM = {"SPY": "SPXW", "QQQ": "NDXP", "IWM": "RUTW"}
CONTROLS = ["a_speed", "a_accel", "a_tests", "a_since", "a_fresh", "s_surge", "s_kcall", "s_kput", "s_oi_k", "s_oi_next",
            "s_wall", "s_flip", "q_spread", "q_imb", "q_strad", "c_am_used", "c_path30", "c_tr30", "c_vwap", "c_range",
            "c_tod", "c_gex", "c_rvol", "c_tide", "f_prem15", "f_delta5", "f_delta15", "x_breach"]
TESTS = [("x_sd5", "all"), ("x_sd15", "all"), ("x_sprem15", "all"), ("x_agree5", "all"), ("x_sk5", "SPY"),
         ("i_sd5", "QQQ+IWM"), ("i_sd15", "QQQ+IWM"), ("i_sprem15", "QQQ+IWM"), ("i_agree5", "QQQ+IWM")]
N_BOOT, SEED = 2000, 20261128
M0, M1 = 570, 960


def mod(col):
    return pl.col(col).dt.hour().cast(pl.Int32) * 60 + pl.col(col).dt.minute().cast(pl.Int32)


def family_day(d):
    """per family: D[m], P[m], has[m] (0DTE rows present), SPXW per-strike delta flow, SPXW underlying per minute,
    and the M4 delta-sign check."""
    p = os.path.join(LAKE, "option-contracts-1m", f"date={d}", "bars.parquet")
    if not os.path.exists(p):
        return None
    y = (pl.scan_parquet(p).filter(pl.col("underlying_symbol").is_in(list(FAM.values())) & (pl.col("expiry") == pl.lit(d).str.to_date()))
         .with_columns(mm=mod("minute_et")).filter((pl.col("mm") >= M0) & (pl.col("mm") < M1))
         .with_columns(net=(pl.col("ask_volume").fill_null(0) - pl.col("bid_volume").fill_null(0)).cast(pl.Float64),
                       px=pl.coalesce(["vwap", "close"]))
         .collect())
    out = {}
    for fam in FAM.values():
        z = y.filter(pl.col("underlying_symbol") == fam)
        n = M1 - M0
        D, P, has = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        if z.height:
            g = (z.with_columns(dfl=pl.col("net") * pl.col("delta_close").fill_null(0) * 100,
                                pfl=pl.when(pl.col("option_type") == "call").then(1).otherwise(-1) * pl.col("net") * pl.col("px").fill_null(0) * 100)
                 .group_by("mm").agg(pl.col("dfl").sum(), pl.col("pfl").sum()))
            for mm, dfl, pfl in g.iter_rows():
                D[mm - M0], P[mm - M0], has[mm - M0] = dfl, pfl, True
            w = z.filter((pl.col("mm") >= 600) & (pl.col("mm") <= 900) & pl.col("delta_close").is_not_null())
            mc = w.filter(pl.col("option_type") == "call")["delta_close"].median()
            mp = w.filter(pl.col("option_type") == "put")["delta_close"].median()
            sign_ok = (mc is not None and mc > 0) and (mp is not None and mp < 0)
        else:
            sign_ok = None
        rec = dict(D=D, P=P, has=has, sign_ok=sign_ok)
        if fam == "SPXW" and z.height:
            k = (z.with_columns(dfl=pl.col("net") * pl.col("delta_close").fill_null(0) * 100)
                 .group_by("strike", "mm").agg(pl.col("dfl").sum()))
            per = {}
            for K, mm, v in k.iter_rows():
                per.setdefault(float(K), {})[int(mm)] = v
            rec["strike"] = per
            u = z.group_by("mm").agg(pl.col("underlying_close").median())
            rec["und"] = {int(mm): v for mm, v in u.iter_rows() if v}
        out[fam] = rec
    return out


def spy_close(d):
    p = os.path.join(LAKE, "ext-1m", f"date={d}", "SPY.parquet")
    if not os.path.exists(p):
        return {}
    a = pl.read_parquet(p).filter(pl.col("market_time") == "r").with_columns(m=mod("minute"))
    return dict(zip(a["m"].to_list(), a["close"].to_list()))


def wsum(rec, mk, n, key="D"):
    lo, hi = mk - n + 1, mk
    i0, i1 = lo - M0, hi - M0
    if i0 < 0 or not rec["has"][i0:i1 + 1].any():
        return None
    return float(rec[key][i0:i1 + 1].sum())


def agree(sd5, fd5):
    if sd5 is None or fd5 is None:
        return None
    return 1 if sd5 > 0 and fd5 > 0 else -1 if sd5 < 0 and fd5 < 0 else 0


def build_day(path):
    d = os.path.basename(path)[:10]
    F = family_day(d)
    if F is None:
        return d, [], None
    sc = spy_close(d)
    rows = []
    for e in json.load(open(path)):
        side, t_in = e["side"], e["t_in"]
        mk = int(t_in // 60) - 1
        r = dict(d=d, t=e["t"], K=e["K"], side=side, t_in=t_in, mk=mk)
        S = F["SPXW"]
        sd5, sd15, sp15 = wsum(S, mk, 5), wsum(S, mk, 15), wsum(S, mk, 15, "P")
        r["x_sd5"] = None if sd5 is None else side * sd5
        r["x_sd15"] = None if sd15 is None else side * sd15
        r["x_sprem15"] = None if sp15 is None else side * sp15
        r["x_agree5"] = agree(r["x_sd5"], e.get("f_delta5"))
        r["x_sk5"] = None
        if e["t"] == "SPY" and S.get("strike") and S["und"].get(mk) and sc.get(mk):
            Ks = round(e["K"] * S["und"][mk] / sc[mk] / 5) * 5
            per = S["strike"].get(float(Ks))
            if per is not None:
                r["x_sk5"] = side * float(sum(per.get(m, 0.0) for m in range(mk - 4, mk + 1)))
                r["K_spx"] = Ks
        for k in ("i_sd5", "i_sd15", "i_sprem15", "i_agree5"):
            r[k] = None
        if e["t"] in ("QQQ", "IWM"):
            I = F[FAM[e["t"]]]
            a5, a15, p15 = wsum(I, mk, 5), wsum(I, mk, 15), wsum(I, mk, 15, "P")
            r["i_sd5"] = None if a5 is None else side * a5
            r["i_sd15"] = None if a15 is None else side * a15
            r["i_sprem15"] = None if p15 is None else side * p15
            r["i_agree5"] = agree(r["i_sd5"], e.get("f_delta5"))
        r["max_minute"] = mk
        rows.append(r)
    return d, rows, {fam: F[fam]["sign_ok"] for fam in FAM.values()}


def build():
    files = sorted(glob.glob(os.path.join(EVENTS, "*.json")))
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(build_day, files, chunksize=4))
    rows = [r for _, rs, _ in res for r in rs]
    signs = {d: s for d, _, s in res if s}
    os.makedirs(CACHE, exist_ok=True)
    json.dump({"rows": rows, "signs": signs}, open(os.path.join(CACHE, "inputs.json"), "w"))
    n = {k: sum(r[k] is not None for r in rows) for k, _ in TESTS}
    print(f"built {len(rows)} events over {len({r['d'] for r in rows})} sessions; computable per input: {n}")


# ---- statistics ------------------------------------------------------------------------------------------------------
def rankv(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spear(x, y):
    if len(x) < 10:
        return np.nan
    a, b = rankv(x), rankv(y)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else np.nan


def resid_corr(xr, yr, Z):
    """correlation of xr and yr after least-squares residualisation on Z (with intercept)."""
    A = np.c_[np.ones(len(xr)), Z]
    ex = xr - A @ np.linalg.lstsq(A, xr, rcond=None)[0]
    ey = yr - A @ np.linalg.lstsq(A, yr, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1]) if ex.std() and ey.std() else np.nan


def control_ranks(E):
    cols = []
    for k in CONTROLS + ["score"]:
        v = np.array([np.nan if e.get(k) is None else float(e[k]) for e in E])
        ok = np.isfinite(v)
        rr = np.full(len(v), np.nan)
        if ok.sum():
            rr[ok] = rankv(v[ok]) / max(ok.sum() - 1, 1)
        rr[~ok] = 0.5
        cols.append(rr)
    return np.array(cols).T


def boot(days, stat, rng):
    ud = np.unique(days)
    by = {d: np.where(days == d)[0] for d in ud}
    return np.array([stat(np.concatenate([by[d] for d in rng.choice(ud, len(ud))])) for _ in range(N_BOOT)])


def bh(ps):
    ps = np.asarray(ps); n = len(ps); o = np.argsort(ps)
    q = np.empty(n); prev = 1.0
    for k, i in enumerate(o[::-1]):
        prev = min(prev, ps[i] * n / (n - k)); q[i] = prev
    return q


def run_test(x, E, half_of, rng):
    m = np.array([v is not None for v in x])
    xs = np.array([v for v in x if v is not None], float)
    EE = [e for e, k in zip(E, m) if k]
    y = np.array([e["Y"] for e in EE], float)
    d = np.array([e["d"] for e in EE])
    sc = np.array([e["score"] for e in EE], float)
    Z = control_ranks(EE)
    xr, yr = rankv(xs), rankv(y)
    ic = spear(xs, y)
    b = boot(d, lambda i: spear(xs[i], y[i]), rng)
    p = float(min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0))))
    pc = resid_corr(xr, yr, Z)
    bp = boot(d, lambda i: resid_corr(xr[i], yr[i], Z[i]), rng)
    h = [spear(xs[np.array([half_of[v] == k for v in d])], y[np.array([half_of[v] == k for v in d])]) for k in (0, 1)]
    xw, yw = xs.copy(), y.copy()
    for dd in np.unique(d):
        i = d == dd; xw[i] -= xw[i].mean(); yw[i] -= yw[i].mean()
    qs = np.quantile(xs, [0.2, 0.4, 0.6, 0.8])
    qy = [float(np.mean(y[np.searchsorted(qs, xs) == k])) for k in range(5)]
    return dict(n=int(m.sum()), ic=ic, p=p, ci=[float(np.quantile(b, .025)), float(np.quantile(b, .975))], partial=pc,
                pci=[float(np.quantile(bp, .025)), float(np.quantile(bp, .975))], halves=h, with_score=spear(xs, sc),
                within=spear(xw, yw), y_by_q=qy)


def score():
    out = os.path.join(CACHE, "RESULT.txt")
    if os.path.exists(out):
        sys.exit(f"{out} exists -- scored once")
    import check_breach_forward as BF
    frz = json.load(open(BF.FROZEN))
    I = json.load(open(os.path.join(CACHE, "inputs.json")))
    key = lambda r: (r["d"], r["t"], r["K"], r["side"], r["t_in"])     # noqa: E731
    inp = {key(r): r for r in I["rows"]}
    E = []
    for f in sorted(glob.glob(os.path.join(EVENTS, "*.json"))):
        for e in json.load(open(f)):
            r = inp.get(key(e))
            if r is not None and e.get("Y") is not None:
                e = dict(e)
                e.update({k: r[k] for k, _ in TESTS})
                e["max_minute"] = r["max_minute"]
                e["score"] = BF.score(frz, e)
                E.append(e)
    days = sorted({e["d"] for e in E})
    half_of = {d: (0 if i < len(days) / 2 else 1) for i, d in enumerate(days)}
    rng = np.random.default_rng(SEED)
    L = [f"check_index_flow_screen RESULT ({len(E)} events, {len(days)} sessions {days[0]} .. {days[-1]})"]
    # ---- machinery
    y = np.array([e["Y"] for e in E], float)
    planted = y + rng.normal(0, np.std(y) * 9.5, len(y))
    m1 = run_test(list(planted), E, half_of, rng)
    m2 = spear(rng.permutation(planted), y)
    m3 = all((e["max_minute"] + 1) * 60 <= e["t_in"] for e in E)
    sg = [v for s in I["signs"].values() for v in s.values() if v is not None]
    m4 = float(np.mean(sg)) if sg else 0.0
    m5 = run_test(list(np.array([e["score"] for e in E]) + rng.normal(0, 1e-6, len(E))), E, half_of, rng)["partial"]
    ok = (m1["ic"] >= 0.05 and m1["p"] < 0.01) and abs(m2) < 0.03 and m3 and m4 >= 0.99 and abs(m5) < 0.03
    L.append(f"MACHINERY: M1 planted IC {m1['ic']:+.3f} p {m1['p']:.4f} | M2 shuffled {m2:+.3f} | M3 knowable {m3} | "
             f"M4 delta signs ok {m4 * 100:.1f}% of family-sessions | M5 score-as-input partial {m5:+.3f} -> {'OK' if ok else 'STOP'}")
    if not ok:
        os.makedirs(CACHE, exist_ok=True)
        open(os.path.join(CACHE, "RESULT-machinery-stop.txt"), "w").write("\n".join(L) + "\n")
        print("\n".join(L))
        sys.exit("machinery failed -- nothing scored")
    res = []
    for k, scope in TESTS:
        sel = [e for e in E if scope == "all" or (scope == "SPY" and e["t"] == "SPY") or (scope == "QQQ+IWM" and e["t"] in ("QQQ", "IWM"))]
        res.append((k, scope, run_test([e[k] for e in sel], sel, half_of, rng)))
    q = bh([t["p"] for _, _, t in res])
    L.append(f"{'input':10s} {'scope':8s} {'n':>6s} {'IC':>7s} {'95% CI':>17s} {'p':>6s} {'q':>6s} {'beyond':>7s} {'95% CI':>17s} "
             f"{'half1':>6s} {'half2':>6s} {'w/score':>7s} {'in-day':>7s}  Y by quintile  PASS")
    for (k, scope, t), qq in zip(res, q):
        ps = (qq < 0.10 and (t["pci"][0] > 0 or t["pci"][1] < 0) and np.sign(t["partial"]) == np.sign(t["ic"])
              and np.sign(t["halves"][0]) == np.sign(t["halves"][1]) == np.sign(t["ic"]))
        L.append(f"{k:10s} {scope:8s} {t['n']:6d} {t['ic']:+7.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] {t['p']:6.3f} {qq:6.3f} "
                 f"{t['partial']:+7.3f} [{t['pci'][0]:+.3f}, {t['pci'][1]:+.3f}] {t['halves'][0]:+6.3f} {t['halves'][1]:+6.3f} "
                 f"{t['with_score']:+7.3f} {t['within']:+7.3f}  {' '.join(f'{v:+.2f}' for v in t['y_by_q'])}  {'PASS' if ps else '-'}")
    os.makedirs(CACHE, exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    elif "--score" in sys.argv:
        score()
    else:
        sys.exit(__doc__)

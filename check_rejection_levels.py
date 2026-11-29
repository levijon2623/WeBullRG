"""
check_rejection_levels.py -- TRADER DALE'S "REJECTION SETUP" LEVELS ON ES (user, 2026-11-29: "POC isn't necessarily what's
used in charting ... it's volume clusters where/when price recently reversed"; Dale's article "How to Trade ES With Volume
Profile and Order Flow": strong move -> sharp reversal -> heavy volume zone at the turning point -> the level at the START
of that zone; stop behind the zone). User's settings 2026-11-29: size thresholds as proposed, ADD the second touch, NO
Fair Value Gap, no forward logging yet, and a CALENDAR WEEK for the volume clusters and the price interactions.
PRE-REGISTERED 2026-11-29: text and code committed before any touch outcome is computed on any sample.

DATA lake/silver/futures-ohlcv-1m/{ES,NQ,RTY}.parquet (Databento, continuous by volume, 2019-2026). The series is cut into
SEGMENTS at every contract change (roll); nothing below spans a roll. 30-MINUTE BARS built from the 1-minute bars inside a
segment (Dale's chart). ADR = mean 24H range (Globex session 18:00 .. 16:59) of the 5 prior sessions without a roll.
TURN (a swing LOW; highs mirrored): 30-minute bar p with
  STRONG MOVE  the highest high of the 16 bars before p minus low[p] >= 0.5 ADR, and low[p] the lowest low of p-16 .. p;
  SHARP REVERSAL  the first bar r in p+1 .. p+8 whose high - low[p] >= 0.5 ADR, with no lower low in p+1 .. r.
  The turn is KNOWN at the end of bar r (t_r). The next turn is looked for after r.
TURN VOLUME (Dale's "Big Players Radar" idea: heavy for that time of day): volume of bars p-2 .. min(p+2, r) / the mean
  volume of the same clock-time 30-minute slots over the 20 prior sessions. HEAVY >= 1.5, LIGHT < 1.0, between = neither.
VOLUME CLUSTER (the calendar-week window): the volume profile of every 1-minute bar in the 7 calendar days ending at t_r
  (each bar's volume spread evenly over its range), price bins of ADR / 100, smoothed over 3 bins. A NODE = a local peak
  (the largest smoothed volume within +-5 bins). The turn's node = the largest node within 0.15 ADR of the turn's extreme
  on the reversal side (low: low[p] .. low[p] + 0.15 ADR). ZONE = the contiguous bins around it with >= 70% of its
  smoothed volume. (Set to 70% before any outcome existed, from predictor counts only: 50% made zones 0.26 ADR wide and
  left a level on 534 of 1,569 ES turns -- the start edge often above the confirmation price; 60% 670 / 0.18; 70% 779 /
  0.12 ADR, closest to the fat band on Dale's chart.) LEVEL = the zone's START (Dale): its top edge for a low (support), its bottom edge for a high; FAR EDGE =
  the zone's other edge (his stop goes behind it). No node -> no level. The price at t_r must be beyond the level on the
  approach side, else no level.
TOUCHES (the calendar-week window): 1-minute bars from t_r + 1 minute to t_r + 7 days (within the segment).
  TOUCH 1 = the first bar reaching the level. HOLD = price moves D = 0.10 ADR back from the level (support: high >= L + D)
  before trading B = 0.02 ADR beyond the FAR EDGE (low <= F - B); both in one bar, or neither before the week ends ->
  unresolved (left out). TOUCH 2 = the first bar reaching the level AFTER touch 1 HELD (a broken level has no touch 2);
  same rule.
RANDOM WALK: 50 paths per level from the real close at t_r; every 1-minute bar of the week keeps its open->close step,
  its gap and its high / low excursions with a random direction (the real volatility clock, no direction). The same level,
  far edge and rules on every path; a path's touch 2 exists only if its own touch 1 held.
TESTS (rates pooled over levels; 95% CI and one-sided p from 2,000 resamples of CALENDAR WEEKS of t_r):
  T1  HEAVY-turn levels, touch 1: HOLD rate - the random walk's.
  T2  does the VOLUME matter: (HEAVY rate - its random walk) - (LIGHT rate - its random walk), touch 1.
  T3  HEAVY-turn levels, touch 2 (given touch 1 held): HOLD rate - the random walk's touch 2 rate.
SAMPLES  DISCOVERY = ES, t_r in ODD calendar months (read freely); HOLDOUT = ES even months, scored ONCE;
  REPLICATION = NQ and RTY, every month, scored once with the holdout.
PASS (each test): discovery > 0 AND holdout > 0 with its CI above 0 AND BH q < 0.10 over the three (holdout p).
  REPLICATED = the replication sample's CI above 0 (reported per product).
MACHINERY (discovery, before reading): M1 one random path per level scored as if real -- the MEAN over the 50 paths of
  each statistic within +-0.5 pts (bias, not the max of noisy draws; lesson of check_es_profile); M2 every input is known
  at t_r (asserted in code); M3 no window crosses a roll (segments).

DISCOVERY READ 2026-11-29 (ES odd months; M1 mean pseudo-real +0.00 / +0.04 / -0.05 OK): 422 levels (heavy 146, light
82), level 0.155 ADR from the turn, zone 0.12 ADR. HEAVY touch 1 HOLD 55.2% (n 116) vs random walk 61.2% -> T1 -6.0 pts
[-14.7, +2.9]; touch 2 47.5% (n 61) vs 61.4% -> T3 -13.8 [-26.6, -0.8]; LIGHT touch 1 69.7% (n 66) vs 65.7%, touch 2
73.3% vs 66.0% -> T2 -10.0 [-23.4, +4.0]. ALL THREE NEGATIVE: the registered direction cannot pass (discovery > 0 is
required). Heavy-volume turn levels held LESS than chance; light-volume turns held a little more.

AMENDMENT 2026-11-29 -- the REVERSED direction, registered AFTER the discovery read and BEFORE the holdout or either
replication sample is read (user: "let's register the reverse setup and run"). Same events, levels, touches, random
walk, statistics and samples; only the direction flips:
  R1  HEAVY-turn levels BREAK more than chance at touch 1:    T1 < 0.
  R2  HEAVY turns hold LESS than LIGHT turns, net of chance:  T2 < 0.
  R3  HEAVY-turn levels BREAK more than chance at touch 2:    T3 < 0.
  one-sided p = share of the 2,000 week-resamples >= 0. PASS (each) = holdout < 0 with its CI below 0 AND BH q < 0.10
  over the three AND discovery < 0 (all three were). REPLICATED = NQ / RTY CI below 0.

RESULT (holdout + replications scored once, 2026-11-29, reversed direction): ALL FAIL. ES even: T1 -6.3 [-17.3, +4.9],
T2 -5.9 [-19.4, +9.1], T3 -2.2 [-17.6, +13.5] (q 0.34-0.40). NQ: -1.4 / -4.6 / -3.6; RTY: -1.0 / -3.9 / +3.7; no CI below 0.
T2 (heavy minus light) is negative in all 4 samples (-10.0 / -5.9 / -4.6 / -3.9) but never significant. READ: Dale's
heavy-volume rejection levels hold about as often as a random walk at that distance (55-63% vs 59-65%); heavy volume
at the turn does NOT make a level stronger -- if anything slightly weaker. Spent.

    python check_rejection_levels.py --discovery     (ES odd months; may be read)
    python check_rejection_levels.py --holdout       (ES even + NQ + RTY; ONCE -> _rejection_cache/RESULT.txt)
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict, deque

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUT = os.path.join(ROOT, "_rejection_cache", "RESULT.txt")
NP, NB = 50, 2000
WEEK = 7 * 24 * 60


def load(prod):
    x = pl.read_parquet(f"lake/silver/futures-ohlcv-1m/{prod}.parquet").sort("ts_et")
    ts = x["ts_et"].dt.replace_time_zone(None).cast(pl.Int64).to_numpy() // 60_000_000_000     # ET wall-clock minutes
    return dict(t=ts, o=x["open"].to_numpy(), h=x["high"].to_numpy(), l=x["low"].to_numpy(), c=x["close"].to_numpy(),
                v=x["volume"].to_numpy().astype(float), iid=x["instrument_id"].to_numpy())


def sess_of(tmin):
    """Globex session day number of an ET wall-clock minute: 18:00 onwards belongs to the next day."""
    return (tmin + 6 * 60) // 1440


def prepare(D):
    t = D["t"]
    seg = np.r_[0, np.cumsum(D["iid"][1:] != D["iid"][:-1])]
    sday = sess_of(t)
    # ADR per session: mean 24H range of the 5 prior roll-free sessions
    rng_by, roll_s = {}, set()
    order = np.argsort(sday, kind="stable")
    bounds = np.flatnonzero(np.r_[True, np.diff(sday[order]) != 0, True])
    sess_list = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        s = int(sday[idx[0]])
        rng_by[s] = float(D["h"][idx].max() - D["l"][idx].min())
        if len(np.unique(D["iid"][idx])) > 1:
            roll_s.add(s)
        sess_list.append(s)
    adr, hist = {}, []
    for s in sess_list:
        adr[s] = float(np.mean(hist[-5:])) if len(hist) >= 5 else None
        if s not in roll_s:
            hist.append(rng_by[s])
    # 30-minute bars inside segments
    key = seg * 10 ** 9 + (t // 30)
    brk = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
    B = dict(a=brk[:-1], b=brk[1:])
    B["h"] = np.maximum.reduceat(D["h"], B["a"])
    B["l"] = np.minimum.reduceat(D["l"], B["a"])
    B["c"] = D["c"][B["b"] - 1]
    B["v"] = np.add.reduceat(D["v"], B["a"])
    B["t0"] = t[B["a"]] // 30 * 30
    B["seg"] = seg[B["a"]]
    B["slot"] = (B["t0"] % 1440) // 30
    B["sess"] = sess_of(B["t0"])
    # typical volume per clock slot: mean of the same slot in the 20 prior sessions
    q = defaultdict(lambda: deque(maxlen=20))
    typ = np.full(len(B["a"]), np.nan)
    last_s = {}
    for i in range(len(B["a"])):
        sl, s = int(B["slot"][i]), int(B["sess"][i])
        dq = q[sl]
        typ[i] = np.mean(dq) if len(dq) >= 10 else np.nan
        if last_s.get(sl) != s:
            dq.append(B["v"][i]); last_s[sl] = s
    B["typ"] = typ
    return seg, adr, B


def turns(B, adr):
    """known turns: (p, r, side) with side +1 = swing LOW (support), -1 = swing HIGH (resistance)."""
    out = []
    n = len(B["a"])
    nxt = 0
    for p in range(16, n - 1):
        if p < nxt:
            continue
        A = adr.get(int(B["sess"][p]))
        if not A:
            continue
        seg = B["seg"][p]
        if B["seg"][p - 16] != seg:
            continue
        for side in (1, -1):
            if side > 0:
                if B["l"][p] > B["l"][p - 16:p + 1].min() or B["h"][p - 16:p].max() - B["l"][p] < 0.5 * A:
                    continue
            else:
                if B["h"][p] < B["h"][p - 16:p + 1].max() or B["h"][p] - B["l"][p - 16:p].min() < 0.5 * A:
                    continue
            r = None
            for k in range(p + 1, min(p + 9, n)):
                if B["seg"][k] != seg:
                    break
                if side > 0:
                    if B["l"][k] < B["l"][p]:
                        break
                    if B["h"][k] - B["l"][p] >= 0.5 * A:
                        r = k; break
                else:
                    if B["h"][k] > B["h"][p]:
                        break
                    if B["h"][p] - B["l"][k] >= 0.5 * A:
                        r = k; break
            if r is not None:
                out.append((p, r, side, A))
                nxt = r + 1
                break
    return out


def level_for(D, seg, B, p, r, side, A):
    """the week's volume-profile node at the turn -> (level, far edge, turn RVOL) or None. Inputs end at t_r."""
    end = B["b"][r]                                                  # 1-min index just after bar r
    t_r = D["t"][end - 1]
    start = int(np.searchsorted(D["t"], t_r - WEEK + 1))
    start = max(start, int(np.searchsorted(seg, seg[end - 1])))     # the segment's first minute
    assert end - 1 < len(D["t"]) and D["t"][end - 1] <= t_r          # M2: nothing after t_r
    h, l, v = D["h"][start:end], D["l"][start:end], D["v"][start:end]
    w = A / 100
    lo0 = l.min()
    a_ = np.floor((l - lo0) / w).astype(int); b_ = np.floor((h - lo0) / w).astype(int)
    nb = int(b_.max()) + 2
    diff = np.zeros(nb + 1)
    per = v / (b_ - a_ + 1)
    np.add.at(diff, a_, per); np.add.at(diff, b_ + 1, -per)
    prof = np.cumsum(diff)[:nb]
    sm = np.convolve(prof, np.ones(3) / 3, mode="same")
    ext = B["l"][p] if side > 0 else B["h"][p]
    i_ext = int(np.floor((ext - lo0) / w))
    span = int(round(0.15 * A / w))
    cand = range(i_ext, min(nb, i_ext + span + 1)) if side > 0 else range(max(0, i_ext - span), i_ext + 1)
    peaks = [i for i in cand if sm[i] > 0 and sm[i] >= sm[max(0, i - 5):i + 6].max()]
    if not peaks:
        return None
    pk = max(peaks, key=lambda i: sm[i])
    a = b = pk
    while a > 0 and sm[a - 1] >= 0.7 * sm[pk]:
        a -= 1
    while b < nb - 1 and sm[b + 1] >= 0.7 * sm[pk]:
        b += 1
    top, bot = lo0 + (b + 1) * w, lo0 + a * w
    L, F = (top, bot) if side > 0 else (bot, top)
    close_r = D["c"][end - 1]
    if (side > 0 and close_r <= L) or (side < 0 and close_r >= L):
        return None
    j = range(max(p - 2, 0), min(p + 2, r) + 1)
    tv = sum(B["v"][k] for k in j); tt = sum(B["typ"][k] for k in j)
    rv = tv / tt if np.isfinite(tt) and tt > 0 else None
    return L, F, rv, end, t_r


def touch_outcomes(H, Lw, L, F, side, D_, B_):
    """H, Lw: (paths, n) highs / lows after t_r. -> (t1, t2) arrays: 1 hold, 0 break, -1 unresolved / no touch."""
    n_p, n = H.shape
    BIG = n + 10

    def resolve(start):
        """from per-path start index: first hold bar / first break bar at or after start."""
        col = np.arange(n)[None, :]
        okc = col >= start[:, None]
        if side > 0:
            hold = (H >= L + D_) & okc; brk = (Lw <= F - B_) & okc
        else:
            hold = (Lw <= L - D_) & okc; brk = (H >= F + B_) & okc
        hi = np.where(hold.any(1), hold.argmax(1), BIG); bi = np.where(brk.any(1), brk.argmax(1), BIG)
        res = np.where((hi == BIG) & (bi == BIG), -1, np.where(hi == bi, -1, (hi < bi).astype(int)))
        return res, hi

    touch = (Lw <= L) if side > 0 else (H >= L)
    t1 = np.where(touch.any(1), touch.argmax(1), BIG)
    r1, h1 = resolve(np.minimum(t1, n - 1))
    r1 = np.where(t1 == BIG, -1, r1)
    # touch 2: after touch 1 HELD (at its hold bar), the next bar reaching the level
    col = np.arange(n)[None, :]
    after = col > np.where(r1 == 1, h1, BIG)[:, None]
    t2 = np.where((touch & after).any(1), (touch & after).argmax(1), BIG)
    r2, _ = resolve(np.minimum(t2, n - 1))
    r2 = np.where((t2 == BIG) | (r1 != 1), -1, r2)
    return r1, r2


def null_paths(D, i0, i1, rng):
    o, h, l, c = D["o"][i0:i1], D["h"][i0:i1], D["l"][i0:i1], D["c"][i0:i1]
    prev_c = D["c"][i0 - 1]
    step = np.log(c / o); gap = np.log(o / np.r_[prev_c, c[:-1]])
    up, dn = np.log(h / np.maximum(o, c)), np.log(np.minimum(o, c) / l)
    sg = rng.choice([-1.0, 1.0], (NP, len(step))); gg = rng.choice([-1.0, 1.0], (NP, len(step)))
    lc = np.log(prev_c) + np.cumsum(gg * gap + sg * step, 1)
    lo_ = lc - sg * step
    return np.exp(np.maximum(lo_, lc) + np.where(sg > 0, up, dn)), np.exp(np.minimum(lo_, lc) - np.where(sg > 0, dn, up))


def events(prod, keep, rng):
    D = load(prod)
    seg, adr, B = prepare(D)
    ev = []
    for p, r, side, A in turns(B, adr):
        lv = level_for(D, seg, B, p, r, side, A)
        if lv is None:
            continue
        L, F, rv, end, t_r = lv
        month = int((np.datetime64(int(t_r), "m").astype("datetime64[M]").astype(int)) % 12) + 1
        if not keep(month):
            continue
        i0 = end
        i1 = min(int(np.searchsorted(D["t"], t_r + WEEK, side="right")), len(D["t"]))
        sg_end = int(np.searchsorted(seg, seg[end - 1], side="right"))
        i1 = min(i1, sg_end)                                        # M3: never past the roll
        if i1 - i0 < 60:
            continue
        H, Lw = D["h"][i0:i1][None, :], D["l"][i0:i1][None, :]
        r1, r2 = touch_outcomes(H, Lw, L, F, side, 0.10 * A, 0.02 * A)
        nh, nl = null_paths(D, i0, i1, rng)
        n1, n2 = touch_outcomes(nh, nl, L, F, side, 0.10 * A, 0.02 * A)
        week = int(t_r // (7 * 1440))
        ev.append(dict(week=week, side=side, rv=rv, real1=int(r1[0]), real2=int(r2[0]), n1=n1, n2=n2,
                       dist=abs(L - (B["l"][p] if side > 0 else B["h"][p])) / A, width=abs(L - F) / A))
    return ev


def rate(vals):
    v = [x for x in vals if x >= 0]
    return (sum(v), len(v))


def stats(E, which, idx=None):
    """T1 / T2 / T3 point estimates (pts) on events E (optionally resampled index)."""
    EE = E if idx is None else [E[i] for i in idx]
    def ex(group, t):
        g = [e for e in EE if group(e)]
        if t == 1:
            rh, rn = rate([e["real1"] for e in g]) if which < 0 else rate([int(e["n1"][which]) for e in g])
            nh, nn = rate([x for e in g for x in e["n1"]])
        else:
            rh, rn = rate([e["real2"] for e in g]) if which < 0 else rate([int(e["n2"][which]) for e in g])
            nh, nn = rate([x for e in g for x in e["n2"]])
        return (rh / rn - nh / nn) * 100 if rn and nn else np.nan
    heavy = lambda e: e["rv"] is not None and e["rv"] >= 1.5          # noqa: E731
    light = lambda e: e["rv"] is not None and e["rv"] < 1.0           # noqa: E731
    return dict(T1=ex(heavy, 1), T2=ex(heavy, 1) - ex(light, 1), T3=ex(heavy, 2))


def boot(E, rng):
    weeks = np.array([e["week"] for e in E])
    uw = np.unique(weeks)
    by = {w: np.flatnonzero(weeks == w) for w in uw}
    res = defaultdict(list)
    for _ in range(NB):
        idx = np.concatenate([by[w] for w in rng.choice(uw, len(uw))])
        for k, v in stats(E, -1, idx).items():
            res[k].append(v)
    # AMENDMENT (reversed direction): the one-sided p is the share of resamples >= 0
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5), (1 + np.sum(np.array(v) >= 0)) / (NB + 1)) for k, v in res.items()}


def describe(E, lab):
    heavy = [e for e in E if e["rv"] is not None and e["rv"] >= 1.5]
    light = [e for e in E if e["rv"] is not None and e["rv"] < 1.0]
    L = [f"{lab}: {len(E)} levels (heavy {len(heavy)}, light {len(light)}); median level distance from the turn "
         f"{np.median([e['dist'] for e in E]):.3f} ADR, zone width {np.median([e['width'] for e in E]):.3f} ADR"]
    for nm, g in (("HEAVY", heavy), ("LIGHT", light)):
        for t in (1, 2):
            rh, rn = rate([e[f"real{t}"] for e in g]); nh, nn = rate([x for e in g for x in e[f"n{t}"]])
            if rn and nn:
                L.append(f"   {nm} touch {t}: HOLD {rh / rn * 100:5.1f}% (n {rn}) vs random walk {nh / nn * 100:5.1f}%")
    return L


def bh(ps):
    ps = np.asarray(ps); n = len(ps); o = np.argsort(ps); q = np.empty(n); prev = 1.0
    for k, i in enumerate(o[::-1]):
        prev = min(prev, ps[i] * n / (n - k)); q[i] = prev
    return q


def main():
    rng = np.random.default_rng(20261129)
    if "--discovery" in sys.argv:
        E = events("ES", lambda m: m % 2 == 1, rng)
        m1 = {k: float(np.nanmean([stats(E, j)[k] for j in range(NP)])) for k in ("T1", "T2", "T3")}
        ok = all(abs(v) <= 0.5 for v in m1.values())
        L = [f"MACHINERY M1 mean pseudo-real: " + ", ".join(f"{k} {v:+.2f}" for k, v in m1.items()) + f" pts -> {'OK' if ok else 'STOP'}"]
        if ok:
            L += describe(E, "ES DISCOVERY (odd months)")
            s, b = stats(E, -1), boot(E, rng)
            for k in ("T1", "T2", "T3"):
                L.append(f"   {k} {s[k]:+.1f} pts [{b[k][0]:+.1f}, {b[k][1]:+.1f}] p {b[k][2]:.3f}")
        print("\n".join(L))
    elif "--holdout" in sys.argv:
        if os.path.exists(OUT):
            sys.exit(f"{OUT} exists -- scored once")
        L = []
        res = {}
        for prod, keep, lab in (("ES", lambda m: m % 2 == 0, "ES HOLDOUT (even months)"), ("NQ", lambda m: True, "NQ REPLICATION"),
                                ("RTY", lambda m: True, "RTY REPLICATION")):
            E = events(prod, keep, rng)
            L += describe(E, lab)
            s, b = stats(E, -1), boot(E, rng)
            res[prod] = (s, b)
            for k in ("T1", "T2", "T3"):
                L.append(f"   {k} {s[k]:+.1f} pts [{b[k][0]:+.1f}, {b[k][1]:+.1f}] p {b[k][2]:.3f}")
        s, b = res["ES"]
        q = bh([b[k][2] for k in ("T1", "T2", "T3")])
        for k, qq in zip(("T1", "T2", "T3"), q):                    # AMENDMENT: the reversed direction (< 0)
            reps = sum(res[p][1][k][1] < 0 for p in ("NQ", "RTY"))
            L.append(f"VERDICT R{k[1]} (reversed {k}): holdout {s[k]:+.1f} [{b[k][0]:+.1f}, {b[k][1]:+.1f}] q {qq:.3f} -> "
                     f"{'PASS' if s[k] < 0 and b[k][1] < 0 and qq < 0.10 else 'FAIL'}; replicated (CI below 0) on {reps} of 2")
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        open(OUT, "w").write("\n".join(L) + "\n")
        print("\n".join(L))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()

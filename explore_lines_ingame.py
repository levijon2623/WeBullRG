"""
explore_lines_ingame.py -- Stage 2 step 4: spreads and totals DURING the game (user, 2026-12-07). LOCAL ONLY - never
push Polymarket work. ODD MONTHS ONLY (UTC month of the start, games before 2026-12-07); the even months
(lines_trades_even.jsonl, collected 12-07) are the holdout and are not read here.

DATA   lines_trades_odd.jsonl (every trade -48 h..+6 h of every listed rung of a study game), trades_all.jsonl
       (moneyline trades), context_{lg}.jsonl (plays: wallclock, period / clock or inning / outs, score), the step-3
       pregame main lines (explore_lines_calibration.build: rung nearest 0.50 from pregame trades).
PRICES every trade turned to the side in question (price if that outcome, else 1 - price).

A. REPRICING AFTER A SCORE (football, hockey, baseball; basketball scores too often to isolate)
   Isolated score changes (no other score in the 120 s BEFORE; nothing about the future). T = ESPN play wallclock (MLB: Stats API
   play end). Per market (moneyline / main spread / alt spread / main total / alt total): pre = last trade
   T - 600..T - 3 s; post = VWAP of trades T + 240..T + 600 s; each trade T - 3..T + 120 s in the side the score
   helped. catch = (trade - pre) / (post - pre) (moves >= 2 pts); mark = post - trade (c, a taker buying the helped
   side at that print, marked 4-10 min later); settle = win - trade. Taker cost on top: 0.5c + 0.0695 p (1 - p).
   "taker bought" = side BUY of the helped outcome or SELL of the other (data-api side = taker side, assumed).

B. EMPIRICAL FAIR VALUE (all six leagues)
   State at time t: elapsed fraction f of regulation (clock periods; MLB outs / 54), current total, favorite margin.
   Remaining total  = L0 x (1 - f) x c_b + e      (L0 = pregame main total, c_b fitted per sport x 10%-bucket of f)
   Remaining margin = S0 x (1 - f) x d_b + e      (S0 = pregame main spread in favorite-margin terms)
   e = empirical residuals of other games in the same sport x bucket. Fitted OUT-OF-FOLD: 5 folds by day; each game
   is priced only with residuals from the other folds. Overtime / extra innings skipped.
   Market = rung trades in-game, thinned to the last trade per rung per 2 min, 0.03..0.97. gap = model - market.
   Readouts: Brier (market vs model); buy the side the model prefers by gap bucket: settle (win - price),
   and the same side at the rung's price 60 s / 5 min LATER (a later entry: if the edge is reaction lag it dies).

RESULT (odd months, 2026-12-07; 1,804 games with play-by-play matching the moneyline result)
  A (backward isolation). Prints in the first 15 s after a score carry 20-55% of the 4-10 min move (moneyline:
    football 0.22, baseball 0.24, hockey 0.55). HOCKEY spreads / totals lag the moneyline: 15-30 s after a goal
    the ML has 81% of its move, the main puck line 43%. Buying the helped side at the print, marked 4-10 min later:
      hockey main spread 15-30 s +10.1c [+6.1, +14.3], 30-60 s +6.2 [+2.3, +9.4], 60-120 s +2.5 [+0.1, +5.4]
      hockey main total  15-30 s +6.9 [+4.3, +9.6],   30-60 s +7.1 [+4.2, +9.9], 60-120 s +4.1 [+1.6, +6.3]
      (taker cost ~1.7c; settle same sign, wide). Baseball / football rungs: +1..+4c in places, ~0 after the taker.
    Capacity is tiny: hockey main spread / total trade ~$150-185 per goal in the 15-120 s window (median print $7).
  B. Market beats the model on Brier everywhere except HOCKEY SPREADS (model 0.1560 vs market 0.1627; basketball
    spreads tie). Buying the model's side at gap >= 10: hockey spreads e0 +9.8 / +18.4c, but e60 +6.0 / +9.1 and
    e300 +5.2 / +3.7 (CIs include 0) -> mostly reaction lag, as with ESPN. Basketball gap >= 15 e0 +9.6..+12.3,
    e300 +4..+6 (CI includes 0). Football: model worse, no edge. Baseball ~0.
  A first Part A also required no score in the NEXT 480 s (future information) -- replaced.

    python -X utf8 explore_lines_ingame.py
"""
from __future__ import annotations

import json
import zlib
from collections import defaultdict

import numpy as np
import pandas as pd

from explore_lines_calibration import build as build_cal, boot
from explore_probability_expansion import CACHE, FEE_RATE, HALF_SPREAD
from pe_features import load as load_ctx

SPORT = {"MLB": "baseball", "NHL": "hockey", "NBA": "basketball", "WNBA": "basketball", "NFL": "football", "CFB": "football"}
GAME = {"NBA": ("down", 4, 12), "WNBA": ("down", 4, 10), "NFL": ("down", 4, 15), "CFB": ("down", 4, 15),
        "NHL": ("up", 3, 20)}
NB = 10


def taker(p):
    return 100 * (HALF_SPREAD + FEE_RATE * p * (1 - p))


def clock_min(s):
    s = str(s)
    if ":" in s:
        m, sec = s.split(":")
        return int(m) + float(sec) / 60
    return float(s) / 60


def timeline(c):
    """np arrays ts, f (elapsed fraction of regulation; > 1 = overtime), away, home -- one row per play."""
    cols, lg = c["cols"], c["league"]
    ia, ih = cols.index("away"), cols.index("home")
    out = []
    if lg == "MLB":
        it, ii, itop, io = cols.index("end"), cols.index("inning"), cols.index("top"), cols.index("outs")
        for p in c["plays"]:
            if None in (p[ia], p[ih], p[it], p[ii]):
                continue
            outs = (p[ii] - 1) * 6 + (0 if p[itop] else 3) + (p[io] or 0)
            out.append((p[it], min(outs / 54, 1.0) if p[ii] <= 9 else 1.5, p[ia], p[ih]))
    else:
        kind, nper, plen = GAME[lg]
        iw, ip, ic = cols.index("wallclock"), cols.index("period"), cols.index("clock")
        for p in c["plays"]:
            if None in (p[ia], p[ih], p[iw], p[ip]):
                continue
            try:
                cm = clock_min(p[ic])
            except ValueError:
                continue
            within = min(max(plen - cm if kind == "down" else cm, 0), plen)
            f = ((p[ip] - 1) * plen + within) / (nper * plen) if p[ip] <= nper else 1.5
            out.append((p[iw], f, p[ia], p[ih]))
    out.sort(key=lambda x: x[0])
    if len(out) < 10:
        return None
    a = np.array(out, dtype=float)
    # clock noise: keep f non-decreasing within regulation
    a[:, 1] = np.maximum.accumulate(a[:, 1])
    return a


def load_games():
    """Odd-month study games with a context timeline, pregame main spread / total, the favorite and the final score."""
    D = build_cal("odd")
    _, ctx = load_ctx()
    mains = D[D.dist == 0]
    k_main = {(r.ml_id, r.typ): r.k for r in mains.itertuples()}
    main_id = {(r.ml_id, r.typ): r.id for r in mains.itertuples()}
    ml_fav = D.groupby("ml_id").first()
    G = {}
    for gid, r in ml_fav.iterrows():
        c = ctx.get(gid)
        if c is None:
            continue
        tl = timeline(c)
        if tl is None:
            continue
        G[gid] = dict(league=r.league, sport=SPORT[r.league], day=r.day, tl=tl, home_oi=c["home_oi"],
                      L0=k_main.get((gid, "totals")), S0=k_main.get((gid, "spreads")),
                      main_t=main_id.get((gid, "totals")), main_s=main_id.get((gid, "spreads")))
    return D, G


def fav_info(G, D):
    """favorite = higher moneyline price at the start (same as step 3); fav_home flag + final checks."""
    fav_oi = {}
    from explore_lines_calibration import load_ml
    ml = load_ml("odd")
    for gid, g in G.items():
        m = ml.get(gid)
        if m is None:
            continue
        fo = int(np.argmax(m["q"]))
        g["fav_oi"], g["outcomes"], g["ml_won"] = fo, m["outcomes"], m["won"]
        g["fav_home"] = fo == g["home_oi"]
        a, h = g["tl"][-1, 2], g["tl"][-1, 3]
        g["final_total"] = a + h
        g["final_fm"] = (h - a) if g["fav_home"] else (a - h)
        # the timeline's final must agree with the moneyline's resolution (else drop: truncated play-by-play)
        g["ok"] = (g["final_fm"] > 0) == (m["won"][fo] == 1.0)
    return {k: v for k, v in G.items() if v.get("ok")}


def state(g, t):
    tl = g["tl"]
    i = np.searchsorted(tl[:, 0], t, side="right") - 1
    if i < 0:
        return 0.0, 0.0, 0.0
    f, a, h = tl[i, 1], tl[i, 2], tl[i, 3]
    return f, a + h, (h - a) if g["fav_home"] else (a - h)


# ---------------------------------------------------------------- A. repricing after a score
def score_changes(g):
    tl = g["tl"]
    out, last = [], (0.0, 0.0)
    for ts, f, a, h in tl:
        if (a, h) != last:
            out.append((ts, f, h > last[1], a + h - sum(last)))
            last = (a, h)
    return out


def part_a(G, LT, MLT):
    rows = []
    for gid, g in G.items():
        if g["sport"] == "basketball":
            continue
        ev = score_changes(g)
        tss = np.array([e[0] for e in ev])
        home_name = g["outcomes"][g["home_oi"]]
        markets = [("moneyline", None, MLT.get(gid))]
        for r in LT.get(gid, []):
            cls = ("main " if r["id"] in (g["main_s"], g["main_t"]) else "alt ") + ("spread" if r["typ"] == "spreads" else "total")
            markets.append((cls, r, r["trades"]))
        for ts, f, home_scored, pts in ev:
            if f >= 1.0 or f <= 0.0:
                continue
            # isolation looks BACKWARD only: no score in the 120 s before. (A first version also required no score in
            # the next 480 s -- future information: it drags the Over down and lifts the leader -> biased marks.)
            if ((tss > ts - 120) & (tss < ts)).any():
                continue
            scorer = home_name if home_scored else g["outcomes"][1 - g["home_oi"]]
            for cls, r, trades in markets:
                if not trades:
                    continue
                if cls == "moneyline":
                    helped = g["outcomes"].index(scorer)
                    y = g["ml_won"][helped]
                elif r["typ"] == "totals":
                    helped, y = 0, r["y0"]
                else:
                    helped = 0 if r["team"] == scorer else 1
                    y = r["y0"] if helped == 0 else 1 - r["y0"]
                T = np.array([t[0] for t in trades])
                lo, hi = np.searchsorted(T, ts - 600), np.searchsorted(T, ts + 600, side="right")
                win = trades[lo:hi]
                pre = [t for t in win if t[0] <= ts - 3]
                post = [t for t in win if t[0] >= ts + 240]
                if not pre or not post:
                    continue
                hp = lambda t: t[1] if t[4] == helped else 1 - t[1]
                p_pre = hp(pre[-1])
                p_post = sum(hp(t) * t[2] for t in post) / sum(t[2] for t in post)
                for t in win:
                    d = t[0] - ts
                    if -3 < d <= 120:
                        p = hp(t)
                        bought = (t[3] == "BUY") == (t[4] == helped)
                        rows.append(dict(gid=gid, day=g["day"], sport=g["sport"], cls=cls, ev=ts, d=d, p=p,
                                         pre=p_pre, post=p_post, move=100 * (p_post - p_pre), y=y, bought=bought,
                                         usd=t[1] * t[2]))
    A = pd.DataFrame(rows)
    if A.empty:
        print("A: no rows"); return A
    A["catch"] = np.where((A.post - A.pre).abs() >= 0.02, (A.p - A.pre) / (A.post - A.pre), np.nan)
    A["mark"] = 100 * (A.post - A.p)
    A["settle"] = 100 * (A.y - A.p)
    A["tk"] = taker(A.p)
    A["db"] = pd.cut(A.d, [-3, 15, 30, 60, 120], labels=["0-15s", "15-30s", "30-60s", "60-120s"])
    ev_ = A.drop_duplicates(["gid", "ev", "cls"])
    print("\n===== A. REPRICING AFTER AN ISOLATED SCORE (football / hockey / baseball, odd months)")
    print("  per event x market: move = post (4-10 min VWAP) - last pre-score trade, helped side (pts)")
    print(ev_.groupby(["sport", "cls"]).agg(events=("move", "size"), move_med=("move", "median"),
                                            move_mean=("move", "mean")).round(2).to_string())
    print("\n  trades after the score, by delay (catch = share of the 4-10 min move already in the print; mark / settle "
          "= c per share buying the helped side at the print, before the taker cost tk)")
    for sp in ("football", "hockey", "baseball"):
        X = A[A.sport == sp]
        if X.empty:
            continue
        out = []
        for (cls, db), v in X.groupby(["cls", "db"], observed=True):
            lo, hi = boot(v, "mark")
            out.append(dict(cls=cls, delay=db, trades=len(v), events=v.ev.nunique(), catch=v.catch.median(),
                            mark=v.mark.mean(), lo=lo, hi=hi, settle=v.settle.mean(), tk=v.tk.mean(),
                            bought_share=v.bought.mean()))
        print(f"\n  -- {sp}")
        print(pd.DataFrame(out).round(3).to_string(index=False))
        B = X[X.bought]
        out = []
        for (cls, db), v in B.groupby(["cls", "db"], observed=True):
            lo, hi = boot(v, "settle")
            out.append(dict(cls=cls, delay=db, trades=len(v), mark=v.mark.mean(), settle=v.settle.mean(), lo=lo, hi=hi,
                            net_settle=(v.settle - v.tk).mean()))
        print(f"  -- {sp}: only trades where the taker BOUGHT the helped side (the fills a fast bot would get)")
        print(pd.DataFrame(out).round(3).to_string(index=False))
    return A


# ---------------------------------------------------------------- B. empirical fair value
def fit_samples(G):
    """One state per game per 5% of regulation -> rows for fitting remaining total / margin."""
    rows = []
    for gid, g in G.items():
        tl = g["tl"]
        for k in range(20):
            gf = k / 20
            i = np.searchsorted(tl[:, 1], gf, side="right") - 1
            if i < 0:
                i = 0
            f, a, h = tl[i, 1], tl[i, 2], tl[i, 3]
            if f >= 1.0:
                continue
            fm = (h - a) if g["fav_home"] else (a - h)
            rows.append(dict(gid=gid, sport=g["sport"], fold=zlib.crc32(str(g["day"]).encode()) % 5, b=min(int(f * NB), NB - 1),
                             frem=1 - f, rem_t=g["final_total"] - (a + h), rem_m=g["final_fm"] - fm, L0=g["L0"], S0=g["S0"]))
    return pd.DataFrame(rows)


def fit_models(F):
    """per (sport, bucket, held-out fold): scale c / d and sorted residuals from the OTHER folds."""
    M = {}
    for (sp, b), v in F.groupby(["sport", "b"]):
        for fold in range(5):
            tr = v[v.fold != fold]
            t = tr.dropna(subset=["L0"])
            s = tr.dropna(subset=["S0"])
            m = {}
            if len(t) >= 30:
                x = t.L0 * t.frem
                c = (t.rem_t * x).sum() / (x * x).sum()
                m["t"] = (c, np.sort((t.rem_t - c * x).values))
            if len(s) >= 30:
                x = s.S0 * s.frem
                d = (s.rem_m * x).sum() / max((x * x).sum(), 1e-9)
                m["m"] = (d, np.sort((s.rem_m - d * x).values))
            M[(sp, b, fold)] = m
    return M


def p_over(res, thr):
    """P(residual > thr) from a sorted residual array."""
    return 1 - np.searchsorted(res, thr, side="right") / len(res)


def part_b(G, LT):
    F = fit_samples(G)
    M = fit_models(F)
    print(f"\n===== B. EMPIRICAL FAIR VALUE (odd months, out-of-fold by day): fit states {len(F)} from {F.gid.nunique()} games")
    rows = []
    for gid, g in G.items():
        fold = zlib.crc32(str(g["day"]).encode()) % 5
        for r in LT.get(gid, []):
            if r["typ"] == "totals" and g["L0"] is None or r["typ"] == "spreads" and g["S0"] is None:
                continue
            tr = r["trades"]
            T = np.array([t[0] for t in tr])
            last_bucket = {}
            for j, t in enumerate(tr):
                if t[0] <= g["tl"][0, 0]:
                    continue
                last_bucket[int(t[0] // 120)] = j
            for j in last_bucket.values():
                t = tr[j]
                p = t[1] if t[4] == 0 else 1 - t[1]
                if not 0.03 <= p <= 0.97:
                    continue
                f, tot, fm = state(g, t[0])
                if f >= 1.0 or f <= 0.0:
                    continue
                m = M.get((g["sport"], min(int(f * NB), NB - 1), fold), {})
                if r["typ"] == "totals":
                    if "t" not in m:
                        continue
                    c, res = m["t"]
                    q = p_over(res, r["k"] - tot - c * g["L0"] * (1 - f))
                else:
                    if "m" not in m:
                        continue
                    d, res = m["m"]
                    # outcome 0 = Team (-X): favorite -> P(fm > X); underdog -> P(fm < -X) = 1 - P(fm > -X)
                    if r["team_is_fav"]:
                        q = p_over(res, r["x"] - fm - d * g["S0"] * (1 - f))
                    else:
                        q = 1 - p_over(res, -r["x"] - fm - d * g["S0"] * (1 - f))
                later = []
                for lag in (60, 300):
                    jj = np.searchsorted(T, t[0] + lag, side="right") - 1
                    tt = tr[jj]
                    later.append((tt[1] if tt[4] == 0 else 1 - tt[1]) if tt[0] > t[0] else np.nan)
                # seconds since the last score change
                tl = g["tl"]
                i = np.searchsorted(tl[:, 0], t[0], side="right") - 1
                tot_now = tl[i, 2] + tl[i, 3]
                k_ = i
                while k_ > 0 and tl[k_ - 1, 2] + tl[k_ - 1, 3] == tot_now and (tl[k_ - 1, 2], tl[k_ - 1, 3]) == (tl[i, 2], tl[i, 3]):
                    k_ -= 1
                since = t[0] - tl[k_, 0] if k_ > 0 else np.nan
                rows.append(dict(gid=gid, day=g["day"], sport=g["sport"], league=g["league"], typ=r["typ"], f=f, p=p,
                                 q=q, y=r["y0"], p60=later[0], p300=later[1], since=since))
    B = pd.DataFrame(rows)
    B["gap"] = (B.q - B.p) * 100
    B["side_up"] = B.gap > 0
    B["px"] = np.where(B.side_up, B.p, 1 - B.p)
    B["yy"] = np.where(B.side_up, B.y, 1 - B.y)
    B["px60"] = np.where(B.side_up, B.p60, 1 - B.p60)
    B["px300"] = np.where(B.side_up, B.p300, 1 - B.p300)
    B["e0"] = 100 * (B.yy - B.px)
    B["e60"] = 100 * (B.yy - B.px60)
    B["e300"] = 100 * (B.yy - B.px300)
    B["tk"] = taker(B.px)
    B["gapb"] = pd.cut(B.gap.abs(), [0, 3, 6, 10, 15, 100], labels=["<3", "3-6", "6-10", "10-15", ">=15"], include_lowest=True)
    print(f"  market prints {len(B)} ({B.gid.nunique()} games): " + ", ".join(f"{k} {n}" for k, n in B.groupby(["sport", "typ"]).size().items()))
    print("\n  Brier (lower = better)   market vs model, by sport x type:")
    br = B.groupby(["sport", "typ"]).apply(lambda v: pd.Series(dict(n=len(v), market=((v.p - v.y) ** 2).mean(),
                                                                    model=((v.q - v.y) ** 2).mean(),
                                                                    abs_gap=v.gap.abs().median())), include_groups=False)
    print(br.round(4).to_string())
    print("\n  buy the side the MODEL prefers (c / share): e0 at the print, e60 / e300 at the price 1 / 5 min later; tk = taker cost")
    for (sp, typ), X in B.groupby(["sport", "typ"]):
        out = []
        for gb, v in X.groupby("gapb", observed=True):
            lo, hi = boot(v, "e0")
            lo3, hi3 = boot(v.dropna(subset=["e300"]), "e300")
            out.append(dict(gap=gb, n=len(v), games=v.gid.nunique(), e0=v.e0.mean(), lo=lo, hi=hi, e60=v.e60.mean(),
                            e300=v.e300.mean(), lo300=lo3, hi300=hi3, tk=v.tk.mean()))
        print(f"  -- {sp} {typ}")
        print(pd.DataFrame(out).round(2).to_string(index=False))
    W = B[B.gap.abs() >= 10]
    if len(W):
        print("\n  gap >= 10: by phase (elapsed share of regulation) and by seconds since the last score")
        W = W.assign(ph=pd.cut(W.f, [0, 0.25, 0.5, 0.75, 1.0]), sc=pd.cut(W.since, [-1, 60, 180, 600, 1e6], labels=["<1m", "1-3m", "3-10m", ">10m"]))
        print(W.groupby(["sport", "ph"], observed=True).agg(n=("e0", "size"), e0=("e0", "mean"), e300=("e300", "mean")).round(2).to_string())
        print(W.groupby(["sport", "sc"], observed=True).agg(n=("e0", "size"), e0=("e0", "mean"), e300=("e300", "mean")).round(2).to_string())
    return B


def main():
    D, G = load_games()
    G = fav_info(G, D)
    print(f"ODD months: {len(G)} study games with a play-by-play timeline that matches the moneyline result; "
          + ", ".join(f"{k} {n}" for k, n in pd.Series([g['league'] for g in G.values()]).value_counts().items()))
    # rung trades (every rung, any volume) + moneyline trades, for the games in G
    from explore_lines_calibration import SPREAD_RE
    import re
    LT = defaultdict(list)
    for line in open(f"{CACHE}/lines_trades_odd.jsonl"):
        r = json.loads(line)
        g = G.get(r["ml_id"])
        if g is None or not r["trades"]:
            continue
        won = [float(x) for x in json.loads(r["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        row = dict(id=r["id"], typ=r["sportsMarketType"], y0=won[0], trades=sorted(map(tuple, r["trades"])))
        if row["typ"] == "spreads":
            m = SPREAD_RE.match(r["question"])
            if not m or m.group(1) not in g["outcomes"]:
                continue
            row.update(team=m.group(1), x=abs(float(m.group(2))), team_is_fav=g["outcomes"].index(m.group(1)) == g["fav_oi"])
        else:
            mm = re.search(r"(\d+(?:\.\d+)?)\s*$", r["question"])
            k = r["line"] if r["line"] is not None else (float(mm.group(1)) if mm else None)
            if k is None or json.loads(r["outcomes"])[0] != "Over":
                continue
            row["k"] = float(k)
        LT[r["ml_id"]].append(row)
    MLT = {}
    for line in open(f"{CACHE}/trades_all.jsonl"):
        r = json.loads(line)
        if r["id"] in G:
            MLT[r["id"]] = sorted(map(tuple, r["trades"]))
    print(f"  rungs with trades: {sum(len(v) for v in LT.values())}; moneyline trade series: {len(MLT)}")
    A = part_a(G, LT, MLT)
    B = part_b(G, LT)
    A.to_pickle(f"{CACHE}/lines_ingame_A_odd.pkl")
    B.to_pickle(f"{CACHE}/lines_ingame_B_odd.pkl")


if __name__ == "__main__":
    main()

"""
explore_lines_mltrigger.py -- step 4 refinement (user, 2026-12-07): the hockey post-goal rung lag with a trigger you can
see live -- the MONEYLINE JUMP on Polymarket itself, no ESPN / goal feed. LOCAL ONLY. ODD MONTHS ONLY.

TRIGGER  on each moneyline trade, the price of one team (trade turned to that outcome) vs the median of that team's
         trades 90..30 s earlier (>= 3 trades): up by >= J pts (J = 7 / 10) -> trigger at that trade, team = jumped
         team. Cooldown 300 s per game after a trigger. In-game only (after the first play, before the last).
CHECK    share of triggers within -30..+90 s of an ESPN score change (how often it is a real goal / run / score).
RUNGS    main puck line / spread (helped side = the jumped team's side of the rung) and main total (Over), plus alt
         rungs. pre = last rung trade before the trigger (<= 600 s); post = VWAP 240..600 s after.
ENTRY    the FIRST rung trade 5..120 s after the trigger (one per trigger per rung -- what a bot could take first),
         and every trade by delay bucket. mark = post - price (c), settle = win - price, taker cost 0.5c + 0.0695 p(1-p).

RESULT (odd months, 2026-12-07)
  HOCKEY: triggers are real goals 79% (J 7) / 84% (J 10) of the time. FIRST main-rung trade after the trigger (median
  30 s later), marked 4-10 min later:
    J 7   main puck line +4.46c [+2.53, +6.36] (n 212, net of taker +2.81; settle +9.4 [+5.2, +13.8]);
          main total     +4.53c [+2.99, +6.13] (n 360, net +2.76; settle +2.4, CI spans 0)
    J 10  main puck line +4.89c [+2.61, +7.12] (n 187, net +3.23); main total +4.86c [+3.04, +6.76] (n 288, net +3.06)
  Triggers with no score nearby lose (-2.6c J 7, -6.1c J 10). Size: median first print $7-8; $40-140 per trigger per window.
  BASEBALL first-trade mark +0.9..+1.9c (net ~0); FOOTBALL ~0 (only 21-27% of its jumps are scores).

    python -X utf8 explore_lines_mltrigger.py
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

import explore_lines_ingame as E
from explore_lines_calibration import SPREAD_RE, boot
from explore_probability_expansion import CACHE


def triggers(trades, outcomes, t_lo, t_hi, J, cool=300):
    """[(ts, team_index, jump_pts)] from moneyline trades [(ts, price, size, side, oi, hash)]."""
    T = np.array([t[0] for t in trades])
    P0 = np.array([t[1] if t[4] == 0 else 1 - t[1] for t in trades])    # price of outcome 0
    out, last = [], -1e18
    for i in range(len(trades)):
        ts = T[i]
        if ts < t_lo or ts > t_hi or ts - last < cool:
            continue
        a, b = np.searchsorted(T, ts - 90), np.searchsorted(T, ts - 30, side="right")
        if b - a < 3:
            continue
        ref = np.median(P0[a:b])
        d = (P0[i] - ref) * 100
        if abs(d) >= J:
            out.append((ts, 0 if d > 0 else 1, abs(d)))
            last = ts
    return out


def run(G, LT, MLT, J):
    rows, trig_rows = [], []
    for gid, g in G.items():
        mt = MLT.get(gid)
        if not mt:
            continue
        tl = g["tl"]
        ev = E.score_changes(g)
        ets = np.array([e[0] for e in ev]) if ev else np.array([])
        for ts, team, jump in triggers(mt, g["outcomes"], tl[0, 0] + 60, tl[-1, 0] - 30, J):
            near = ((ets >= ts - 90) & (ets <= ts + 30)).any() if len(ets) else False
            trig_rows.append(dict(gid=gid, sport=g["sport"], ts=ts, jump=jump, real=near))
            name = g["outcomes"][team]
            for r in LT.get(gid, []):
                main = r["id"] in (g["main_s"], g["main_t"])
                cls = ("main " if main else "alt ") + ("spread" if r["typ"] == "spreads" else "total")
                if r["typ"] == "totals":
                    helped, y = 0, r["y0"]
                else:
                    helped = 0 if r["team"] == name else 1
                    y = r["y0"] if helped == 0 else 1 - r["y0"]
                tr = r["trades"]
                T = r["T"]
                lo, hi = np.searchsorted(T, ts - 600), np.searchsorted(T, ts + 600, side="right")
                win = tr[lo:hi]
                pre = [t for t in win if t[0] < ts]
                post = [t for t in win if t[0] >= ts + 240]
                if not pre or not post:
                    continue
                hp = lambda t: t[1] if t[4] == helped else 1 - t[1]
                p_pre = hp(pre[-1])
                p_post = sum(hp(t) * t[2] for t in post) / sum(t[2] for t in post)
                first = True
                for t in win:
                    d = t[0] - ts
                    if 0 <= d <= 120:
                        p = hp(t)
                        rows.append(dict(gid=gid, day=g["day"], sport=g["sport"], cls=cls, trig=ts, real=near, d=d, p=p,
                                         pre=p_pre, post=p_post, y=y, usd=t[1] * t[2],
                                         bought=(t[3] == "BUY") == (t[4] == helped),
                                         first=first and d >= 5))
                        if d >= 5:
                            first = False
    return pd.DataFrame(trig_rows), pd.DataFrame(rows)


def report(Tg, A, J):
    print(f"\n===== J = {J} pts")
    print(Tg.groupby("sport").agg(triggers=("ts", "size"), games=("gid", "nunique"), real_score=("real", "mean"),
                                  jump_med=("jump", "median")).round(3).to_string())
    if A.empty:
        return
    A = A.copy()
    A["mark"] = 100 * (A.post - A.p)
    A["settle"] = 100 * (A.y - A.p)
    A["move_pre"] = 100 * (A.p - A.pre)
    A["tk"] = E.taker(A.p)
    A["db"] = pd.cut(A.d, [-0.1, 15, 30, 60, 120], labels=["0-15s", "15-30s", "30-60s", "60-120s"])
    for sp in ("hockey", "football", "baseball", "basketball"):
        X = A[A.sport == sp]
        if X.empty:
            continue
        out = []
        for (cls, db), v in X.groupby(["cls", "db"], observed=True):
            lo, hi = boot(v, "mark")
            out.append(dict(cls=cls, delay=db, trades=len(v), triggers=v.trig.nunique(), already=v.move_pre.mean(),
                            mark=v.mark.mean(), lo=lo, hi=hi, settle=v.settle.mean(), net_mark=(v.mark - v.tk).mean(),
                            usd_per_trig=v.usd.sum() / v.trig.nunique()))
        print(f"\n  -- {sp}: every rung trade after the trigger (already = how far the print had moved from the pre price, pts)")
        print(pd.DataFrame(out).round(2).to_string(index=False))
        F = X[X["first"]]
        out = []
        for cls, v in F.groupby("cls"):
            lo, hi = boot(v, "mark")
            slo, shi = boot(v, "settle")
            out.append(dict(cls=cls, triggers=len(v), delay_med=v.d.median(), mark=v.mark.mean(), lo=lo, hi=hi,
                            net_mark=(v.mark - v.tk).mean(), settle=v.settle.mean(), slo=slo, shi=shi,
                            net_settle=(v.settle - v.tk).mean(), real_share=v.real.mean(), usd_med=v.usd.median()))
        print(f"  -- {sp}: FIRST rung trade 5-120 s after each trigger (one per trigger per rung)")
        print(pd.DataFrame(out).round(2).to_string(index=False))
        R = F[F.real]
        N = F[~F.real]
        if len(N) >= 20:
            print(f"     first-trade mark when the trigger matched a score: {R.mark.mean():+.2f}c (n {len(R)}); "
                  f"no score nearby: {N.mark.mean():+.2f}c (n {len(N)})")


def main():
    D, G = E.load_games()
    G = E.fav_info(G, D)
    LT = defaultdict(list)
    for line in open(f"{CACHE}/lines_trades_odd.jsonl"):
        r = json.loads(line)
        g = G.get(r["ml_id"])
        if g is None or not r["trades"] or g["sport"] == "basketball":
            continue
        won = [float(x) for x in json.loads(r["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        tr = sorted(map(tuple, r["trades"]))
        row = dict(id=r["id"], typ=r["sportsMarketType"], y0=won[0], trades=tr, T=np.array([t[0] for t in tr]))
        if row["typ"] == "spreads":
            m = SPREAD_RE.match(r["question"])
            if not m or m.group(1) not in g["outcomes"]:
                continue
            row["team"] = m.group(1)
        elif json.loads(r["outcomes"])[0] != "Over":
            continue
        LT[r["ml_id"]].append(row)
    MLT = {}
    for line in open(f"{CACHE}/trades_all.jsonl"):
        r = json.loads(line)
        if r["id"] in G and G[r["id"]]["sport"] != "basketball":
            MLT[r["id"]] = sorted(map(tuple, r["trades"]))
    print(f"ODD months: {len(MLT)} games with moneyline trades (hockey / football / baseball)")
    for J in (7, 10):
        Tg, A = run(G, LT, MLT, J)
        report(Tg, A, J)
        A.to_pickle(f"{CACHE}/lines_mltrigger_J{J}_odd.pkl")


if __name__ == "__main__":
    main()

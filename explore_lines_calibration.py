"""
explore_lines_calibration.py -- Stage 2 step 3: are Polymarket spread / total ladders priced right at the game start?
(user, 2026-12-07). LOCAL ONLY - never push Polymarket work. ODD MONTHS ONLY (UTC month of the game start, games before
2026-12-07); the even months are the holdout for whatever this finds and are not read here. This is new data (never
read before), so it gets a fresh odd / even split.

DATA      _polymarket_cache/lines_trades_odd.jsonl (collect_polymarket_games.py lines_trades odd): every trade
          -48 h..+6 h of EVERY listed spread / total rung of a study game. Rungs kept on PREGAME information only
          (>= $100 traded before the start, last pregame trade within 6 h). Moneyline: prices.jsonl. Mis-anchored
          starts (bad_starts) dropped.
TRAP      a first pass used minute prints of rungs >= $5k TOTAL volume: in-game volume selects rungs the game moved
          toward (NBA spread rungs 10+ beyond the main line covered 40% kept vs 11.5% dropped) -> fake +10..+30c
          "cheap rungs underpriced". Gone on the pregame selection.

RESULT (odd months, 2026-12-07; 9,575 rungs, 1,812 games, 226 days)
  price buckets calibrated (spreads all +0.1c [-2.5, +2.7]); ladders consistent (0.1% fav -X above the ML, 0.7% of
  adjacent pairs out of order); DraftKings no-vig ML = Polymarket (median gap 0.6 pts, Brier 0.2467 vs 0.2469;
  DK 1-3 pt lean +2.4c [-2.9, +7.3]).
  USER'S TAIL IDEA (buy "favorite does NOT win by more than X", rungs beyond the main line): maker baseball -4.1c,
  basketball +5.4c [-3.0, +13.6], football -2.0c; after the taker fee -6.0 / +3.3 / -4.0c. Nothing.
  ONE LEAN: Unders in basketball + football totals. Main total: basketball Over -6.4c [-12.3, -0.2], football
  -8.0c [-16.8, +1.4]; NBA totals all rungs -6.1c [-12.5, +0.5], CFB -9.8c [-19.7, -0.4]. MLB / NHL totals ~0.
  One cell among ~60 -> holdout candidate only.
ORIENT    spreads: "Spread: Team (-X)", Team = first outcome. Turned into "the moneyline FAVORITE (higher ML price
          at the start) wins by more than k": k = +X if Team is the favorite, k = -X if Team is the underdog
          (price 1 - p). totals: "total > line" = the Over. Every line is a half point: no pushes.
ENTRY     q = median of the last 5 pregame trades (outcome-0 terms), 0.03 <= q <= 0.97.
MAIN LINE the rung priced nearest 0.50 in that game and market type. dist = k - k_main (points / runs / goals).
P&L       per share, both sides of every rung: A = buy the "covers / Over" side at q, B = buy the other side at 1 - q.
          maker = no fee at the minute print (optimistic: a resting bid at the print); taker = - 0.5c half spread
          - 0.0695 x p x (1 - p) (Polymarket US API taker). B maker = - A maker.
          The user's tail idea ("the favorite does NOT win by more than X") is side B on rungs with k > 0.
Intervals: resampling game DAYS (2,000); every rung of a game shares its day, so correlated rungs aren't counted as
independent.

    python -X utf8 explore_lines_calibration.py
"""
from __future__ import annotations

import datetime as dt
import json
import re

import numpy as np
import pandas as pd

from explore_probability_expansion import CACHE, FEE_RATE, HALF_SPREAD, bad_starts
from pe_features import keep_day, minute_price_at

SPORT = {"MLB": "baseball", "NHL": "hockey", "NBA": "basketball", "WNBA": "basketball", "NFL": "football", "CFB": "football"}
SPREAD_RE = re.compile(r"^Spread:\s*(.+?)\s*\(([-+]?\d+(?:\.\d+)?)\)\s*$")


def price_at_start(hist, t0, stale=1800):
    pre = [(ts, p) for ts, p in hist if ts <= t0]
    if not pre or t0 - pre[-1][0] > stale:
        return np.nan
    return pre[-1][1]


def load_ml(months):
    ml = {}
    for line in open(f"{CACHE}/prices.jsonl"):
        g = json.loads(line)
        day = dt.datetime.fromtimestamp(g["t0"], dt.timezone.utc).date()
        if not keep_day(day, months) or not g.get("hist") or not all(g["hist"]):
            continue
        won = [float(x) for x in json.loads(g["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        q = [price_at_start(h, g["t0"]) for h in g["hist"]]
        if any(np.isnan(q)):
            continue
        ml[g["id"]] = dict(outcomes=json.loads(g["outcomes"]), q=q, won=won, day=day, t0=g["t0"],
                           league=g["league"], vol=float(g.get("volume") or 0))
    return ml


def pregame(r, t0, last_n=5, stale=6 * 3600):
    """From the rung's trades: outcome-0 price = median of the last `last_n` trades at or before the start (each trade
    turned to outcome 0), pregame $ volume, trades count, seconds from the last pregame trade to the start."""
    pre = [(t[0], t[1] if t[4] == 0 else 1 - t[1], t[1] * t[2]) for t in r["trades"] if t[0] <= t0]
    if not pre or t0 - pre[-1][0] > stale:
        return np.nan, 0.0, 0, np.nan
    return (float(np.median([p for _, p, _ in pre[-last_n:]])), float(sum(v for _, _, v in pre)), len(pre),
            t0 - pre[-1][0])


def build(months="odd", min_pre=100.0):
    """Rungs from lines_trades_{months}.jsonl: EVERY listed rung of a study game, kept only on pregame information
    (>= min_pre $ traded before the start, last pregame trade within 6 h). Entry q = median of the last 5 pregame
    trades. (The first version used minute prints of rungs >= $5k TOTAL volume: in-game volume selected rungs the
    game moved toward -> fake +10..+30c tails. Not used.)"""
    ml = load_ml(months)
    bad = bad_starts()
    rows = []
    for line in open(f"{CACHE}/lines_trades_{months}.jsonl"):
        r = json.loads(line)
        g = ml.get(r["ml_id"])
        if g is None or r["ml_id"] in bad:
            continue
        won = [float(x) for x in json.loads(r["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        q0, pre_vol, pre_n, pre_age = pregame(r, g["t0"])
        if np.isnan(q0) or pre_vol < min_pre:
            continue
        typ = r["sportsMarketType"]
        fav = int(np.argmax(g["q"]))
        if typ == "spreads":
            m = SPREAD_RE.match(r["question"])
            if not m:
                continue
            team, x = m.group(1), abs(float(m.group(2)))
            if team == g["outcomes"][fav]:
                k, q, y, who = x, q0, won[0], "fav"
            elif team == g["outcomes"][1 - fav]:
                k, q, y, who = -x, 1 - q0, 1 - won[0], "dog"
            else:
                continue
        elif typ == "totals":
            m = re.search(r"(\d+(?:\.\d+)?)\s*$", r["question"])
            line_ = r["line"] if r["line"] is not None else (float(m.group(1)) if m else None)
            if line_ is None or json.loads(r["outcomes"])[0] != "Over":
                continue
            k, q, y, who = float(line_), q0, won[0], "tot"
        else:
            continue
        if not 0.03 <= q <= 0.97:
            continue
        rows.append(dict(id=r["id"], ml_id=r["ml_id"], day=g["day"], year=g["day"].year, league=g["league"],
                         sport=SPORT.get(g["league"], g["league"]), typ=typ, who=who, k=k, q=q, y=y,
                         ml_fav=g["q"][fav], ml_won=g["won"][fav], vol=float(r["volume"] or 0), pre_vol=pre_vol,
                         pre_n=pre_n, pre_age=pre_age))
    D = pd.DataFrame(rows)
    D = D.drop_duplicates(["ml_id", "typ", "k"])          # one price per rung
    main = D.loc[(D.q - 0.5).abs().groupby([D.ml_id, D.typ]).idxmin(), ["ml_id", "typ", "k"]]
    D = D.merge(main.rename(columns={"k": "k_main"}), on=["ml_id", "typ"])
    D["dist"] = D.k - D.k_main
    D["resA"] = (D.y - D.q) * 100
    D["takerA"] = D.resA - 100 * (HALF_SPREAD + FEE_RATE * D.q * (1 - D.q))
    D["takerB"] = -D.resA - 100 * (HALF_SPREAD + FEE_RATE * D.q * (1 - D.q))
    return D


def boot(d, col, n=2000, seed=7):
    d = d[["day", col]].dropna()
    if d.day.nunique() < 15:
        return np.nan, np.nan
    g = d.groupby("day")[col].agg(["sum", "size"])
    s, c = g["sum"].values, g["size"].values
    idx = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def table(D, by, label):
    rows = []
    for k, v in D.groupby(by, observed=True):
        lo, hi = boot(v, "resA")
        rows.append(dict(zip(by if isinstance(by, list) else [by], k if isinstance(k, tuple) else [k]))
                    | dict(rungs=len(v), games=v.ml_id.nunique(), q=v.q.mean(), y=v.y.mean(), resA=v.resA.mean(),
                           lo=lo, hi=hi, takerA=v.takerA.mean(), takerB=v.takerB.mean()))
    print(f"\n-- {label}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def dist_bucket(r):
    small = r.sport in ("baseball", "hockey")
    d = r.dist
    edges = (-1.5, -0.5, 0.5, 1.5) if small else (-9.5, -4.5, -0.5, 0.5, 4.5, 9.5)
    labels = ("<=-2", "-1", "main", "+1", ">=+2") if small else ("<=-10", "-5..-9", "-1..-4", "main", "+1..+4", "+5..+9", ">=+10")
    return labels[int(np.searchsorted(edges, d))]


def ladder_checks(D):
    print("\n===== LADDER CONSISTENCY (start prices = median of the last 5 pregame trades; descriptive, not executable quotes)")
    S = D[D.typ == "spreads"]
    up = S[S.k > 0]
    dn = S[S.k < 0]
    v_up = up.q - up.ml_fav
    v_dn = dn.ml_fav - dn.q
    print(f"  favorite -X priced ABOVE the favorite's moneyline (needs P(M>X) <= P(M>0)): "
          f"{(v_up > 0.01).mean():.1%} of {len(up)} rungs by > 1c, median excess when violated "
          f"{100 * v_up[v_up > 0.01].median():.1f}c")
    print(f"  underdog +X side priced BELOW it (P(M>-X) >= P(M>0)): {(v_dn > 0.01).mean():.1%} of {len(dn)} rungs by > 1c")
    viol = 0; pairs = 0
    for _, g in D.groupby(["ml_id", "typ"]):
        g = g.sort_values("k")
        dq = np.diff(g.q.values)
        pairs += len(dq); viol += int((dq > 0.01).sum())
    print(f"  ladder out of order (higher k priced > 1c above a lower k): {viol} of {pairs} adjacent pairs ({viol / max(pairs, 1):.1%})")
    # the combo the violation implies: buy the favorite ML + buy NO on fav -X; pays >= 1 always
    vv = up[v_up > 0.01]
    if len(vv):
        print(f"  violated rungs: combo cost ML + (1 - q) = {(vv.ml_fav + 1 - vv.q).mean():.3f} (< 1 = locked profit "
              f"at the print), by league: " + ", ".join(f"{k} {n}" for k, n in vv.league.value_counts().items()))


def dk_check(D, months):
    print("\n===== DRAFTKINGS (ESPN pickcenter, closing line) vs POLYMARKET at the start -- 2026 games, odd months")
    ml = load_ml(months)
    rows = []
    for lg in ("nba", "nfl", "cfb", "wnba", "nhl", "mlb"):
        try:
            fh = open(f"{CACHE}/odds_{lg}.jsonl")
        except FileNotFoundError:
            continue
        for line in fh:
            r = json.loads(line)
            g = ml.get(r["id"])
            dk = next((x for x in r["lines"] if "draft" in (x.get("provider") or "").lower()), None)
            if g is None or dk is None or dk.get("home_ml") is None or dk.get("away_ml") is None:
                continue
            ph, pa = (american(dk["home_ml"]), american(dk["away_ml"]))
            hi = r["home_oi"]
            rows.append(dict(ml_id=r["id"], day=g["day"], league=g["league"], dk=ph / (ph + pa), vig=ph + pa - 1,
                             pm=g["q"][hi], y=g["won"][hi], dk_ou=dk.get("over_under"),
                             dk_over=nv(dk.get("over_odds"), dk.get("under_odds"))))
    K = pd.DataFrame(rows)
    if K.empty:
        print("  no overlap"); return
    K["gap"] = (K.dk - K.pm) * 100
    print(f"  games {len(K)} ({', '.join(f'{k} {n}' for k, n in K.league.value_counts().items())}); DK hold median "
          f"{100 * K.vig.median():.1f}%")
    print(f"  Brier home win: Polymarket {((K.pm - K.y) ** 2).mean():.4f}   DK no-vig {((K.dk - K.y) ** 2).mean():.4f}")
    print(f"  |DK - PM| median {K.gap.abs().median():.1f} pts, >= 3 pts in {(K.gap.abs() >= 3).mean():.0%}, >= 5 in "
          f"{(K.gap.abs() >= 5).mean():.0%}")
    K["side_y"] = np.where(K.gap > 0, K.y, 1 - K.y)
    K["side_q"] = np.where(K.gap > 0, K.pm, 1 - K.pm)
    K["res"] = (K.side_y - K.side_q) * 100
    for lo_, hi_ in ((1, 3), (3, 5), (5, 99)):
        v = K[(K.gap.abs() >= lo_) & (K.gap.abs() < hi_)]
        a, b = boot(v, "res")
        print(f"  DK prefers a side by {lo_}-{hi_} pts: n {len(v)}, buy it on Polymarket at the start: {v.res.mean():+.2f}c "
              f"[{a:+.2f}, {b:+.2f}]")
    T = D[D.typ == "totals"]
    mains = T[T.dist == 0][["ml_id", "k"]].rename(columns={"k": "pm_main"})
    K = K.merge(mains, on="ml_id", how="left")
    kk = K.dropna(subset=["dk_ou", "pm_main"])
    print(f"  totals: DK O/U vs Polymarket main total, games {len(kk)}: same line {np.isclose(kk.dk_ou, kk.pm_main).mean():.0%}, "
          f"|diff| <= 0.5 {((kk.dk_ou - kk.pm_main).abs() <= 0.5).mean():.0%}, PM higher {(kk.pm_main > kk.dk_ou).mean():.0%} / "
          f"lower {(kk.pm_main < kk.dk_ou).mean():.0%}")
    J = T.merge(K[["ml_id", "dk_ou", "dk_over"]], on="ml_id")
    J = J[np.isclose(J.k, J.dk_ou) & J.dk_over.notna()]
    if len(J):
        print(f"  same total rung on both, n {len(J)}: Brier Over  PM {((J.q - J.y) ** 2).mean():.4f}  DK {((J.dk_over - J.y) ** 2).mean():.4f};"
              f"  |gap| median {100 * (J.q - J.dk_over).abs().median():.1f} pts")
        J["res"] = np.where(J.dk_over > J.q, J.y - J.q, J.q - J.y) * 100
        a, b = boot(J[(J.dk_over - J.q).abs() >= 0.03], "res")
        v = J[(J.dk_over - J.q).abs() >= 0.03]
        print(f"  DK prefers a total side by >= 3 pts: n {len(v)}, buy it on Polymarket: {v.res.mean():+.2f}c [{a:+.2f}, {b:+.2f}]")


def american(a):
    a = float(a)
    return -a / (-a + 100) if a < 0 else 100 / (a + 100)


def nv(o, u):
    if o is None or u is None:
        return np.nan
    po, pu = american(o), american(u)
    return po / (po + pu)


def main():
    D = build("odd")
    D["distb"] = D.apply(dist_bucket, axis=1)
    D["qb"] = pd.cut(D.q, [0.03, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.97], include_lowest=True)
    D["volb"] = pd.cut(D.pre_vol, [0, 500, 2e3, 10e3, 1e12], labels=["pre $100-500", "$500-2k", "$2-10k", ">= $10k"])
    print("ENTRY = median of the last 5 pregame TRADES; rungs kept on pregame $ volume >= $100 (no in-game information).")
    print(f"ODD months: {len(D)} rungs, {D.ml_id.nunique()} games, {D.day.nunique()} days; "
          + ", ".join(f"{k} {n}" for k, n in D.groupby(["league", "typ"]).size().items()))
    print("resA = win - q (c, the covers / Over side); B (the other side) maker = -resA. taker = after the US API taker fee.")
    table(D, ["typ"], "ALL by market type")
    table(D, ["league", "typ"], "by league x type")
    for typ in ("spreads", "totals"):
        X = D[D.typ == typ]
        table(X, ["qb"], f"{typ}: by start price (A side)")
        for sp in ("basketball", "football", "baseball", "hockey"):
            Y = X[X.sport == sp]
            if len(Y) > 50:
                table(Y, ["distb"], f"{typ} {sp}: by distance from the main line (k - k_main; + = favorite by more / higher total)")
        table(X, ["volb"], f"{typ}: by PREGAME volume")
        table(X[X.pre_vol >= 2e3], ["qb"], f"{typ}: by start price, pregame volume >= $2k only")
    S = D[(D.typ == "spreads") & (D.k > 0)]
    table(S, ["sport"], "USER'S TAIL IDEA universe: favorite -X rungs (k > 0); side B = 'favorite does NOT win by more than X'")
    table(S[S.dist >= 1], ["sport"], "  ... only rungs beyond the main line (dist >= 1)")
    table(S[(S.dist >= 1) & (S.pre_vol >= 2e3)], ["sport"], "  ... beyond the main line, pregame volume >= $2k")
    table(D[D.year >= 2025], ["year", "typ"], "by year")
    ladder_checks(D)
    dk_check(D, "odd")
    D.to_pickle(f"{CACHE}/lines_cal_odd.pkl")


if __name__ == "__main__":
    main()

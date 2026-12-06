"""
pe_features.py -- per-side feature table for the Probability Expansion context study (user, 2026-12-06). LOCAL ONLY.

ODD months only (the even months are the holdout; games from 2026-12-07 on are a third, forward tier). One row per
side (team) priced 0.40-0.60 at the start, in games >= $200k traded, start not mis-anchored (bad_starts), with a
game-state timeline (collect_game_context.py).

ANCHORS   t_list = Polymarket gameStartTime (the reference entry, p = minute price at t_list, as in the REFERENCE
          block of explore_probability_expansion.py); t_first = actual first play; t_last = last play.
PATH      combined trade path for the side: own prints + (1 - other side's prints), with sizes, after t_first,
          up to resolution (first print >= 0.99 or <= 0.01).
PROGRESS  (t - t_first) / (t_last - t_first): wall-clock share of the game elapsed (sport-neutral; avoids ESPN clock
          conventions, which count up in hockey and down in basketball / football).
SCORE     side-perspective margin (own - opponent) from the timeline; last scorer; time since the last score change.
LEVELS    underdog sides (p < 0.50): u = 0.55, 0.58; favorite sides (p >= 0.51): u = 0.70. Per level, at the FIRST
          print >= u:  progress, margin, last scorer, secs since last score, CAUSE (score change within 120 s before
          the touch = SCORE, else FLOW; for NBA / WNBA: margin up >= 4 in the prior 180 s), dwell (secs until the first later print < u), $ traded at >= u within 5 min,
          strict fill (a print >= u + 0.01 within 5 min -> every resting sell at u must have filled), price at the touch
          (a jump can overshoot u) and 60 s / 5 min later (judge win rates against these, not u), post-touch max,
          back-to-entry (a later print <= p), win.
EXCURSIONS  MFE / MAE of the whole in-game path vs p; min before max.
PREGAME   minute price at t_list - 55 / - 30 / - 10 min, at t_list, at t_first; $ traded per interval.

    python pe_features.py           -> _polymarket_cache/pe_features_odd.pkl + a pilot printout
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd

from explore_probability_expansion import CACHE, VMIN, bad_starts

FORWARD = dt.date(2026, 12, 7)     # games from here on = the untouched forward tier


def keep_day(day, months):
    """odd / even = the discovery / holdout halves before FORWARD; forward = games on or after FORWARD."""
    if months == "forward":
        return day >= FORWARD
    return day < FORWARD and (day.month % 2 == 0) == (months == "even")

LEAGUES = ("mlb", "nhl", "nba", "nfl", "cfb", "wnba")
SCORE_WINDOW = 120
POST_WINDOW = 300


def iso(s):
    s = s.replace("Z", "+00:00").replace(" ", "T")
    return dt.datetime.fromisoformat(s + ":00" if s.endswith("+00") else s).timestamp()


def load():
    mk = {}
    for line in open(f"{CACHE}/markets.jsonl"):
        m = json.loads(line)
        mk[m["id"]] = m
    ctx = {}
    for lg in LEAGUES:
        for line in open(f"{CACHE}/context_{lg}.jsonl"):
            r = json.loads(line)
            if r["plays"] and r.get("home_oi") is not None:
                ctx[r["id"]] = r
    return mk, ctx


# ---------------------------------------------------------------- non-scoring catalysts (user 12-06: penalties, injuries)
CAT_WINDOW = 120                    # a catalyst counts if it happened within 120 s before the touch
FB_OFF = re.compile(r"false start|offensive holding|delay of game|intentional grounding|offensive pass interference|"
                    r"illegal shift|illegal motion|illegal forward pass|ineligible downfield pass|chop block", re.I)
FB_DEF = re.compile(r"defensive (holding|offside|pass interference)|roughing the passer|neutral zone|encroachment|"
                    r"illegal contact|defensive too many|unnecessary roughness", re.I)
FB_PEN = re.compile(r"penalty on ([A-Za-z&]{2,5})\b[-, ]+([^,]*,\s*)?([^,]+),\s*([^.]*)", re.I)   # NFL: PENALTY on KC-J.Doe, Foul, ...
FB_PEN_A = re.compile(r"PENALTY ([A-Z&]{2,5}) ([A-Za-z' /-]+?)(?= \(| \d|\.|$| declined| offsetting)")    # CFB: PENALTY ARIZ Holding (...)
FB_PEN_B = re.compile(r"((?:[A-Z][\w&'.-]*\s){0,4}[A-Z][\w&'.-]*) Penalty, ([^(,0-9]*)")                 # CFB: Kansas State Penalty, Foul (...)


def load_events():
    E = {}
    for lg in ("nhl", "nfl", "cfb", "mlb"):
        fn = f"{CACHE}/events_{lg}.jsonl"
        if os.path.exists(fn):
            for line in open(fn):
                r = json.loads(line)
                E[r["id"]] = r
    return E


def norm_words(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", "", s).split()


def fb_parse(text):
    """[(key, foul, accepted)] per penalty in a football play text; key = team abbreviation, or ("NAME", words)."""
    out = []
    for m in FB_PEN.finditer(text):
        abbr, a, b, rest = m.group(1).upper(), m.group(2) or "", m.group(3), m.group(4)
        foul = b if re.search(r"yard|declined|offsetting", b, re.I) is None else a.strip(" ,")
        out.append((abbr, foul, not re.search(r"declined|offsetting", b + " " + rest, re.I)))
    if out:
        return out
    for m in FB_PEN_A.finditer(text):
        out.append((m.group(1), m.group(2), not re.search(r"declined|offsetting", text[m.start():m.start() + 140], re.I)))
    for m in FB_PEN_B.finditer(text):
        out.append((("NAME", tuple(norm_words(m.group(1)))), m.group(2).strip(),
                    not re.search(r"declined|offsetting", text[m.start():m.start() + 140], re.I)))
    return out


def name_side(c, words):
    """is_home if the trailing words before 'Penalty,' are the start of exactly one team's name (longest match wins)."""
    best = {}
    for is_home, full in ((True, c.get("home") or ""), (False, c.get("away") or "")):
        fw = norm_words(full)
        for n in range(len(fw), 0, -1):
            if len(words) >= n and tuple(words[-n:]) == tuple(fw[:n]):
                best[is_home] = n
                break
    if not best:
        return None
    top = max(best.values())
    win = [h for h, n in best.items() if n == top]
    return win[0] if len(win) == 1 else None


def fb_abbr_home(c, ev):
    """key -> is_home. Abbreviations are voted from fouls whose side is known (offensive fouls are on the team in
    possession); CFB school names are matched to the team names."""
    ip = c["cols"].index("fb_down_yte_team")
    poss = sorted((p[0], str(p[ip][2])) for p in c["plays"] if p[ip] and p[ip][2] is not None)
    pts = [t for t, _ in poss]
    home = str(c["home_team_id"])
    votes = collections.Counter()
    out = {}
    for e in ev:
        k = np.searchsorted(pts, e[0] + 1, side="right") - 1
        for key, foul, _ in fb_parse(e[3]):
            if isinstance(key, tuple):
                s = name_side(c, key[1])
                if s is not None:
                    out[key] = s
                continue
            if k < 0:
                continue
            poss_home = poss[k][1] == home
            if FB_OFF.search(foul):
                votes[(key, poss_home)] += 1
            elif FB_DEF.search(foul):
                votes[(key, not poss_home)] += 1
    ab = {}
    for key in {a for a, _ in votes}:
        h, a = votes[(key, True)], votes[(key, False)]
        if h != a:
            ab[key] = h > a
    if len(ab) == 1:                      # the other abbreviation is the other team
        (k1, v), = ab.items()
        others = {a for e in ev for a, _, _ in fb_parse(e[3]) if not isinstance(a, tuple)} - {k1}
        if len(others) == 1:
            ab[others.pop()] = not v
    out.update(ab)
    return out


def catalysts(E, c, side_home):
    """Time-ordered [(ts, flag)] for this side: OPP_PEN / OWN_PEN / INJ_OPP / INJ_OWN / INJ / PITCH_OPP / PITCH_OWN."""
    r = E.get(c["id"])
    if not r:
        return None
    lg, ev, out = r["league"], r["events"], []
    if lg == "NHL":
        home = str(r["home_team_id"])
        for ts, kind, typ, text, team in ev:
            if kind == "penalty" and typ.startswith("Penalty") and team is not None:
                out.append((ts, "OWN_PEN" if (str(team) == home) == side_home else "OPP_PEN"))
            elif kind == "injury":
                out.append((ts, "INJ"))
    elif lg in ("NFL", "CFB"):
        amap = fb_abbr_home(c, ev)
        for ts, kind, typ, text, team in ev:
            for abbr, foul, acc in fb_parse(text):
                if acc and abbr in amap:
                    out.append((ts, "OWN_PEN" if amap[abbr] == side_home else "OPP_PEN"))
            m = re.search(r"([A-Za-z&]{2,5})-[\w.' -]+ was injured", text)
            if m:
                ih = amap.get(m.group(1).upper())
                out.append((ts, "INJ" if ih is None else ("INJ_OWN" if ih == side_home else "INJ_OPP")))
    elif lg == "MLB":
        for ts, etype, top, text in ev:
            if etype == "pitching_substitution":
                pitching_home = bool(top)          # top of the inning: the home team is in the field
                out.append((ts, "PITCH_OWN" if pitching_home == side_home else "PITCH_OPP"))
            elif etype == "injury" or re.search(r"injur", text or "", re.I):
                out.append((ts, "INJ"))
    return sorted(out)


def score_events(c, side_is_home):
    """[(ts, margin_after)] in side perspective at each score change, time ordered."""
    ia, ih = c["cols"].index("away"), c["cols"].index("home")
    ev, last = [], (0, 0)
    for p in sorted(c["plays"], key=lambda x: x[0]):
        a, h = p[ia], p[ih]
        if a is None or h is None:
            continue
        if (a, h) != last:
            own, opp = (h, a) if side_is_home else (a, h)
            ev.append((p[0], own - opp, (h - last[1]) > 0))      # third = home scored this change
            last = (a, h)
    return ev


def state_at(ev, t, side_is_home):
    margin, last_ts, last_by_side = 0, None, None
    for ts, mg, home_scored in ev:
        if ts > t:
            break
        margin, last_ts = mg, ts
        last_by_side = home_scored == side_is_home
    return margin, last_ts, last_by_side


def minute_price_at(hist, t):
    pre = [p for ts, p in hist if ts <= t]
    return pre[-1] if pre else np.nan


def build(months="odd"):
    mk, ctx = load()
    E = load_events()
    bad = bad_starts()
    prices = {}
    for line in open(f"{CACHE}/prices.jsonl"):
        g = json.loads(line)
        if g["id"] in ctx:
            prices[g["id"]] = g
    rows = []
    for line in open(f"{CACHE}/trades_all.jsonl"):
        tr = json.loads(line)
        gid = tr["id"]
        if gid not in ctx or gid in bad or gid not in prices:
            continue
        g, c, m = prices[gid], ctx[gid], mk[gid]
        if float(g["volume"] or 0) < VMIN or not all(g["hist"]):
            continue
        t_list = g["t0"]
        day = dt.datetime.fromtimestamp(t_list, dt.timezone.utc).date()
        if not keep_day(day, months):
            continue
        won = [float(x) for x in json.loads(m["outcomePrices"])]
        if sorted(won) != [0.0, 1.0]:
            continue
        play_ts = sorted(p[0] for p in c["plays"])
        t_first, t_last = play_ts[0], play_ts[-1]
        dur = max(t_last - t_first, 1.0)
        for oi in (0, 1):
            p = minute_price_at(g["hist"][oi], t_list)
            if not (0.40 <= p < 0.60):
                continue
            side_home = oi == c["home_oi"]
            ev = score_events(c, side_home)
            cat = catalysts(E, c, side_home)
            seq = sorted((ts, pr if o == oi else 1 - pr, sz) for ts, pr, sz, sd, o, tx in tr["trades"])
            path = []
            for ts, x, sz in seq:
                if ts <= t_first:
                    continue
                path.append((ts, x, sz))
                if x >= 0.99 or x <= 0.01:
                    break
            if len(path) < 5:
                continue
            P = np.array([x for _, x, _ in path]); T = np.array([t for t, _, _ in path])
            S = np.array([s for _, _, s in path])
            row = dict(id=gid, league=c["league"], day=day, year=day.year, oi=oi, home=side_home, p=p,
                       win=won[oi], vol=float(g["volume"]), dur_min=dur / 60,
                       p_first=minute_price_at(g["hist"][oi], t_first),
                       mfe=P.max() - p, mae=p - P.min(),
                       min_before_max=bool(np.argmin(P) < np.argmax(P)),
                       final_margin=ev[-1][1] if ev else 0, n_scores=len(ev))
            for k in (55, 30, 10):                # the price window starts at t_list - 60 min, so 55 is the first mark
                row[f"pre{k}"] = minute_price_at(g["hist"][oi], t_list - k * 60)
                lo, hi = t_list - k * 60, t_list - {55: 30, 30: 10, 10: 0}[k] * 60
                row[f"usd_pre{k}"] = float(sum(sz * pr for ts, pr, sz, sd, o, tx in tr["trades"] if lo < ts <= hi))
            levels = (0.55, 0.58) if p < 0.50 else (0.70,)
            for u in levels:
                tag = f"u{int(round(u * 100))}"
                hit = np.nonzero(P >= u)[0]
                if not len(hit):
                    row[f"{tag}_touch"] = False
                    continue
                i = hit[0]; t = T[i]
                margin, last_ts, last_side = state_at(ev, t, side_home)
                # CAUSE = the side's own margin improved just before the touch. Basketball scores every ~30 s, so
                # there it means a run: margin up >= 4 over the prior 180 s.
                hoops = c["league"] in ("NBA", "WNBA")
                win_s, need = (180, 4) if hoops else (SCORE_WINDOW, 1)
                m_before = state_at(ev, t - win_s, side_home)[0]
                cause = "SCORE" if margin - m_before >= need else "FLOW"
                flags = set() if cat is None else {f for ts, f in cat if t - CAT_WINDOW <= ts <= t}
                if cause == "FLOW":
                    for f, name in (("OPP_PEN", "OPP_PENALTY"), ("INJ_OPP", "INJURY"), ("INJ", "INJURY"),
                                    ("INJ_OWN", "INJURY"), ("PITCH_OPP", "PITCH_CHANGE"), ("PITCH_OWN", "PITCH_CHANGE")):
                        if f in flags:
                            cause = name
                            break
                after = (T > t) & (T <= t + POST_WINDOW)
                below = np.nonzero((T > t) & (P < u))[0]
                row.update({
                    f"{tag}_touch": True,
                    f"{tag}_prog": (t - t_first) / dur,
                    f"{tag}_margin": margin,
                    f"{tag}_last_by_side": last_side,
                    f"{tag}_since_score": (t - last_ts) if last_ts else np.nan,
                    f"{tag}_cause": cause,
                    f"{tag}_flags": ",".join(sorted(flags)),
                    f"{tag}_has_events": cat is not None,
                    f"{tag}_dwell": (T[below[0]] - t) if len(below) else (T[-1] - t),
                    f"{tag}_usd_above_5m": float((S[after & (P >= u)] * P[after & (P >= u)]).sum()),
                    f"{tag}_strict": bool((P[(T >= t) & (T <= t + POST_WINDOW)] >= u + 0.01).any()),
                    f"{tag}_post_max": P[i:].max(),
                    f"{tag}_px_touch": P[i],                                  # jumps can overshoot u
                    f"{tag}_px_60s": P[np.nonzero(T <= t + 60)[0][-1]],       # last print within 60 s
                    f"{tag}_px_300s": P[np.nonzero(T <= t + 300)[0][-1]],
                    f"{tag}_back_to_entry": bool((P[i:] <= p).any()),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def pilot(df, n=60, seed=20261206):
    rng = random.Random(seed)
    ids = rng.sample(sorted(set(df.id)), min(n, df.id.nunique()))
    P = df[df.id.isin(ids)]
    print(f"\nPILOT: {len(P)} sides from {len(ids)} random odd-month games")
    cols = ["league", "p", "win", "mfe", "mae", "u55_touch", "u55_prog", "u55_margin", "u55_cause", "u55_dwell",
            "u55_usd_above_5m", "u55_strict", "u55_post_max", "u55_back_to_entry", "pre55", "pre30", "pre10", "p_first"]
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print(P[P.p < 0.50][cols].head(25).to_string(index=False))


def summary(df):
    print(f"\nFEATURE TABLE: {len(df)} sides, {df.id.nunique()} games")
    print(df.groupby("league").agg(sides=("id", "size"), games=("id", "nunique"), dur_min=("dur_min", "median"),
                                   vol_k=("vol", lambda v: np.median(v) / 1e3)).round(1).to_string())
    U = df[df.p < 0.50]
    for tag in ("u55", "u58"):
        t = U[U[f"{tag}_touch"] == True]
        print(f"\nunderdog {tag}: touched {len(t)} / {len(U)}; cause SCORE {np.mean(t[f'{tag}_cause'] == 'SCORE'):.0%}; "
              f"strict fill {t[f'{tag}_strict'].mean():.0%}; median dwell {t[f'{tag}_dwell'].median():.0f}s; "
              f"median $ above in 5 min {t[f'{tag}_usd_above_5m'].median():,.0f}; back to entry {t[f'{tag}_back_to_entry'].mean():.0%}")
        print(t.groupby(["league", f"{tag}_cause"]).agg(n=("win", "size"), win=("win", "mean"), post_max=(f"{tag}_post_max", "mean"),
                                            back=(f"{tag}_back_to_entry", "mean"),
                                            prog=(f"{tag}_prog", "median")).round(3).to_string())


def _se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def cut(df):
    """Descriptive first cut (odd months). For each touch, edge60 = win - price 60 s after the touch: what holding the
    contract from just after the touch earned, judged against a price you could realistically have sold at."""
    pd.set_option("display.width", 250)
    for side, tags in (("UNDERDOG", ("u55", "u58")), ("FAVORITE", ("u70",))):
        D = df[df.p < 0.50] if side == "UNDERDOG" else df[df.p >= 0.51]
        for tag in tags:
            t = D[D[f"{tag}_touch"] == True].copy()
            t["edge60"] = t.win - t[f"{tag}_px_60s"]
            t["overshoot"] = t[f"{tag}_px_touch"] - int(tag[1:]) / 100
            print(f"\n{side} {tag}: {len(t)} touches of {len(D)} sides   (edge60 = win - price 60 s after the touch, in cents)")
            g = t.groupby(["league", f"{tag}_cause"])
            out = g.agg(n=("win", "size"), win=("win", "mean"), px60=(f"{tag}_px_60s", "mean"),
                        edge60=("edge60", "mean"), se=("edge60", _se), over=("overshoot", "mean"),
                        back=(f"{tag}_back_to_entry", "mean"), dwell=(f"{tag}_dwell", "median"))
            for k in ("edge60", "se", "over"):
                out[k] = out[k] * 100
            print(out.round(2).to_string())
            pooled = t.groupby(f"{tag}_cause").agg(n=("win", "size"), edge60=("edge60", "mean"), se=("edge60", _se))
            pooled[["edge60", "se"]] *= 100
            print("  pooled:", "  ".join(f"{k} n={r.n} {r.edge60:+.1f}c (se {r.se:.1f})" for k, r in pooled.iterrows()))


def phase_cut(df):
    """User 12-06: do driven touches behave differently by game phase? Thirds of the wall-clock game (early / mid / late)
    x cause. swing5 = |price 5 min after - price at touch| (cents): how violent the move is after the touch."""
    for side, tags in (("UNDERDOG", ("u55", "u58")), ("FAVORITE", ("u70",))):
        D = df[df.p < 0.50] if side == "UNDERDOG" else df[df.p >= 0.51]
        for tag in tags:
            t = D[D[f"{tag}_touch"] == True].copy()
            t["phase"] = pd.cut(t[f"{tag}_prog"].clip(0, 1), [-0.01, 1 / 3, 2 / 3, 1.01], labels=["early", "mid", "late"])
            t["driven"] = np.where(t[f"{tag}_cause"] == "FLOW", "FLOW", "DRIVEN")
            t["edge60"] = (t.win - t[f"{tag}_px_60s"]) * 100
            t["over"] = (t[f"{tag}_px_touch"] - int(tag[1:]) / 100) * 100
            t["swing5"] = (t[f"{tag}_px_300s"] - t[f"{tag}_px_touch"]).abs() * 100
            t["drop5"] = (t[f"{tag}_px_300s"] - t[f"{tag}_px_touch"]) * 100
            agg = dict(n=("win", "size"), win=("win", "mean"), edge60=("edge60", "mean"), se=("edge60", _se),
                       over=("over", "mean"), swing5=("swing5", "median"), drop5=("drop5", "mean"),
                       back=(f"{tag}_back_to_entry", "mean"), dwell=(f"{tag}_dwell", "median"))
            print(f"\n{side} {tag} by PHASE x DRIVEN (pooled leagues; cents)")
            print(t.groupby(["phase", "driven"], observed=True).agg(**agg).round(2).to_string())
            print(f"  by league (DRIVEN only):")
            print(t[t.driven == "DRIVEN"].groupby(["league", "phase"], observed=True).agg(**agg).round(2).to_string())


def drift(df):
    """Pregame drift: minute price 55 min before the listed start vs at the listed start, per side."""
    print("\nPREGAME DRIFT (p at listed start - p 55 min before), cents; then win - p by drift tercile")
    for side, D in (("UNDERDOG", df[df.p < 0.50]), ("FAVORITE", df[df.p >= 0.51])):
        D = D[D.pre55.notna()].copy()
        D["drift"] = (D.p - D.pre55) * 100
        D["res"] = (D.win - D.p) * 100
        D["tercile"] = pd.qcut(D.drift.rank(method="first"), 3, labels=["fell", "flat", "rose"])
        g = D.groupby("league").agg(n=("drift", "size"), drift=("drift", "mean"), up=("drift", lambda x: (x > 0).mean()),
                                    absd=("drift", lambda x: x.abs().median()))
        print(f"\n{side}\n" + g.round(2).to_string())
        t = D.groupby("tercile", observed=True).agg(n=("res", "size"), drift=("drift", "mean"), res=("res", "mean"), se=("res", _se))
        print(t.round(2).to_string())


def concentration(df):
    """Share of gross gains from the top 5 / 10% of trades (underdog rules, maker entry at p, no fees)."""
    U = df[df.p < 0.50]
    rules = {
        "R1 sell 0.55": np.where(U.u55_touch == True, 0.55 - U.p, U.win - U.p),
        "R2 0.58 + 50% runner": np.where(U.u58_touch == True, 0.5 * (0.58 - U.p) + 0.5 * (U.win - U.p), U.win - U.p),
        "R3 hold": U.win - U.p,
    }
    print("\nPROFIT CONCENTRATION (underdogs, cents/share)")
    for k, x in rules.items():
        x = np.sort(np.asarray(x, float))[::-1] * 100
        gains = x[x > 0].sum()
        n5, n10 = max(1, len(x) // 20), max(1, len(x) // 10)
        print(f"  {k:22s} n={len(x)} mean {x.mean():+.2f}  top5% = {x[:n5].sum() / gains:.0%} of gains, "
              f"top10% = {x[:n10].sum() / gains:.0%};  mean without top 5%: {x[n5:].mean():+.2f}")


if __name__ == "__main__":
    df = build()
    df.to_pickle(f"{CACHE}/pe_features_odd.pkl")
    summary(df)
    cut(df)
    phase_cut(df)
    drift(df)
    concentration(df)
    if "--pilot" in sys.argv:
        pilot(df)

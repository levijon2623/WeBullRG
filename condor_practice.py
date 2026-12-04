"""
condor_practice.py -- the PRACTICE EVALUATION for the band iron condor (user, 2026-12-03: "build the practice tracker").
Paper only: nothing is ordered anywhere. It trades the condor from check_condor_band.py on real live quotes, every
trading day, and scores it under Vanquish's ADVANCED OPTIONS $50K evaluation rules, so the $499/month is only spent on
something that has held up forward.

THE TRADE (config.json, defaults = the exploratory test's best cell, check_condor_band 12-03)
  tickers SPY, QQQ; the live am implied-move band (live/implied_move.json, the 09:36 take); short call = first listed
  same-day strike AT / ABOVE the 65% high, short put = first AT / BELOW the 65% low; wings $3; `lots` condors per ticker.
  Entry at the first run after 09:37 with a band; exit at 15:55. Fills: each leg at mid, selling -$0.08 / buying +$0.06
  per contract (the user's real 0DTE fills, cleanbot-real-fills) + $0.36 fees per condor round trip.
QUOTES   UW REST /stock/{T}/option-contracts (nbbo_bid / nbbo_ask, as of each contract's last print) -- REST only, never a
  Webull connection. A leg whose last print is > 10 minutes old is flagged STALE in the day file.
MARKS    every run (timer, every 5 minutes 09:35-16:00): the condor marked at mid -> open P&L; the day's lowest open P&L is
  kept (Vanquish counts open trades toward a breach).
VOL FLAG regime = mean over the previous 10 sessions of |close - 09:35 anchor| / straddle per ticker (history.json, seeded
  from the bot's logged bands); >= vol_cut (1.0: it moved more than options priced) = a WILD day.
THREE TRACKS, same condors (check_band_followups 12-03, exploratory -> this is their forward check):
  "hold"  every day, held to 15:55;
  "L1"    every day, closed at the first 5-minute mark whose mid shows a loss >= the mid credit (user fills);
  "wild"  held, but ONLY on a ticker's WILD days (the history said the condor did best right AFTER stretches that moved
          more than priced: calm tercile +$0.08, wild +$6.31 per $3 condor, after the exit-quote fix; not significant).
  "pm"    a SECOND condor per ticker opened at 13:00 (user 12-03), re-centred on the spot then, short strikes at the
          day's 65% distances x sqrt(time left / 09:35-15:59) (x0.68 at 13:00), same wings, held to 15:55
          (check_condor_delayed, corrected: +$3.71 history; with 14:00 entries, the only versions positive 10-05..11-25). Stored as "SPY@13" etc.
  "qqq"   the morning QQQ condor only, with the WHOLE size on it (lots x 2 QQQ condors, same total as "hold") -- QQQ
          carried the history (corrected: QQQ +$4.73 per condor, SPY +4.03, IWM +1.3 -- none significant), user 12-03.
RULES (Advanced Options $50K evaluation, user 12-03): start 50,000; pass = closed profit >= 5,000 AND >= 4 trading days AND
  best day < 30% of total profit; loss limit = highest END-OF-DAY equity - 2,500, never down (no Buffer lock in the
  evaluation); breached the moment equity INCLUDING open trades touches it (checked at the 5-minute marks). After a pass
  or a breach the track starts a fresh attempt the next trading day (attempts are kept: the record is the point).
FILES live/condor_practice/{config,history,eval}.json, days/DATE.json -> condor_practice.html.

    python condor_practice.py              (timer)
    python condor_practice.py --seed       (one-off: regime history from the bot's journal bands + weekly_gex closes)
    python condor_practice.py --status
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = os.environ.get("CLEANBOT_ROOT") or os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # code beside this file, data under ROOT
NY = ZoneInfo("America/New_York")
DIR = os.path.join(ROOT, "live", "condor_practice")
CFG_DEFAULT = dict(tickers=["SPY", "QQQ"], band=0.65, wing=3.0, lots=4, vol_cut=1.0, regime_n=10, start="2026-12-04",
                   plan=dict(name="Vanquish Advanced Options $50K (evaluation)", start=50000.0, target=5000.0,
                             max_dd=2500.0, consistency=0.30, min_days=4, fee_month=499.0))
SELL_C, BUY_C, FEE = 0.08, 0.06, 0.36          # $ per contract (sell -, buy +); fee per condor round trip
ENTRY_FROM, EXIT_AT, ENTRY_GIVEUP = 9 * 60 + 37, 15 * 60 + 55, 10 * 60 + 30
PM_AT, PM_GIVEUP, M_A, M_C = 13 * 60, 14 * 60, 9 * 60 + 35, 15 * 60 + 59
STALE_S = 600


def rj(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def wj(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(p + ".tmp", p)


def cfg():
    c = rj(os.path.join(DIR, "config.json"))
    if not c:
        c = CFG_DEFAULT
        wj(os.path.join(DIR, "config.json"), c)
    return c


# ------------------------------------------------------------------ quotes
def chain(uw, tk, day):
    """{(right 'C'/'P', strike): (bid, ask, age_s)} for the same-day expiry."""
    import positioning_map as P
    out, now = {}, dt.datetime.now(dt.timezone.utc)
    for typ in ("call", "put"):
        for r in uw.get(f"/stock/{tk}/option-contracts", expiry=day, option_type=typ, limit=500).get("data") or []:
            try:
                p = P.parse_occ(r["option_symbol"])
                b, a = float(r.get("nbbo_bid") or 0), float(r.get("nbbo_ask") or 0)
                t = r.get("last_tape_time")
                age = (now - dt.datetime.fromisoformat(str(t).replace("Z", "+00:00"))).total_seconds() if t else 1e9
            except (KeyError, TypeError, ValueError):
                continue
            if p and str(p[1]) == day and a > 0 and 0 <= b <= a:
                out[(p[2], float(p[3]))] = (b, a, age)
    return out


def mid(q):
    return (q[0] + q[1]) / 2


def legs_of(pos):
    return [("C", pos["kc"], -1), ("P", pos["kp"], -1), ("C", pos["kc"] + pos["W"], +1), ("P", pos["kp"] - pos["W"], +1)]


def debit_mid(ch, pos):
    q = [ch.get((r, k)) for r, k, _s in legs_of(pos)]
    if any(x is None for x in q):
        return None, q
    return mid(q[0]) + mid(q[1]) - mid(q[2]) - mid(q[3]), q


def close_user(ch, pos):
    q = [ch.get((r, k)) for r, k, _s in legs_of(pos)]
    if any(x is None for x in q):
        return None
    buy_back = (mid(q[0]) + BUY_C / 100) + (mid(q[1]) + BUY_C / 100)
    sell_out = max(mid(q[2]) - SELL_C / 100, 0.0) + max(mid(q[3]) - SELL_C / 100, 0.0)
    return buy_back - sell_out


# ------------------------------------------------------------------ regime
def regime(hist, tk, day, n):
    rows = [r for d, r in sorted((hist.get(tk) or {}).items()) if d < day and r.get("close") and r.get("S")]
    rows = rows[-n:]
    if len(rows) < 5:
        return None
    return round(sum(abs(r["close"] - r["A"]) / r["S"] for r in rows) / len(rows), 3)


def seed():
    """history.json from the bot's journal (am band lines: anchor + straddle) and weekly_gex final closes."""
    cfg()                                         # writes the default config.json on first use
    txt = subprocess.run(["journalctl", "-u", "cleanbot", "--no-pager", "-o", "cat"], capture_output=True, text=True).stdout
    pat = re.compile(r"\[IMPLIED MOVE\] (SPY|QQQ|IWM) am for (\d{4}-\d{2}-\d{2}): straddle ([\d.]+) \(([\d.]+)%\) @ ([\d.]+)")
    hist = rj(os.path.join(DIR, "history.json"), {}) or {}
    bands = {}
    for m in pat.finditer(txt):
        bands.setdefault((m.group(1), m.group(2)), (float(m.group(5)), float(m.group(3))))
    closes = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "live", "weekly_gex", "*.json"))):
        doc = rj(p, {}) or {}
        for tk, t in (doc.get("tickers") or {}).items():
            for d, o in (t.get("ohlc") or {}).items():
                if o and o.get("c") is not None and o.get("final", True):
                    closes[(tk, d)] = o["c"]
    n = 0
    for (tk, d), (A, S) in bands.items():
        c = closes.get((tk, d))
        if c is not None:
            hist.setdefault(tk, {})[d] = dict(A=A, S=S, close=c, src="seed")
            n += 1
    wj(os.path.join(DIR, "history.json"), hist)
    print(f"seeded {n} ticker-days into history.json")


# ------------------------------------------------------------------ evaluation
def new_attempt(plan, day):
    return dict(n=None, start=day, status="active", equity=plan["start"], peak_eod=plan["start"],
                floor=plan["start"] - plan["max_dd"], days=[], best=0.0)


def track_day(ev, name, plan, day, day_pnl, low_open, traded, nxt_day):
    """Fold one finished day into a track: intraday breach (equity incl. open trades), then EOD rules."""
    tr = ev.setdefault(name, dict(attempts=[]))
    if not tr["attempts"] or tr["attempts"][-1]["status"] != "active":
        a = new_attempt(plan, day)
        a["n"] = len(tr["attempts"]) + 1
        tr["attempts"].append(a)
    a = tr["attempts"][-1]
    if any(d["day"] == day for d in a["days"]):
        return
    start_eq = a["equity"]
    if traded and start_eq + low_open <= a["floor"]:
        loss = a["floor"] - start_eq                         # stopped out AT the floor
        a["equity"] = round(start_eq + loss, 2)
        a["days"].append(dict(day=day, pnl=round(loss, 2), low=round(low_open, 2), traded=True, breach="intraday"))
        a["status"], a["end"] = "breached", day
        return
    a["equity"] = round(start_eq + (day_pnl if traded else 0.0), 2)
    a["days"].append(dict(day=day, pnl=round(day_pnl if traded else 0.0, 2), low=round(low_open, 2), traded=traded))
    total = a["equity"] - plan["start"]
    a["best"] = max(a["best"], day_pnl if traded else 0.0)
    if a["equity"] <= a["floor"]:
        a["status"], a["end"] = "breached", day
        return
    a["peak_eod"] = max(a["peak_eod"], a["equity"])
    a["floor"] = round(a["peak_eod"] - plan["max_dd"], 2)
    ndays = sum(1 for d in a["days"] if d["traded"])
    if total >= plan["target"] and ndays >= plan["min_days"] and a["best"] < plan["consistency"] * total:
        a["status"], a["end"] = "passed", day


# ------------------------------------------------------------------ the run
def run():
    from market_calendar import is_trading_day
    now = dt.datetime.now(NY)
    if "--now" in sys.argv:                       # test hook: pretend it is HH:MM today (quotes are still live ones)
        hh, mm = map(int, sys.argv[sys.argv.index("--now") + 1].split(":"))
        now = now.replace(hour=hh, minute=mm)
    day = now.date().isoformat()
    mod = now.hour * 60 + now.minute
    c = cfg()
    if not is_trading_day(now.date()) or day < c["start"] or not (ENTRY_FROM <= mod <= 16 * 60 + 5):
        return
    dpath = os.path.join(DIR, "days", f"{day}.json")
    D = rj(dpath) or dict(day=day, cfg=c, pos={}, marks=[], status="open")
    if D["status"] == "done":
        return
    import positioning_map as P
    uw = P.UW()
    hist = rj(os.path.join(DIR, "history.json"), {}) or {}
    im = rj(os.path.join(ROOT, "live", "implied_move.json"), {}) or {}
    st = rj(os.path.join(ROOT, "live", "state.json"), {}) or {}
    chains = {}

    # ---- entries
    for tk in c["tickers"]:
        if tk in D["pos"]:
            continue
        am = (im.get(tk) or {}).get("am") or {}
        if am.get("session") != day:
            if mod >= ENTRY_GIVEUP:
                D["pos"][tk] = dict(skipped="no am band by 10:30")
            continue
        A, S = float(am["anchor"]), float(am["straddle"])
        hist.setdefault(tk, {}).setdefault(day, dict(A=A, S=S, close=None, src="live"))
        lv = am["levels"]
        hi, lo = (lv["hi65"], lv["lo65"]) if c["band"] == 0.65 else (lv["hi90"], lv["lo90"])
        ch = chains.get(tk) or chain(uw, tk, day)
        chains[tk] = ch
        calls = sorted(k for r, k in ch if r == "C")
        puts = sorted(k for r, k in ch if r == "P")
        kc = next((k for k in calls if k >= hi), None)
        kp = next((k for k in reversed(puts) if k <= lo), None)
        W = float(c["wing"])
        rg = regime(hist, tk, day, c["regime_n"])
        if kc is None or kp is None or ("C", kc + W) not in ch or ("P", kp - W) not in ch:
            if mod >= ENTRY_GIVEUP:
                D["pos"][tk] = dict(skipped="strikes not quoted")
            continue
        pos = dict(kc=kc, kp=kp, W=W, A=A, S=S, hi=hi, lo=lo, regime=rg, wild=bool(rg is not None and rg >= c["vol_cut"]))
        q = [ch[(r, k)] for r, k, _s in legs_of(pos)]
        credit = (mid(q[0]) - SELL_C / 100) + (mid(q[1]) - SELL_C / 100) - (mid(q[2]) + BUY_C / 100) - (mid(q[3]) + BUY_C / 100)
        if credit <= 0:
            if mod >= ENTRY_GIVEUP:
                D["pos"][tk] = dict(skipped=f"no credit ({credit:.2f})")
            continue
        pos.update(entry_at=now.strftime("%H:%M"), credit=round(credit, 4), credit_mid=round(debit_mid(ch, pos)[0], 4),
                   stale=[f"{r}{k:g}" for (r, k, _s), x in zip(legs_of(pos), q) if x[2] > STALE_S],
                   entry_quotes={f"{r}{k:g}": [x[0], x[1]] for (r, k, _s), x in zip(legs_of(pos), q)},
                   low=0.0, touched=None)
        D["pos"][tk] = pos
        print(f"condor practice {tk}: short {kp:g}P / {kc:g}C, wings ${W:g}, credit ${credit * 100:.0f}/condor, "
              f"regime {rg} {'WILD' if pos['wild'] else ''}")

    # ---- the 13:00 re-centred condor ("pm" track)
    for tk in c["tickers"]:
        key = f"{tk}@13"
        if key in D["pos"] or mod < PM_AT:
            continue
        am = (im.get(tk) or {}).get("am") or {}
        spot = ((st.get("tickers") or {}).get(tk) or {}).get("spot")
        if am.get("session") != day or not spot:
            if mod >= PM_GIVEUP:
                D["pos"][key] = dict(skipped="no am band / spot by 14:00", pm=True)
            continue
        A, S, lv = float(am["anchor"]), float(am["straddle"]), am["levels"]
        f = ((M_C - mod) / (M_C - M_A)) ** 0.5
        hi, lo = spot + (lv["hi65"] - A) * f, spot - (A - lv["lo65"]) * f
        ch = chains.get(tk) or chain(uw, tk, day)
        chains[tk] = ch
        calls = sorted(k for r, k in ch if r == "C")
        puts = sorted(k for r, k in ch if r == "P")
        kc = next((k for k in calls if k >= hi), None)
        kp = next((k for k in reversed(puts) if k <= lo), None)
        W = float(c["wing"])
        if kc is None or kp is None or ("C", kc + W) not in ch or ("P", kp - W) not in ch:
            if mod >= PM_GIVEUP:
                D["pos"][key] = dict(skipped="strikes not quoted", pm=True)
            continue
        pos = dict(kc=kc, kp=kp, W=W, A=A, S=S, hi=round(hi, 2), lo=round(lo, 2), spot_in=spot, scale=round(f, 3), pm=True,
                   regime=None, wild=False)
        q = [ch[(r, k)] for r, k, _s in legs_of(pos)]
        credit = (mid(q[0]) - SELL_C / 100) + (mid(q[1]) - SELL_C / 100) - (mid(q[2]) + BUY_C / 100) - (mid(q[3]) + BUY_C / 100)
        if credit <= 0:
            if mod >= PM_GIVEUP:
                D["pos"][key] = dict(skipped=f"no credit ({credit:.2f})", pm=True)
            continue
        pos.update(entry_at=now.strftime("%H:%M"), credit=round(credit, 4), credit_mid=round(debit_mid(ch, pos)[0], 4),
                   stale=[f"{r}{k:g}" for (r, k, _s), x in zip(legs_of(pos), q) if x[2] > STALE_S],
                   entry_quotes={f"{r}{k:g}": [x[0], x[1]] for (r, k, _s), x in zip(legs_of(pos), q)},
                   low=0.0, touched=None)
        D["pos"][key] = pos
        print(f"condor practice {key}: short {kp:g}P / {kc:g}C around {spot}, wings ${W:g}, credit ${credit * 100:.0f}/condor")

    # ---- marks / exit
    lots = int(c["lots"])
    marks = {}
    for tk, pos in D["pos"].items():
        if "credit" not in pos or pos.get("exit") is not None:
            continue
        ut = tk.split("@")[0]                                   # "SPY@13" -> SPY
        ch = chains.get(ut) or chain(uw, ut, day)
        chains[ut] = ch
        spot = ((st.get("tickers") or {}).get(ut) or {}).get("spot")
        if spot and pos["touched"] is None and (spot >= pos["kc"] or spot <= pos["kp"]):
            pos["touched"] = now.strftime("%H:%M")
        if mod >= EXIT_AT:
            dc = close_user(ch, pos)
            if dc is None:
                continue
            pos["exit"] = round(dc, 4)
            pos["exit_at"] = now.strftime("%H:%M")
            pos["pnl"] = round((pos["credit"] - dc) * 100 - FEE, 2)         # $ per 1-lot condor
            if pos.get("l1_pnl") is None:
                pos["l1_pnl"] = pos["pnl"]
            if spot and not pos.get("pm"):
                hist.setdefault(tk, {}).setdefault(day, dict(A=pos["A"], S=pos["S"]))["close"] = spot
            continue
        dm, _q = debit_mid(ch, pos)
        if dm is None:
            continue
        open_pnl = round((pos["credit"] - dm) * 100 - FEE, 2)
        pos["low"] = min(pos["low"], open_pnl)
        if pos.get("l1_at") is None and dm - pos["credit_mid"] >= pos["credit_mid"]:     # L1: loss >= the credit
            dc = close_user(ch, pos)
            if dc is not None:
                pos["l1_at"] = now.strftime("%H:%M")
                pos["l1_pnl"] = round((pos["credit"] - dc) * 100 - FEE, 2)
        l1_open = pos["l1_pnl"] if pos.get("l1_at") else open_pnl
        marks[tk] = [open_pnl, l1_open]
    if marks:
        D["marks"].append(dict(t=now.strftime("%H:%M"), **marks))

    traded = {tk: p for tk, p in D["pos"].items() if "credit" in p}
    want = set(c["tickers"]) | {f"{t}@13" for t in c["tickers"]}
    done = all(p.get("exit") is not None for p in traded.values()) and want <= set(D["pos"])
    if mod >= 16 * 60 and not done:                                      # missed the 15:55 quotes: last mark
        for tk, p in traded.items():
            if p.get("exit") is None:
                last = [m[tk] for m in D["marks"] if tk in m]
                p["pnl"], p["exit_at"], p["exit"] = (last[-1][0] if last else 0.0), "last mark", -1
                if p.get("l1_pnl") is None:
                    p["l1_pnl"] = last[-1][1] if last else 0.0
        done = True
    if done:
        D["status"] = "done"
        ev = rj(os.path.join(DIR, "eval.json"), {}) or {}
        plan = c["plan"]
        for name, key, j in (("hold", "pnl", 0), ("L1", "l1_pnl", 1), ("wild", "pnl", 0), ("pm", "pnl", 0), ("qqq", "pnl", 0)):
            use = {tk: p for tk, p in traded.items()
                   if (name == "pm") == bool(p.get("pm")) and (name != "wild" or p.get("wild"))
                   and (name != "qqq" or tk == "QQQ")}
            # "qqq": the whole size on QQQ -- lots x number of tickers, so its risk matches "hold"
            mult = lots * (len(c["tickers"]) if name == "qqq" else 1)
            day_pnl = sum(p[key] for p in use.values()) * mult
            # the day's lowest COMBINED open P&L (marks are taken together for every ticker)
            low = min([sum(m[tk][j] for tk in use if tk in m) * mult for m in D["marks"] if isinstance(m, dict)] + [0.0])
            track_day(ev, name, plan, day, day_pnl, low, bool(use), None)
        ev["updated"] = now.strftime("%Y-%m-%d %H:%M")
        ev["lots"] = lots
        wj(os.path.join(DIR, "eval.json"), ev)
        print(f"condor practice {day} done: " + ", ".join(f"{tk} ${p['pnl']:+.0f}" for tk, p in traded.items()) + f" x{lots}")
    D["updated"] = now.strftime("%H:%M:%S")
    wj(dpath, D)
    wj(os.path.join(DIR, "history.json"), hist)
    idx = sorted(os.path.basename(p)[:10] for p in glob.glob(os.path.join(DIR, "days", "*.json")))
    wj(os.path.join(DIR, "index.json"), dict(days=idx))


def status():
    ev = rj(os.path.join(DIR, "eval.json"), {}) or {}
    for name in ("hold", "L1", "wild", "pm", "qqq"):
        for a in (ev.get(name) or {}).get("attempts", []):
            tot = a["equity"] - 50000
            print(f"{name:8} attempt {a['n']}: {a['status']:8} from {a['start']} | equity {a['equity']:,.0f} (total {tot:+,.0f}) "
                  f"floor {a['floor']:,.0f} best day {a['best']:+,.0f} days {sum(d['traded'] for d in a['days'])}")


if __name__ == "__main__":
    if "--seed" in sys.argv:
        seed()
    elif "--status" in sys.argv:
        status()
    else:
        run()

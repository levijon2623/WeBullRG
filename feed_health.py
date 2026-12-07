"""
feed_health.py -- data-feed health for the viewer's red banner (user, 2026-12-07). Read-only: it never touches the bot,
Webull or any order path; it reads the bot's journal and live/ files and writes live/feed_health.json.

Why: the Webull US_OPTION market-data subscription is monthly. It lapsed 11-01 and again 12-07 (91k subscribe
rejections by 13:54), and both times it surfaced only through side effects (no option quotes, no am implied-move band,
the practice condor skipping). After renewing, the running bot keeps getting 403 until `systemctl restart cleanbot`.

CHECKS (every 2 min, cleanbot-feedhealth.timer)
  subs    the bot's journal shows Webull MARKET_DATA_NOT_SUBSCRIBED in the last 10 min (any hour: the 12-07 lapse
          began 04:00 ET) -> ALERT "renew <category> in Webull, then restart cleanbot"
  quotes  in the session (trading day, 09:35 -> close), no SPY / QQQ option in live/state.json chains has a bid or
          ask -> ALERT
  band    trading day, 09:45 -> close, live/implied_move.json has no SPY am band for today -> WARN (practice condor and
          the band pills skip the day)
OUTPUT  live/feed_health.json {ts, updated, items: [{key, level, msg, since}]}; `since` = first run that saw it.
        flow_viewer.html pollBeat shows the items in the #botStall banner (ignored when the file is > 10 min old).

    python feed_health.py            (one pass; the timer runs it)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import time
from zoneinfo import ZoneInfo

import market_calendar as MC

ROOT = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(ROOT, "live")
OUT = os.path.join(LIVE, "feed_health.json")
NY = ZoneInfo("America/New_York")
WINDOW_MIN = 10


def rj(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def journal_hits(unit, since, needle):
    try:
        r = subprocess.run(["journalctl", "-u", unit, "--since", since, "--no-pager", "-o", "cat"],
                           capture_output=True, text=True, timeout=90)
    except Exception:
        return None
    return [ln for ln in r.stdout.splitlines() if needle in ln]


def check(now):
    items = []
    today, mod = now.date(), now.hour * 60 + now.minute
    trading = MC.is_trading_day(today)
    session = trading and 9 * 60 + 35 <= mod < MC.close_mod(today)

    hits = journal_hits("cleanbot", f"-{WINDOW_MIN}min", "NOT_SUBSCRIBED")
    if hits:
        cats = sorted(set(re.findall(r"subscribe to (US_[A-Z_]+)", " ".join(hits[-200:])))) or ["market data"]
        items.append(dict(key="subs", level="alert",
                          msg=f"WEBULL {'/'.join(cats)} DATA NOT SUBSCRIBED — {len(hits):,} subscribe rejections in "
                              f"{WINDOW_MIN} min. Renew it in Webull, then restart cleanbot (the running bot keeps "
                              f"the old permission)"))
    elif hits is None:
        items.append(dict(key="journal", level="warn", msg="feed check could not read the bot's journal"))

    if session:
        st = rj(os.path.join(LIVE, "state.json")) or {}
        ch = st.get("chains") or {}
        rows = [r for tk in ("SPY", "QQQ") for r in (ch.get(tk) or []) if isinstance(r, dict)]
        if not any((r.get("bid") or 0) > 0 or (r.get("ask") or 0) > 0 for r in rows):
            items.append(dict(key="quotes", level="alert",
                              msg="NO OPTION QUOTES in the bot's SPY / QQQ chains — option rules, stops and the "
                                  "implied-move band are blind"))

    if trading and 9 * 60 + 45 <= mod < MC.close_mod(today):
        im = rj(os.path.join(LIVE, "implied_move.json")) or {}
        if ((im.get("SPY") or {}).get("am") or {}).get("session") != today.isoformat():
            items.append(dict(key="band", level="warn",
                              msg="NO AM IMPLIED-MOVE BAND TODAY — the practice condor and the band pills skip the day"))
    return items


def main():
    now = dt.datetime.now(NY)
    prev = {i["key"]: i.get("since") for i in ((rj(OUT) or {}).get("items") or [])}
    items = check(now)
    for i in items:
        i["since"] = prev.get(i["key"]) or now.strftime("%H:%M")
    out = dict(ts=time.time(), updated=now.strftime("%Y-%m-%d %H:%M:%S"), items=items)
    os.makedirs(LIVE, exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, OUT)
    print(f"{out['updated']} {len(items)} item(s): " + "; ".join(i["key"] for i in items))


if __name__ == "__main__":
    main()

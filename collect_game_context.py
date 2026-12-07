"""
collect_game_context.py -- game-state timelines for the Probability Expansion study (user, 2026-12-06). LOCAL ONLY.

Public, read-only sources, no keys (see memory cleanbot-game-context-data):
  MLB  statsapi.mlb.com: schedule per US date -> gamePk (gameDate == Polymarket gameStartTime), then
       /api/v1.1/game/{gamePk}/feed/live -> every plate appearance with UTC start/end time (ms), inning, half,
       event, outs, score.                                                     -> _polymarket_cache/context_mlb.jsonl
  NHL  ESPN site API: scoreboard per US date -> event id, then summary -> every play with `wallclock` (seconds),
       period, clock, type, scoring flag, score, strength.                    -> _polymarket_cache/context_nhl.jsonl
       (the NHL's own api-web play-by-play has no wall clock, so it can't be lined up with prices.)

Games: every id in trades_all.jsonl (>= $200k, a team priced 40-59c at the start) for MLB and NHL. Matched by
start time (+-90 min) and team names; unmatched games are logged. Resumable.

    python collect_game_context.py mlb
    python collect_game_context.py nhl
    python collect_game_context.py nba | nfl | cfb | wnba   (ESPN; exact school / nickname match)
    python collect_game_context.py events mlb nfl cfb   (injury / penalty / pitching-change / timeout events)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request

OUT = "_polymarket_cache"
UA = {"User-Agent": "research-client/0.1"}
RATE = 4.0
_last = [0.0]
STATS = {"req": 0, "err": 0}


def get(url):
    for att in range(5):
        wait = _last[0] + 1.0 / RATE - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        STATS["req"] += 1
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as ex:
            if ex.code == 404:
                return None
            time.sleep(2 ** att)
        except Exception:
            time.sleep(2 ** att)
    STATS["err"] += 1
    return None


def iso_ts(s):
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s += ":00"
    return dt.datetime.fromisoformat(s.replace(" ", "T")).timestamp()


def study_games(league):
    want = set()
    for line in open(os.path.join(OUT, "trades_all.jsonl")):
        r = json.loads(line)
        if r["league"] == league:
            want.add(r["id"])
    rows = [json.loads(line) for line in open(os.path.join(OUT, "markets.jsonl"))]
    return [m for m in rows if m["id"] in want]


def done(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(line)["id"] for line in open(path) if line.strip()}


def name_score(outcome, full):
    """2 = one name contains the other; 1 = same last word (not for ambiguous ones like Sox); 0 = no match."""
    o, f = outcome.lower().strip(), (full or "").lower().strip()
    if not o or not f:
        return 0
    if o in f or f in o:
        return 2
    last = o.split()[-1]
    return 1 if last == f.split()[-1] and last not in ("sox", "jays") else 0


def name_match(outcome, full):
    return name_score(outcome, full) > 0


def side_of(outs, team):
    sc = [name_score(o, team) for o in outs]
    return sc.index(max(sc)) if max(sc) > 0 and sc.count(max(sc)) == 1 else None


def us_date(m):
    return (dt.datetime.fromtimestamp(iso_ts(m["gameStartTime"]), dt.timezone.utc) - dt.timedelta(hours=5)).date()


def run(league, schedule_fn, match_fn, timeline_fn, path):
    games = [m for m in study_games(league) if m["id"] not in done(path)]
    print(f"{league}: {len(games)} games to collect", flush=True)
    by_date = {}
    for m in games:
        by_date.setdefault(us_date(m), []).append(m)
    n_ok = n_miss = 0
    with open(path, "a") as f, open(os.path.join(OUT, f"context_{league.lower()}_unmatched.txt"), "a") as fu:
        for i, (d, ms) in enumerate(sorted(by_date.items()), 1):
            sched = schedule_fn(d)
            for m in ms:
                g = match_fn(m, sched)
                if g is None:
                    n_miss += 1
                    fu.write(f"{m['id']}\t{m['gameStartTime']}\t{m['question']}\n")
                    continue
                row = timeline_fn(m, g)
                if row is None:
                    n_miss += 1
                    fu.write(f"{m['id']}\t{m['gameStartTime']}\t{m['question']}\tNO-FEED\n")
                    continue
                f.write(json.dumps(row) + "\n")
                n_ok += 1
            f.flush()
            if i % 25 == 0 or i == len(by_date):
                print(f"  dates {i}/{len(by_date)}  ok {n_ok}  unmatched {n_miss}  {STATS}", flush=True)


# ---------------------------------------------------------------- MLB
def mlb_schedule(d):
    r = get(f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&startDate={d - dt.timedelta(days=1)}"
            f"&endDate={d + dt.timedelta(days=1)}")
    return [g for x in (r or {}).get("dates", []) for g in x["games"]]


def mlb_match(m, sched):
    t0, outs = iso_ts(m["gameStartTime"]), json.loads(m["outcomes"])
    cands = []
    for g in sched:
        home, away = g["teams"]["home"]["team"]["name"], g["teams"]["away"]["team"]["name"]
        if all(any(name_match(o, t) for t in (home, away)) for o in outs):
            cands.append((abs(iso_ts(g["gameDate"]) - t0), g))
    near = [c for c in cands if c[0] <= 90 * 60]
    if near:
        return min(near, key=lambda c: c[0])[1]
    far = [c for c in cands if c[0] <= 6 * 3600]          # Polymarket gameStartTime can be hours off (12-06)
    return far[0][1] if len(far) == 1 else None


def mlb_timeline(m, g):
    f = get(f"https://statsapi.mlb.com/api/v1.1/game/{g['gamePk']}/feed/live")
    if not f:
        return None
    home, away = g["teams"]["home"]["team"]["name"], g["teams"]["away"]["team"]["name"]
    outs = json.loads(m["outcomes"])
    plays = []
    for p in f["liveData"]["plays"]["allPlays"]:
        a, r = p["about"], p["result"]
        if not a.get("startTime"):
            continue
        plays.append([round(iso_ts(a["startTime"]), 3), round(iso_ts(a["endTime"]), 3) if a.get("endTime") else None,
                      a["inning"], a["isTopInning"], r.get("event"), p.get("count", {}).get("outs"),
                      r.get("awayScore"), r.get("homeScore"), a.get("isScoringPlay")])
    return dict(id=m["id"], league="MLB", gamePk=g["gamePk"], gameDate=g["gameDate"], home=home, away=away,
                home_oi=side_of(outs, home),
                status=g["status"].get("detailedState"),
                cols=["start", "end", "inning", "top", "event", "outs", "away", "home", "scoring"], plays=plays)


# ---------------------------------------------------------------- NHL (ESPN)
def nhl_schedule(d):
    out = []
    for dd in (d - dt.timedelta(days=1), d, d + dt.timedelta(days=1)):
        r = get(f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates={dd:%Y%m%d}")
        out += (r or {}).get("events", [])
    return out


def nhl_teams(ev):
    c = ev["competitions"][0]["competitors"]
    return {x["homeAway"]: x["team"]["displayName"] for x in c}


def nhl_match(m, sched):
    t0, outs = iso_ts(m["gameStartTime"]), json.loads(m["outcomes"])
    cands = []
    for ev in sched:
        tm = nhl_teams(ev)
        if all(any(name_match(o, t) for t in tm.values()) for o in outs):
            cands.append((abs(iso_ts(ev["date"]) - t0), ev))
    near = [c for c in cands if c[0] <= 90 * 60]
    if near:
        return min(near, key=lambda c: c[0])[1]
    far = [c for c in cands if c[0] <= 6 * 3600]          # Polymarket gameStartTime can be hours off (12-06)
    return far[0][1] if len(far) == 1 else None


def nhl_timeline(m, ev):
    s = get(f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary?event={ev['id']}")
    if not s or not s.get("plays"):
        return None
    tm, outs = nhl_teams(ev), json.loads(m["outcomes"])
    plays = []
    for p in s["plays"]:
        if not p.get("wallclock"):
            continue
        plays.append([iso_ts(p["wallclock"]), p.get("period", {}).get("number"), p.get("clock", {}).get("displayValue"),
                      (p.get("type") or {}).get("text"), bool(p.get("scoringPlay")), p.get("awayScore"),
                      p.get("homeScore"), (p.get("strength") or {}).get("text")])
    return dict(id=m["id"], league="NHL", espn_id=ev["id"], date=ev["date"], home=tm.get("home"), away=tm.get("away"),
                home_oi=side_of(outs, tm.get("home", "")),
                cols=["wallclock", "period", "clock", "type", "scoring", "away", "home", "strength"], plays=plays)


# ---------------------------------------------------------------- NBA / NFL / CFB / WNBA (ESPN)
ESPN = {"NBA": ("basketball/nba", ""), "NFL": ("football/nfl", ""), "WNBA": ("basketball/wnba", ""),
        "CFB": ("football/college-football", "&groups=80&limit=400"),
        "MLB": ("baseball/mlb", "")}     # MLB timelines come from statsapi; ESPN MLB is used only for win probability


def espn_schedule_fn(league):
    path, extra = ESPN[league]

    def sched(d):
        out = []
        for dd in (d - dt.timedelta(days=1), d, d + dt.timedelta(days=1)):
            r = get(f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard?dates={dd:%Y%m%d}{extra}")
            out += (r or {}).get("events", [])
        return out
    return sched


def norm(x):
    import unicodedata
    return "".join(ch for ch in unicodedata.normalize("NFKD", x.lower()) if not unicodedata.combining(ch)).replace(" ", "")


def espn_names(c):
    t = c["team"]
    return {x.lower() for x in (t.get("location"), t.get("name"), t.get("shortDisplayName"), t.get("displayName"),
                                t.get("abbreviation")) if x}


def espn_side(outcome, comps):
    """Index of the competitor whose name fields EQUAL the outcome (school or nickname); None if not unique."""
    o = norm(outcome)                                   # "PortlandFire" == "Portland Fire", "San Jose" == "San Jose"
    hits = [i for i, c in enumerate(comps) if o in {norm(x) for x in espn_names(c)}]
    if not hits and len(o) >= 6:                       # truncated school names ("Bowling" -> Bowling Green)
        hits = [i for i, c in enumerate(comps) if any(norm(x).startswith(o) for x in espn_names(c))]
    return hits[0] if len(hits) == 1 else None


def espn_match(m, sched):
    t0, outs = iso_ts(m["gameStartTime"]), json.loads(m["outcomes"])
    cands = []
    for ev in sched:
        comps = ev["competitions"][0]["competitors"]
        sides = [espn_side(o, comps) for o in outs]
        if None not in sides and sides[0] != sides[1]:
            cands.append((abs(iso_ts(ev["date"]) - t0), ev))
    near = [c for c in cands if c[0] <= 90 * 60]
    if near:
        return min(near, key=lambda c: c[0])[1]
    far = [c for c in cands if c[0] <= 6 * 3600]          # Polymarket gameStartTime can be hours off (12-06)
    return far[0][1] if len(far) == 1 else None


def espn_timeline_fn(league):
    path, _ = ESPN[league]

    def timeline(m, ev):
        s = get(f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary?event={ev['id']}")
        if not s:
            return None
        raw = s.get("plays") or [p for d in (s.get("drives") or {}).get("previous", []) for p in d.get("plays", [])]
        if not raw:
            return None
        comps, outs = ev["competitions"][0]["competitors"], json.loads(m["outcomes"])
        home = next(c for c in comps if c["homeAway"] == "home")
        away = next(c for c in comps if c["homeAway"] == "away")
        home_oi = next((i for i, o in enumerate(outs) if espn_side(o, [home]) == 0), None)
        plays = []
        for p in raw:
            if not p.get("wallclock"):
                continue
            plays.append([iso_ts(p["wallclock"]), (p.get("period") or {}).get("number"),
                          (p.get("clock") or {}).get("displayValue"), (p.get("type") or {}).get("text"),
                          bool(p.get("scoringPlay")), p.get("awayScore"), p.get("homeScore"),
                          ((p.get("start") or {}).get("down"), (p.get("start") or {}).get("yardsToEndzone"),
                           ((p.get("start") or {}).get("team") or {}).get("id")) if league in ("NFL", "CFB") else None])
        return dict(id=m["id"], league=league, espn_id=ev["id"], date=ev["date"], home=home["team"]["displayName"],
                    away=away["team"]["displayName"], home_oi=home_oi, home_team_id=home["team"]["id"],
                    cols=["wallclock", "period", "clock", "type", "scoring", "away", "home", "fb_down_yte_team"],
                    plays=plays)
    return timeline


# ---------------------------------------------------------------- non-scoring catalysts (user 12-06: injuries, penalties)
def events_mlb(c):
    """Action events between pitches: pitching_substitution, game_advisory (injury / delay text), mound_visit, ..."""
    f = get(f"https://statsapi.mlb.com/api/v1.1/game/{c['gamePk']}/feed/live")
    if not f:
        return None
    out = []
    for p in f["liveData"]["plays"]["allPlays"]:
        top = p["about"]["isTopInning"]
        for e in p.get("playEvents", []):
            if e.get("type") != "action" or not e.get("startTime"):
                continue
            d = e.get("details") or {}
            out.append([round(iso_ts(e["startTime"]), 3), d.get("eventType") or d.get("event"), top,
                        (d.get("description") or "")[:140]])
    return out


def events_espn(c, path):
    """Plays whose text mentions an injury or a penalty (incl. declined / offsetting), plus timeouts."""
    import re
    s = get(f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary?event={c['espn_id']}")
    if not s:
        return None
    raw = s.get("plays") or [p for d in (s.get("drives") or {}).get("previous", []) for p in d.get("plays", [])]
    out = []
    for p in raw:
        txt, typ = p.get("text") or "", (p.get("type") or {}).get("text") or ""
        kinds = [k for k, pat in (("injury", r"injur"), ("penalty", r"penalt"), ("timeout", r"timeout"))
                 if re.search(pat, txt + " " + typ, re.I)]
        if kinds and p.get("wallclock"):
            out.append([iso_ts(p["wallclock"]), "+".join(kinds), typ, txt[:160], (p.get("team") or {}).get("id")])
    comps = (((s.get("header") or {}).get("competitions") or [{}])[0]).get("competitors") or []
    home = next((x.get("id") or (x.get("team") or {}).get("id") for x in comps if x.get("homeAway") == "home"), None)
    return out, home


def stage_events(league):
    src = os.path.join(OUT, f"context_{league}.jsonl")
    path = os.path.join(OUT, f"events_{league}.jsonl")
    have = done(path)
    rows = [json.loads(line) for line in open(src)]
    rows = [r for r in rows if r["id"] not in have]
    print(f"events {league}: {len(rows)} games", flush=True)
    with open(path, "a") as f:
        for i, c in enumerate(rows, 1):
            if league == "mlb":
                ev, home_id = events_mlb(c), None
            else:
                r = events_espn(c, ESPN[league.upper()][0] if league != "nhl" else "hockey/nhl")
                ev, home_id = r if r else (None, None)
            if ev is not None:
                f.write(json.dumps(dict(id=c["id"], league=league.upper(), cols=["ts", "kind", "detail", "text", "team_id"],
                                        home_team_id=home_id, events=ev)) + "\n")
            if i % 200 == 0 or i == len(rows):
                f.flush()
                print(f"  {i}/{len(rows)}  {STATS}", flush=True)


# ---------------------------------------------------------------- ESPN's own in-game win probability (user 12-07)
def wp_series(path, espn_id):
    """[[wallclock_ts, home_win_pct, tie_pct]] -- ESPN's model after each play, timed by the play's wallclock."""
    s = get(f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary?event={espn_id}")
    if not s:
        return None
    raw = s.get("plays") or [p for d in (s.get("drives") or {}).get("previous", []) for p in d.get("plays", [])]
    ids = {str(p.get("id")): iso_ts(p["wallclock"]) for p in raw if p.get("wallclock") and p.get("id")}
    return [[ids[str(w.get("playId"))], w.get("homeWinPercentage"), w.get("tiePercentage")]
            for w in (s.get("winprobability") or []) if str(w.get("playId")) in ids]


def stage_winprob(league):
    L = league.upper()
    path = os.path.join(OUT, f"winprob_{league}.jsonl")
    have = done(path)
    n_ok = n_miss = 0
    with open(path, "a") as f:
        if L != "MLB":
            rows = [json.loads(line) for line in open(os.path.join(OUT, f"context_{league}.jsonl"))]
            rows = [r for r in rows if r["id"] not in have and r.get("espn_id")]
            print(f"winprob {L}: {len(rows)} games", flush=True)
            for i, c in enumerate(rows, 1):
                wp = wp_series(ESPN[L][0], c["espn_id"])
                if wp:
                    f.write(json.dumps(dict(id=c["id"], league=L, espn_id=c["espn_id"], home_oi=c["home_oi"], wp=wp)) + "\n")
                    n_ok += 1
                else:
                    n_miss += 1
                if i % 200 == 0 or i == len(rows):
                    f.flush()
                    print(f"  {i}/{len(rows)} ok {n_ok} empty {n_miss}  {STATS}", flush=True)
            return
        games = [m for m in study_games("MLB") if m["id"] not in have]
        print(f"winprob MLB: {len(games)} games", flush=True)
        by_date = {}
        for m in games:
            by_date.setdefault(us_date(m), []).append(m)
        sched_fn = espn_schedule_fn("MLB")
        for i, (d, ms) in enumerate(sorted(by_date.items()), 1):
            sched = sched_fn(d)
            for m in ms:
                ev = espn_match(m, sched)
                if ev is None:
                    n_miss += 1
                    continue
                comps, outs = ev["competitions"][0]["competitors"], json.loads(m["outcomes"])
                home = next(c for c in comps if c["homeAway"] == "home")
                home_oi = next((k for k, o in enumerate(outs) if espn_side(o, [home]) == 0), None)
                wp = wp_series("baseball/mlb", ev["id"])
                if wp and home_oi is not None:
                    f.write(json.dumps(dict(id=m["id"], league="MLB", espn_id=ev["id"], home_oi=home_oi, wp=wp)) + "\n")
                    n_ok += 1
                else:
                    n_miss += 1
            f.flush()
            if i % 50 == 0 or i == len(by_date):
                print(f"  dates {i}/{len(by_date)} ok {n_ok} missing {n_miss}  {STATS}", flush=True)


# ---------------------------------------------------------------- sportsbook lines from ESPN pickcenter (user 12-07)
def odds_row(path, espn_id):
    """ESPN summary `pickcenter`: one entry per provider (DraftKings so far), one line, no open/close history."""
    s = get(f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary?event={espn_id}")
    if not s:
        return None
    out = []
    for p in s.get("pickcenter") or []:
        h, a = p.get("homeTeamOdds") or {}, p.get("awayTeamOdds") or {}
        out.append(dict(provider=(p.get("provider") or {}).get("name"), details=p.get("details"),
                        spread=p.get("spread"), over_under=p.get("overUnder"),
                        over_odds=p.get("overOdds"), under_odds=p.get("underOdds"),
                        home_ml=h.get("moneyLine"), away_ml=a.get("moneyLine"),
                        home_spread_odds=h.get("spreadOdds"), away_spread_odds=a.get("spreadOdds"),
                        home_fav=h.get("favorite"), away_fav=a.get("favorite")))
    return out


def stage_odds(league):
    """-> odds_{league}.jsonl: {id, league, espn_id, home_oi, lines: [...]} (lines may be [] -- recorded as checked)."""
    L = league.upper()
    path = os.path.join(OUT, f"odds_{league}.jsonl")
    have = done(path)
    if L == "MLB":
        src, espn_path = os.path.join(OUT, "winprob_mlb.jsonl"), "baseball/mlb"
    else:
        src, espn_path = os.path.join(OUT, f"context_{league}.jsonl"), ("hockey/nhl" if L == "NHL" else ESPN[L][0])
    rows = [json.loads(line) for line in open(src)]
    rows = [r for r in rows if r["id"] not in have and r.get("espn_id")]
    print(f"odds {L}: {len(rows)} games", flush=True)
    n_lines = 0
    with open(path, "a") as f:
        for i, c in enumerate(rows, 1):
            lines = odds_row(espn_path, c["espn_id"])
            if lines is not None:
                f.write(json.dumps(dict(id=c["id"], league=L, espn_id=c["espn_id"], home_oi=c.get("home_oi"),
                                        lines=lines)) + "\n")
                n_lines += bool(lines)
            if i % 200 == 0 or i == len(rows):
                f.flush()
                print(f"  {i}/{len(rows)} with a line {n_lines}  {STATS}", flush=True)


if __name__ == "__main__":
    lg = sys.argv[1].lower()
    if lg == "events":
        for L in sys.argv[2:]:
            stage_events(L)
    elif lg == "winprob":
        for L in sys.argv[2:]:
            stage_winprob(L)
    elif lg == "odds":
        for L in sys.argv[2:]:
            stage_odds(L)
    elif lg == "mlb":
        run("MLB", mlb_schedule, mlb_match, mlb_timeline, os.path.join(OUT, "context_mlb.jsonl"))
    elif lg == "nhl":
        run("NHL", nhl_schedule, nhl_match, nhl_timeline, os.path.join(OUT, "context_nhl.jsonl"))
    elif lg.upper() in ESPN:
        L = lg.upper()
        run(L, espn_schedule_fn(L), espn_match, espn_timeline_fn(L), os.path.join(OUT, f"context_{lg}.jsonl"))

"""
collect_polymarket_games.py -- public Polymarket game data for the Probability Expansion study (user, 2026-12-06).

Read-only, public endpoints, no keys. Three resumable stages, all output in _polymarket_cache/ (git-ignored):

  markets  Gamma /markets, closed moneyline markets per league, in weekly endDate windows (offset paging caps at
           2100; keyset paging 500s on endDate ties) -> markets.jsonl
  prices   CLOB /prices-history, one request per team, window = gameStartTime - 1h .. + 6h, fidelity 1 minute
           -> prices.jsonl (one line per game, both teams' [t, p] series)
  trades   Data API /v2/trades (v1 retired) for a validation sample: 50 games per league spread evenly over the
           years each league exists (volume >= $5k), newest-first with `cursor`, stopping before the window
           (the endpoint ignores time filters) -> trades.jsonl. Answers: does the per-minute series miss the
           quick spikes that would fill a resting sell?

Facts this relies on (checked 2026-12-06, see memory cleanbot-polymarket-data): page size capped at 100;
sports_market_types=moneyline filter honoured; /v2/trades filters by `condition`, and silently ignores time/sort params.

    python collect_polymarket_games.py markets
    python collect_polymarket_games.py prices      (~2 requests per game, resumable)
    python collect_polymarket_games.py trades
    python collect_polymarket_games.py trades_all   (every >= $200k game with a 40-59c team; resumable)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

OUT = "_polymarket_cache"
G, C, D = "https://gamma-api.polymarket.com", "https://clob.polymarket.com", "https://data-api.polymarket.com"
UA = {"User-Agent": "research-client/0.1"}
LEAGUES = {"NBA": 745, "NFL": 450, "CFB": 100351, "NHL": 899, "MLB": 100381, "WNBA": 100254}
PRE, POST = 3600, 6 * 3600
RATE = 5.0                      # requests per second, all threads together
_lock, _last = threading.Lock(), [0.0]
STATS = defaultdict(int)


def get(base, path, **q):
    url = base + path + ("?" + urllib.parse.urlencode(q) if q else "")
    for att in range(6):
        with _lock:
            wait = _last[0] + 1.0 / RATE - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        STATS["req"] += 1
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as ex:
            if ex.code == 429 or ex.code >= 500:
                STATS[f"http{ex.code}"] += 1
                time.sleep(min(60, 2 ** att * 2))
                continue
            return {"_err": ex.code}
        except Exception:
            STATS["neterr"] += 1
            time.sleep(min(60, 2 ** att * 2))
    return {"_err": "retries"}


def ts(s):
    s = s.replace("Z", "+00:00")
    if s.endswith("+00"):
        s += ":00"
    return int(dt.datetime.fromisoformat(s.replace(" ", "T")).timestamp())


def done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def window(tag, lo, hi, mtype="moneyline"):
    """All closed moneyline markets with endDate in [lo, hi), offset-paged (offset cap 2100 -> split the window).
    Keyset paging was dropped: it returns HTTP 500 at blocks of 98+ markets sharing one endDate (NFL 2026-02-22,
    hypothetical Super Bowl matchups)."""
    out, off = [], 0
    while True:
        r = get(G, "/markets", tag_id=tag, closed="true", sports_market_types=mtype, limit=100, offset=off,
                order="endDate", ascending="true", end_date_min=lo.strftime("%Y-%m-%dT%H:%M:%SZ"),
                end_date_max=hi.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if isinstance(r, dict):
            if off >= 2000 and hi - lo > dt.timedelta(hours=2):
                mid = lo + (hi - lo) / 2
                return window(tag, lo, mid, mtype) + window(tag, mid, hi, mtype)
            print("  ERR", tag, lo, hi, off, r, flush=True)
            STATS["window_err"] += 1
            return out
        out += r
        if len(r) < 100:
            return out
        off += 100


def stage_markets():
    path = os.path.join(OUT, "markets.jsonl")
    keep = ("id", "conditionId", "question", "outcomes", "outcomePrices", "clobTokenIds", "gameStartTime", "endDate",
            "volume", "feesEnabled", "feeType", "feeSchedule", "sportsMarketType", "closedTime", "negRisk")
    n_all = 0
    first, last = dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc), dt.datetime.now(dt.timezone.utc)
    with open(path, "w") as f:
        for lg, tag in LEAGUES.items():
            seen, lo = set(), first
            while lo < last:
                hi = lo + dt.timedelta(days=7)
                for m in window(tag, lo, hi):
                    if m.get("sportsMarketType") != "moneyline" or m["id"] in seen:
                        continue
                    seen.add(m["id"])
                    row = {k: m.get(k) for k in keep}
                    row["league"] = lg
                    f.write(json.dumps(row) + "\n")
                lo = hi
            print(f"{lg}: {len(seen)} moneyline markets  requests {STATS['req']}", flush=True)
            n_all += len(seen)
    print(f"markets: {n_all} total, {dict(STATS)}", flush=True)


def games():
    rows = [json.loads(line) for line in open(os.path.join(OUT, "markets.jsonl"))]
    seen, out = set(), []
    for m in rows:
        if m["id"] in seen or not m.get("gameStartTime") or not m.get("clobTokenIds"):
            continue
        if len(json.loads(m["outcomes"] or "[]")) != 2:
            continue
        if m["question"].lower().startswith("will "):    # margin / novelty markets ("Will X beat Y by 3+?")
            continue
        seen.add(m["id"])
        out.append(m)
    return out


def fetch_prices(m):
    t0 = ts(m["gameStartTime"])
    hist = []
    for tok in json.loads(m["clobTokenIds"]):
        r = get(C, "/prices-history", market=tok, startTs=t0 - PRE, endTs=t0 + POST, fidelity=1)
        if not isinstance(r, dict) or "_err" in r:
            return None
        hist.append([[p["t"], p["p"]] for p in r.get("history", [])])
    row = dict(m)
    row.update(t0=t0, hist=hist)
    return row


def stage_prices():
    path = os.path.join(OUT, "prices.jsonl")
    todo = [m for m in games() if m["id"] not in done_ids(path)]
    print(f"prices: {len(todo)} games to fetch", flush=True)
    t_start, n_ok, n_bad = time.time(), 0, 0
    with open(path, "a") as f, ThreadPoolExecutor(4) as ex:
        for i, row in enumerate(ex.map(fetch_prices, todo), 1):
            if row is None:
                n_bad += 1
            else:
                f.write(json.dumps(row) + "\n")
                n_ok += 1
            if i % 250 == 0 or i == len(todo):
                f.flush()
                el = time.time() - t_start
                print(f"  {i}/{len(todo)} ok {n_ok} failed {n_bad}  {el / 60:.1f} min, eta "
                      f"{el / i * (len(todo) - i) / 60:.0f} min  {dict(STATS)}", flush=True)


def fetch_trades(m):
    t0 = ts(m["gameStartTime"])
    lo, hi, cur, trades, pages = t0 - PRE, t0 + POST, None, [], 0
    while pages < 400:
        q = dict(condition=m["conditionId"], limit=500)
        if cur:
            q["cursor"] = cur
        r = get(D, "/v2/trades", **q)
        if not isinstance(r, dict) or "_err" in r:
            return None
        data = r.get("data", [])
        pages += 1
        trades += [[t["timestamp"], t["price"], t["size"], t["side"], t["outcome_index"], t["transaction_hash"]]
                   for t in data if lo <= t["timestamp"] <= hi]
        pg = r.get("pagination", {})
        if not data or not pg.get("has_more") or data[-1]["timestamp"] < lo:
            break
        cur = pg.get("next_cursor")
    return dict(id=m["id"], league=m["league"], t0=t0, gameStartTime=m["gameStartTime"], volume=m["volume"],
                pages=pages, capped=pages >= 400, trades=sorted({tuple(t) for t in trades}))


def stage_trades_all():
    """Trades for every game >= $200k with a team priced 40-59c at the start (all months; the even months are
    collected here but only read by a locked check)."""
    path = os.path.join(OUT, "trades_all.jsonl")
    have = done_ids(path)
    want = set()
    for line in open(os.path.join(OUT, "prices.jsonl")):
        g = json.loads(line)
        if float(g["volume"] or 0) < 2e5 or not all(g["hist"]):
            continue
        tips = [[p for t, p in h if t <= g["t0"]] for h in g["hist"]]
        if all(tips) and any(0.40 <= tp[-1] < 0.60 for tp in tips):
            want.add(g["id"])
    todo = [m for m in games() if m["id"] in want and m["id"] not in have]
    print(f"trades_all: {len(want)} games wanted, {len(todo)} to fetch", flush=True)
    t_start, n_bad = time.time(), 0
    with open(path, "a") as f, ThreadPoolExecutor(3) as ex:
        for i, row in enumerate(ex.map(fetch_trades, todo), 1):
            if row is None:
                n_bad += 1
            else:
                f.write(json.dumps(row) + "\n")
            if i % 100 == 0 or i == len(todo):
                f.flush()
                el = time.time() - t_start
                print(f"  {i}/{len(todo)} failed {n_bad}  {el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.0f} min"
                      f"  {dict(STATS)}", flush=True)


def stage_trades():
    path = os.path.join(OUT, "trades.jsonl")
    have = done_ids(path)
    rng = random.Random(20261206)
    pool = defaultdict(lambda: defaultdict(list))
    for m in games():
        if float(m.get("volume") or 0) >= 5e3:
            pool[m["league"]][m["gameStartTime"][:4]].append(m)
    picks = []
    for lg, years in pool.items():
        yrs = sorted(years)
        quota = {y: 50 // len(yrs) + (1 if i < 50 % len(yrs) else 0) for i, y in enumerate(yrs)}
        for y in yrs:
            picks += rng.sample(years[y], min(quota[y], len(years[y])))
        print(f"trades sample {lg}: " + ", ".join(f"{y} {min(quota[y], len(years[y]))}" for y in yrs), flush=True)
    picks = [m for m in picks if m["id"] not in have]
    with open(path, "a") as f:
        for i, m in enumerate(picks, 1):
            t0 = m and ts(m["gameStartTime"])
            lo, hi, cur, trades, pages = t0 - PRE, t0 + POST, None, [], 0
            while pages < 400:
                q = dict(condition=m["conditionId"], limit=500)
                if cur:
                    q["cursor"] = cur
                r = get(D, "/v2/trades", **q)
                if not isinstance(r, dict) or "_err" in r:
                    break
                data = r.get("data", [])
                pages += 1
                trades += [[t["timestamp"], t["price"], t["size"], t["side"], t["outcome_index"], t["transaction_hash"]]
                           for t in data if lo <= t["timestamp"] <= hi]
                pg = r.get("pagination", {})
                if not data or not pg.get("has_more") or data[-1]["timestamp"] < lo:
                    break
                cur = pg.get("next_cursor")
            trades = sorted({tuple(t) for t in trades})
            f.write(json.dumps(dict(id=m["id"], league=m["league"], t0=t0, gameStartTime=m["gameStartTime"],
                                    volume=m["volume"], pages=pages, trades=trades)) + "\n")
            f.flush()
            print(f"  {i}/{len(picks)} {m['league']} {m['gameStartTime'][:10]} pages {pages} trades {len(trades)}"
                  f"  req {STATS['req']}", flush=True)


# ---------------------------------------------------------------- spreads + totals (user 12-07, Stage 2)
LINE_VMIN = 5000          # lines with less traded are noise (week of 11-23: spreads $31k NBA / $65k NFL per line)


def stage_lines():
    """Closed spread + total markets per league, weekly windows, linked to the game's moneyline by event id
    -> lines.jsonl (overwritten). The moneyline pass is only for the event -> moneyline-id map."""
    path = os.path.join(OUT, "lines.jsonl")
    keep = ("id", "conditionId", "question", "outcomes", "outcomePrices", "clobTokenIds", "line", "gameStartTime",
            "volume", "sportsMarketType", "groupItemTitle", "closedTime", "negRisk")
    first, last = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), dt.datetime.now(dt.timezone.utc)
    n_all = 0
    with open(path, "w") as f:
        for lg, tag in LEAGUES.items():
            ml_of, rows, lo = {}, {}, first
            while lo < last:
                hi = lo + dt.timedelta(days=7)
                for m in window(tag, lo, hi, "moneyline"):
                    ev = (m.get("events") or [{}])[0].get("id")
                    if ev:
                        ml_of.setdefault(ev, m["id"])
                for typ in ("spreads", "totals"):
                    for m in window(tag, lo, hi, typ):
                        if m.get("sportsMarketType") != typ or m["id"] in rows:
                            continue
                        row = {k: m.get(k) for k in keep}
                        row.update(league=lg, event_id=(m.get("events") or [{}])[0].get("id"))
                        rows[m["id"]] = row
                lo = hi
            for row in rows.values():
                row["ml_id"] = ml_of.get(row["event_id"])
                f.write(json.dumps(row) + "\n")
            n_link = sum(1 for r in rows.values() if r["ml_id"])
            print(f"{lg}: {len(rows)} lines ({n_link} linked to a moneyline)  requests {STATS['req']}", flush=True)
            n_all += len(rows)
    print(f"lines: {n_all} total, {dict(STATS)}", flush=True)


def fetch_prices_first(m):
    """Minute prices for the FIRST outcome only (the second is its complement)."""
    t0 = ts(m["gameStartTime"])
    tok = json.loads(m["clobTokenIds"])[0]
    r = get(C, "/prices-history", market=tok, startTs=t0 - PRE, endTs=t0 + POST, fidelity=1)
    if not isinstance(r, dict) or "_err" in r:
        return None
    row = dict(m)
    row.update(t0=t0, hist0=[[p["t"], p["p"]] for p in r.get("history", [])])
    return row


def stage_lines_prices():
    """Minute prices for lines >= LINE_VMIN whose moneyline is a study game (trades_all) -> lines_prices.jsonl."""
    path = os.path.join(OUT, "lines_prices.jsonl")
    have = done_ids(path)
    study = done_ids(os.path.join(OUT, "trades_all.jsonl"))
    todo = []
    for line in open(os.path.join(OUT, "lines.jsonl")):
        m = json.loads(line)
        if (m["ml_id"] in study and m["id"] not in have and m.get("gameStartTime") and m.get("clobTokenIds")
                and float(m.get("volume") or 0) >= LINE_VMIN):
            todo.append(m)
    print(f"lines_prices: {len(todo)} lines to fetch", flush=True)
    t_start, n_ok = time.time(), 0
    with open(path, "a") as f, ThreadPoolExecutor(4) as ex:
        for i, row in enumerate(ex.map(fetch_prices_first, todo), 1):
            if row is not None:
                f.write(json.dumps(row) + "\n")
                n_ok += 1
            if i % 500 == 0 or i == len(todo):
                f.flush()
                el = time.time() - t_start
                print(f"  {i}/{len(todo)} ok {n_ok}  {el / 60:.1f} min, eta {(len(todo) - i) * el / i / 60:.0f} min  {dict(STATS)}",
                      flush=True)


LINE_PRE = 48 * 3600      # pregame volume / entry window for the line trades


def fetch_line_trades(m):
    """Every trade of one spread / total rung from 48 h before the start to +6 h (newest-first paging)."""
    t0 = ts(m["gameStartTime"])
    lo, hi, cur, trades, pages = t0 - LINE_PRE, t0 + POST, None, [], 0
    while pages < 400:
        q = dict(condition=m["conditionId"], limit=500)
        if cur:
            q["cursor"] = cur
        r = get(D, "/v2/trades", **q)
        if not isinstance(r, dict) or "_err" in r:
            return None
        data = r.get("data", [])
        pages += 1
        trades += [[t["timestamp"], t["price"], t["size"], t["side"], t["outcome_index"], t["transaction_hash"]]
                   for t in data if lo <= t["timestamp"] <= hi]
        pg = r.get("pagination", {})
        if not data or not pg.get("has_more") or data[-1]["timestamp"] < lo:
            break
        cur = pg.get("next_cursor")
    row = {k: m.get(k) for k in ("id", "conditionId", "question", "outcomes", "outcomePrices", "line", "gameStartTime",
                                 "volume", "sportsMarketType", "league", "event_id", "ml_id")}
    row.update(t0=t0, pages=pages, capped=pages >= 400, trades=sorted({tuple(t) for t in trades}))
    return row


def stage_lines_trades(months="odd"):
    """Trades for EVERY listed spread / total rung of a study game (trades_all), any volume, so rungs can be selected
    on pregame information only (the >= $5k total-volume filter of lines_prices kept rungs the game moved toward:
    12-07, NBA spread rungs 10+ beyond the main line covered 40% when kept vs 11.5% when dropped).
    months = odd | even (UTC month of the start, games before 2026-12-07) -> lines_trades_{months}.jsonl."""
    path = os.path.join(OUT, f"lines_trades_{months}.jsonl")
    have = done_ids(path) if os.path.exists(path) else set()
    study = done_ids(os.path.join(OUT, "trades_all.jsonl"))
    fwd = dt.date(2026, 12, 7)
    todo = []
    for line in open(os.path.join(OUT, "lines.jsonl")):
        m = json.loads(line)
        if (m["ml_id"] not in study or m["id"] in have or not m.get("gameStartTime")
                or m.get("sportsMarketType") not in ("spreads", "totals")):
            continue
        d = dt.date.fromisoformat(m["gameStartTime"][:10])
        if d < fwd and (d.month % 2 == 1) == (months == "odd"):
            todo.append(m)
    print(f"lines_trades_{months}: {len(todo)} rungs to fetch", flush=True)
    t_start, n_ok = time.time(), 0
    with open(path, "a") as f, ThreadPoolExecutor(4) as ex:
        for i, row in enumerate(ex.map(fetch_line_trades, todo), 1):
            if row is not None:
                f.write(json.dumps(row) + "\n")
                n_ok += 1
            if i % 500 == 0 or i == len(todo):
                f.flush()
                el = time.time() - t_start
                print(f"  {i}/{len(todo)} ok {n_ok}  {el / 60:.1f} min, eta {(len(todo) - i) * el / i / 60:.0f} min  {dict(STATS)}",
                      flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"markets": stage_markets, "prices": stage_prices, "trades": stage_trades, "trades_all": stage_trades_all,
     "lines": stage_lines, "lines_prices": stage_lines_prices,
     "lines_trades": lambda: stage_lines_trades(sys.argv[2] if len(sys.argv) > 2 else "odd")}[sys.argv[1]]()

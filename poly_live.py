"""
poly_live.py -- READ-ONLY producer for poly.html, the Polymarket US BTC Up/Down page (user, 2026-12-12, Phase 1: no keys, no
orders). LOCAL ONLY (Polymarket work is never pushed). Service cleanbot-poly.

FEEDS (all public, no keys)
  Hyperliquid WS  wss://api.hyperliquid.xyz/ws: BTC trades (side B = buyer aggressor) -> per-second price, 1-min OHLC + buy /
                  sell volume (USD), CVD; l2Book -> the order book ladder.
  Coinbase WS     wss://ws-feed.exchange.coinbase.com ticker BTC-USD; Kraken WS v2 wss://ws.kraken.com/v2 ticker BTC/USD.
                  BRTI PROXY = mean of the two latest prices (one if the other is > 10 s stale). Polymarket US settles on CF
                  Benchmarks' BRTI (licensed, no free feed), built from these spot venues.
  Polymarket US   PRIMARY (Phase 2, 12-12): the AUTHENTICATED market-data WebSocket wss://api.polymarket.us/v1/ws/markets
                  (Ed25519-signed handshake with POLYMARKET_KEY / POLYMARKET_SECRET from .env -- read here, never printed or
                  logged; MARKET DATA ONLY, no order endpoint exists in this code): full books (SUBSCRIPTION_TYPE_MARKET_DATA)
                  and trades (SUBSCRIPTION_TYPE_TRADE) for the current + next 5m / 15m BTC windows, re-subscribed as windows
                  roll. FALLBACK: public REST /v1/markets/{slug}/book polling (2 s / 15 s), used only while the WS is down or
                  stale (> 10 s) -- public 5m books 404 often. Slugs cpc-btc-updown-{5m|15m}-YYYY-MM-DD-HHMMz (window START, UTC).
PAPER    poly_paper.Paper (Phase 2): simulated orders against these books / trades / the proxy; requests from serve_viewer
         POST /poly-order -> live/poly/requests/; state + events in live/poly/paper/. NO REAL ORDERS anywhere.
COMPUTED
  STRIKE   per window: mean of the proxy's 1-s prices in the 60 s before the start (the contract: the simple average of 60
           BRTI prices in the last minute before the time) -- "forming" until the start.
  FAIR     P(Up) = Phi( ln(S / K) / (sigma x sqrt(seconds left)) ), sigma = std of the prior 60 1-min proxy log returns / sqrt(60)
           (explore_btc_updown_surface.py: the market sits on this curve; it keeps a few cents in the tails).
  RVOL     1-min Hyperliquid USD volume / the median of the same UTC minute (+-2 min) over the days in lake/bronze/hl-btc-1m.
OUT      live/poly/state.json every 1 s (current values + last 60 s); live/poly/hist.json every 10 s (1-s series 30 min, 1-min
         bars 3 h, each window's mid / fair history). Atomic writes.

    python poly_live.py            (runs forever; cleanbot-poly)
"""
from __future__ import annotations

import bisect
import collections
import datetime as dt
import glob
import json
import math
import os
import statistics as st
import sys
import threading
import time

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import uw_ws_compat  # noqa: E402,F401  (puts the websockets package on the path on the box)
from websockets.sync.client import connect  # noqa: E402

OUT = os.path.join(ROOT, "live", "poly")
HL_LAKE = os.path.join(ROOT, "lake", "bronze", "hl-btc-1m")
PM = "https://gateway.polymarket.us/v1"
H = {"User-Agent": "research-client/1.0", "Accept": "application/json"}
STEPS = {"5m": 300, "15m": 900}
lock = threading.Lock()


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


class S:                                                    # shared state
    hl_px = None; hl_t = 0.0
    cb_px = None; cb_t = 0.0
    kr_px = None; kr_t = 0.0
    hl_book = {"bids": [], "asks": [], "t": 0.0}
    sec = collections.OrderedDict()                         # unix sec -> [proxy, hl]
    bars = collections.OrderedDict()                        # minute start -> [o,h,l,c, vol, buy, sell, n]
    books = {}                                              # slug -> {"bids","asks","t","err"}
    hist_mid = collections.defaultdict(dict)                # slug -> {sec: [mid, fair]}
    errors = collections.Counter()
    msgs = collections.Counter()
    baseline = {}                                           # UTC minute-of-day -> typical USD volume
    baseline_days = 0
    ws_t = 0.0                                              # last Polymarket WS message
    subs = set()                                            # slugs subscribed on the current WS connection
    sub_at = {}                                             # (unused since 12-13 b; kept for state compatibility)
    last_ws_error = None
    last_reconnect = 0.0
    reconnects = 0
    first_book = collections.OrderedDict()                  # slug -> [seconds after the window start, source] (measurement)
    trades_new = collections.defaultdict(list)              # slug -> [(t, up_price)] since the paper step
    pm_trades = collections.defaultdict(lambda: collections.deque(maxlen=40))   # slug -> recent (t, up_price, qty)
    official = {}                                           # slug -> settlementPx (1.0 Up won / 0.0 Down won)
    want_official = set()                                   # ended slugs with open paper positions


def slug_start(slug):
    try:
        return int(dt.datetime.strptime("-".join(slug.split("-")[-4:]), "%Y-%m-%d-%H%Mz")
                   .replace(tzinfo=dt.timezone.utc).timestamp())
    except (ValueError, AttributeError):
        return None


def note_first_book(slug, src, nonempty):
    """when a window's FIRST non-empty book arrived, and from where (12-13: is a slow 5m start Polymarket's or ours?)."""
    if not slug or not nonempty or slug in S.first_book:
        return
    st_ = slug_start(slug)
    if st_ is None:
        return
    S.first_book[slug] = [round(time.time() - st_, 1), src]
    while len(S.first_book) > 30:
        S.first_book.popitem(last=False)


def proxy():
    now = time.time()
    v = [p for p, t in ((S.cb_px, S.cb_t), (S.kr_px, S.kr_t)) if p and now - t <= 10]
    return sum(v) / len(v) if v else None


# ------------------------------------------------------------------ feeds
def ws_loop(name, url, subs, on_msg, ping=None):
    backoff = 2
    while True:
        try:
            with connect(url, open_timeout=20, max_size=None, ping_interval=20, ping_timeout=20) as ws:
                for s in subs:
                    ws.send(json.dumps(s))
                backoff, last_ping = 2, time.time()
                while True:
                    try:
                        m = ws.recv(timeout=5)
                    except TimeoutError:
                        m = None
                    if m:
                        S.msgs[name] += 1
                        on_msg(json.loads(m))
                    if ping and time.time() - last_ping > 30:
                        ws.send(json.dumps(ping)); last_ping = time.time()
        except Exception as e:                              # noqa: BLE001 -- reconnect forever
            S.errors[f"{name}:{type(e).__name__}"] += 1
            time.sleep(backoff); backoff = min(60, backoff * 2)


def on_hl(m):
    ch, d = m.get("channel"), m.get("data")
    if ch == "trades" and isinstance(d, list):
        with lock:
            for x in d:
                try:
                    px, sz, t = float(x["px"]), float(x["sz"]), x["time"] / 1000
                except (KeyError, TypeError, ValueError):
                    continue
                S.hl_px, S.hl_t = px, time.time()
                mn = int(t // 60 * 60)
                b = S.bars.get(mn)
                usd = px * sz
                if b is None:
                    b = S.bars[mn] = [px, px, px, px, 0.0, 0.0, 0.0, 0]
                b[1], b[2], b[3] = max(b[1], px), min(b[2], px), px
                b[4] += usd; b[7] += 1
                if x.get("side") == "B":
                    b[5] += usd
                else:
                    b[6] += usd
            while len(S.bars) > 240:
                S.bars.popitem(last=False)
    elif ch == "l2Book" and isinstance(d, dict):
        lv = d.get("levels") or [[], []]
        with lock:
            S.hl_book = {"bids": [[float(x["px"]), float(x["sz"])] for x in lv[0][:15]],
                         "asks": [[float(x["px"]), float(x["sz"])] for x in lv[1][:15]], "t": time.time()}


def on_cb(m):
    if m.get("type") == "ticker" and m.get("price"):
        S.cb_px, S.cb_t = float(m["price"]), time.time()


def on_kr(m):
    if m.get("channel") == "ticker":
        for x in m.get("data") or []:
            if x.get("last"):
                S.kr_px, S.kr_t = float(x["last"]), time.time()


def seed():
    """1-min Hyperliquid candles for the last 3 h (sigma + chart after a restart) and the RVOL baseline from the lake."""
    try:
        now = int(time.time() * 1000)
        r = requests.post("https://api.hyperliquid.xyz/info", timeout=20, headers=H,
                          json={"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "1m", "startTime": now - 3 * 3600 * 1000, "endTime": now}})
        for c in r.json():
            mn = int(c["t"] // 1000)
            o, h_, l_, cl, v = (float(c[k]) for k in ("o", "h", "l", "c", "v"))
            S.bars.setdefault(mn, [o, h_, l_, cl, v * cl, 0.0, 0.0, int(c.get("n", 0))])
    except Exception as e:                                  # noqa: BLE001
        S.errors[f"seed:{type(e).__name__}"] += 1
    rebuild_baseline()


def rebuild_baseline():
    try:
        import polars as pl
        fs = sorted(glob.glob(os.path.join(HL_LAKE, "date=*", "candles.parquet")))[-21:]
        if not fs:
            return
        df = pl.concat([pl.read_parquet(f) for f in fs]).with_columns(((pl.col("t") % 86400) // 60).alias("mod"),
                                                                     (pl.col("v") * pl.col("c")).alias("usd"))
        S.baseline_days = len(fs)
        by = {}
        for mod, usd in zip(df["mod"].to_list(), df["usd"].to_list()):
            for k in range(-2, 3):
                by.setdefault((mod + k) % 1440, []).append(usd)
        S.baseline = {k: st.median(v) for k, v in by.items() if len(v) >= 5}
    except Exception as e:                                  # noqa: BLE001
        S.errors[f"baseline:{type(e).__name__}"] += 1


# ------------------------------------------------------------------ Polymarket US
def slug_for(kind, start):
    return f"cpc-btc-updown-{kind}-{dt.datetime.fromtimestamp(start, dt.timezone.utc):%Y-%m-%d-%H%M}z"


def windows(now=None):
    now = now or time.time()
    out = {}
    for kind, step in STEPS.items():
        cur = int(now // step * step)
        out[kind] = {"current": cur, "next": cur + step}
    return out


def fetch_book(slug):
    try:
        r = requests.get(f"{PM}/markets/{slug}/book", headers=H, timeout=8)
        if r.status_code != 200:
            S.errors[f"pm:{r.status_code}"] += 1
            return None
        md = r.json().get("marketData") or {}
        bids = [[float(x["px"]["value"]), float(x["qty"])] for x in md.get("bids") or []]
        asks = [[float(x["px"]["value"]), float(x["qty"])] for x in md.get("offers") or []]
        return {"bids": sorted(bids, reverse=True)[:12], "asks": sorted(asks)[:12], "t": time.time(),
                "state": md.get("state"), "stats": md.get("stats")}
    except Exception as e:                                  # noqa: BLE001
        S.errors[f"pm:{type(e).__name__}"] += 1
        return None


def pm_keys():
    try:
        from dotenv import dotenv_values
        v = dotenv_values(os.path.join(ROOT, ".env"))
        k, s_ = (v.get("POLYMARKET_KEY") or "").strip(), (v.get("POLYMARKET_SECRET") or "").strip()
        return (k, s_) if k and s_ else None
    except Exception:                                       # noqa: BLE001
        return None


def pm_ws_loop():
    """authenticated Polymarket US market data: books + trades for the wanted slugs. Never logs the keys."""
    import base64
    keys = pm_keys()
    if not keys:
        S.errors["pmws:no keys"] += 1
        return
    from cryptography.hazmat.primitives.asymmetric import ed25519
    kid, sec = keys
    pk = ed25519.Ed25519PrivateKey.from_private_bytes(base64.b64decode(sec)[:32])
    path, backoff, rid = "/v1/ws/markets", 2, 0
    while True:
        try:
            ts = str(int(time.time() * 1000))
            sig = base64.b64encode(pk.sign(f"{ts}GET{path}".encode())).decode()
            with connect("wss://api.polymarket.us" + path, open_timeout=15, max_size=None, ping_interval=20, ping_timeout=20,
                         additional_headers={"X-PM-Access-Key": kid, "X-PM-Timestamp": ts, "X-PM-Signature": sig}) as ws:
                # 12-13: EVERY subscribe request counts toward a per-connection cap ("max subscriptions per connection reached";
                # the 10-s re-subscribe hit it and new 5m windows got no WS book). Now: one subscription per slug per type,
                # UNSUBSCRIBED when the window drops out; a reconnect (fresh count) when a current window has no WS book 8 s
                # after its start or the server reports the cap (<= 1 / min), and a quiet refresh every 30 min.
                S.subs = set(); sub_ids = {}; backoff = 2; opened = time.time()
                while True:
                    nowt = time.time()
                    W = windows(nowt)
                    want = {slug_for(k, W[k][w]) for k in STEPS for w in ("current", "next")}
                    for s_ in sorted(S.subs - want):
                        for r_ in sub_ids.pop(s_, []):
                            ws.send(json.dumps({"unsubscribe": {"requestId": r_}}))
                        S.subs.discard(s_)
                    for s_ in sorted(want - S.subs):
                        ids = []
                        for typ in ("SUBSCRIPTION_TYPE_MARKET_DATA", "SUBSCRIPTION_TYPE_TRADE"):
                            rid += 1
                            ids.append(f"r{rid}")
                            ws.send(json.dumps({"subscribe": {"requestId": ids[-1], "subscriptionType": typ, "marketSlugs": [s_]}}))
                        sub_ids[s_] = ids
                        S.subs.add(s_)
                    stale = [k for k in STEPS if nowt - W[k]["current"] >= 8
                             and (S.books.get(slug_for(k, W[k]["current"])) or {}).get("src") != "ws"]
                    quiet = all(15 <= nowt - W[k]["current"] <= STEPS[k] - 15 for k in STEPS)
                    if (stale and nowt - S.last_reconnect >= 60 and nowt - opened >= 20) or (nowt - opened > 1800 and quiet):
                        S.last_reconnect = nowt
                        S.reconnects += 1
                        break                                   # leaves the `with`: closes, reconnects at once
                    try:
                        m = json.loads(ws.recv(timeout=2))
                    except TimeoutError:
                        continue
                    S.ws_t = time.time(); S.msgs["pmws"] += 1
                    if "marketData" in m:
                        d = m["marketData"]
                        bids = [[float(x["px"]["value"]), float(x["qty"])] for x in d.get("bids") or []]
                        asks = [[float(x["px"]["value"]), float(x["qty"])] for x in d.get("offers") or []]
                        with lock:
                            S.books[d.get("marketSlug")] = {"bids": sorted(bids, reverse=True)[:40], "asks": sorted(asks)[:40],
                                                            "t": time.time(), "state": d.get("state"), "stats": d.get("stats"), "src": "ws"}
                            note_first_book(d.get("marketSlug"), "ws", bool(bids or asks))
                    elif "trade" in m:
                        d = m["trade"]
                        try:
                            px, q = float(d["price"]["value"]), float((d.get("quantity") or {}).get("value") or 0)
                        except (KeyError, TypeError, ValueError):
                            continue
                        with lock:
                            S.trades_new[d.get("marketSlug")].append((time.time(), px))
                            S.pm_trades[d.get("marketSlug")].append((round(time.time(), 1), px, q))
                    elif "error" in m:
                        err = str(m.get("error"))[:160]
                        S.last_ws_error = err
                        if "max subscriptions" in err and time.time() - S.last_reconnect >= 30:
                            S.last_reconnect = time.time()
                            S.reconnects += 1
                            break
                        if "already subscribed" not in err:
                            S.errors["pmws:error"] += 1
        except Exception as e:                              # noqa: BLE001 -- reconnect forever
            S.errors[f"pmws:{type(e).__name__}"] += 1
            time.sleep(backoff); backoff = min(60, backoff * 2)


def official_loop():
    """official settlement (settlementPx on the public bbo) for ended windows that still hold paper positions."""
    while True:
        for slug in list(S.want_official):
            if slug in S.official:
                continue
            try:
                r = requests.get(f"{PM}/markets/{slug}/bbo", headers=H, timeout=8)
                v = ((r.json().get("marketData") or {}).get("settlementPx") or {}).get("value") if r.status_code == 200 else None
                if v is not None:
                    S.official[slug] = float(v)
            except Exception as e:                          # noqa: BLE001
                S.errors[f"official:{type(e).__name__}"] += 1
        time.sleep(5)


def pm_loop():
    last_next, backoff = 0.0, 0.0
    while True:
        t0 = time.time()
        W = windows(t0)
        todo = [slug_for(k, W[k]["current"]) for k in STEPS]
        if t0 - last_next >= 15:
            todo += [slug_for(k, W[k]["next"]) for k in STEPS]
            last_next = t0
        # PER-MARKET fallback (12-13): poll only markets WITHOUT a fresh book (> 10 s old or none), even while the WS itself is up
        todo = [s_ for s_ in todo if time.time() - (S.books.get(s_) or {}).get("t", 0) > 10]
        if not todo:
            time.sleep(2); continue
        bad = 0
        for slug in todo:
            b = fetch_book(slug)
            cur = S.books.get(slug) or {}
            if b and not (cur.get("src") == "ws" and time.time() - cur.get("t", 0) <= 10):
                b["src"] = "rest"
                with lock:
                    S.books[slug] = b
                    note_first_book(slug, "rest", bool(b["bids"] or b["asks"]))
            else:
                bad += 1
        with lock:                                          # forget books of windows long gone
            keep = {slug_for(k, W[k][w] - d) for k in STEPS for w in ("current", "next") for d in (0, STEPS[k])}
            for s in [s for s in S.books if s not in keep]:
                S.books.pop(s, None)
        backoff = min(30.0, backoff * 2 + 1) if bad == len(todo) else 0.0
        time.sleep(max(0.2, 2.0 + backoff - (time.time() - t0)))


# ------------------------------------------------------------------ compute + write
def sigma():
    mins = sorted(S.bars)[-61:-1]
    c = [S.bars[m][3] for m in mins]
    if len(c) < 30:
        return None
    r = [math.log(b / a) for a, b in zip(c[:-1], c[1:]) if a > 0 and b > 0]
    return st.pstdev(r) / math.sqrt(60) if len(r) > 10 else None


def strike(start):
    ks = [t for t in S.sec if start - 60 <= t < start and S.sec[t][0]]
    if not ks:
        return None, 0
    return sum(S.sec[t][0] for t in ks) / len(ks), len(ks)


def market_view(kind, start, now, sig, spot):
    step = STEPS[kind]
    slug = slug_for(kind, start)
    k, n_k = strike(start)
    b = S.books.get(slug)
    v = {"slug": slug, "start": start, "end": start + step, "left": max(0, start + step - now), "strike": k,
         "strike_n": n_k, "forming": now < start}
    if b:
        bb = b["bids"][0][0] if b["bids"] else None
        ba = b["asks"][0][0] if b["asks"] else None
        v.update(bid=bb, ask=ba, mid=(bb + ba) / 2 if bb is not None and ba is not None else (bb or ba),
                 book=b, book_age=round(now - b["t"], 1))
    if k and spot and sig and now >= start:
        tau = start + step - now
        z = math.log(spot / k) / (sig * math.sqrt(max(tau, 1)))
        v.update(z=z, fair=ncdf(z), dist_bp=math.log(spot / k) * 1e4)
    if now >= start and v.get("mid") is not None:
        S.hist_mid[slug][int(now)] = [round(v["mid"], 4), round(v["fair"], 4) if v.get("fair") is not None else None]
    return v


def write(path, doc):
    with open(path + ".tmp", "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(path + ".tmp", path)


def settle_px(now):
    """slug -> mean proxy over the final 60 s of each ended window still referenced (the contract's end value, BRTI proxy)."""
    out = {}
    for kind, step in STEPS.items():
        for back in (1, 2):
            start = int(now // step * step) - back * step
            end = start + step
            if now < end + 1:
                continue
            ks = [S.sec[t][0] for t in S.sec if end - 60 <= t < end and S.sec[t][0]]
            if len(ks) >= 30:
                out[slug_for(kind, start)] = sum(ks) / len(ks)
    return out


def paper_view(P, now):
    def mark(p):
        b = S.books.get(p["slug"]) or {}
        if p["side"] == "Up":
            return b["bids"][0][0] if b.get("bids") else None
        return round(1 - b["asks"][0][0], 4) if b.get("asks") else None
    pos = []
    for p in P.positions:
        m = mark(p)
        pos.append(dict(p, mark=m, upnl=round((m - p["avg"]) * p["qty"] - p["fee_in"], 2) if m is not None else None,
                        left=max(0, p["end"] - now)))
    return {"positions": pos, "orders": P.orders, "queue": P.queue, "realised": round(P.realised, 2),
            "closed": P.closed_today[-12:], "limits": {"max_qty": 20, "max_open": 3, "day_loss": 50, "theta": 0.0695},
            "blocked": P.blocked()}


def main_loop():
    os.makedirs(OUT, exist_ok=True)
    last_hist, last_base = 0.0, time.time()
    import poly_paper
    P = poly_paper.Paper()
    while True:
        now = time.time()
        sec = int(now)
        with lock:
            p = proxy()
            S.sec[sec] = [p, S.hl_px]
            while S.sec and next(iter(S.sec)) < sec - 1800:
                S.sec.popitem(last=False)
            sig = sigma()
            W = windows(now)
            mk = {kind: {w: market_view(kind, W[kind][w], now, sig, p) for w in ("current", "next")} for kind in STEPS}
            for slug in list(S.hist_mid):
                if not any(slug == mk[k][w]["slug"] for k in STEPS for w in ("current", "next")) and \
                        slug_for("5m", W["5m"]["current"] - 300) != slug and slug_for("15m", W["15m"]["current"] - 900) != slug:
                    S.hist_mid.pop(slug, None)
            by_slug = {}
            for kind in STEPS:
                for back in (0, 1, 2):
                    st_ = W[kind]["current"] - back * STEPS[kind]
                    k_, _n = strike(st_)
                    by_slug[slug_for(kind, st_)] = {"slug": slug_for(kind, st_), "kind": kind, "start": st_, "end": st_ + STEPS[kind], "strike": k_}
                v = mk[kind]["next"]
                by_slug[v["slug"]] = {"slug": v["slug"], "kind": kind, "start": v["start"], "end": v["end"], "strike": v.get("strike")}
            tr_new, S.trades_new = S.trades_new, collections.defaultdict(list)
            try:
                S.want_official = {x["slug"] for x in P.positions if now >= x["end"] + 1}
                P.step(by_slug, {k: v for k, v in S.books.items()}, tr_new, p, settle_px(now), now, official=dict(S.official))
            except Exception as e:                          # noqa: BLE001 -- the paper engine must never stop the page
                S.errors[f"paper:{type(e).__name__}"] += 1
            pv = paper_view(P, now)
            mn = int(now // 60 * 60)
            cur = S.bars.get(mn)
            base = S.baseline.get((mn % 86400) // 60)
            tele = {"hl_age": round(now - S.hl_t, 1) if S.hl_t else None, "cb_age": round(now - S.cb_t, 1) if S.cb_t else None,
                    "kr_age": round(now - S.kr_t, 1) if S.kr_t else None,
                    "book_age": round(now - S.hl_book["t"], 1) if S.hl_book["t"] else None,
                    "errors": dict(S.errors.most_common(8)), "msgs": dict(S.msgs), "baseline_days": S.baseline_days,
                    "pm_ws_age": round(now - S.ws_t, 1) if S.ws_t else None, "pm_src": "ws" if S.ws_t and now - S.ws_t < 10 else "rest",
                    "pm_ws_error": S.last_ws_error, "pm_reconnects": S.reconnects,
                    "first_book": [[s_[-20:], v[0], v[1]] for s_, v in list(S.first_book.items())[-8:]]}
            state = {"ts": now, "btc": {"proxy": p, "hl": S.hl_px, "cb": S.cb_px, "kr": S.kr_px,
                                        "gap_bp": (S.hl_px / p - 1) * 1e4 if S.hl_px and p else None, "sigma": sig},
                     "hl_book": S.hl_book, "markets": mk, "telemetry": tele,
                     "minute": {"t": mn, "bar": cur, "rvol": (cur[4] / base) if cur and base else None},
                     "last60": [[t, v[0], v[1]] for t, v in list(S.sec.items())[-60:]], "paper": pv,
                     "pm_trades": {s_: list(v)[-15:] for s_, v in S.pm_trades.items() if s_ in by_slug}}
            hist = None
            if now - last_hist >= 10:
                last_hist = now
                bars = []
                for t, b in S.bars.items():
                    bs = S.baseline.get((t % 86400) // 60)
                    bars.append([t] + [round(x, 2) for x in b[:7]] + [b[7], round(b[4] / bs, 2) if bs else None])
                hist = {"ts": now, "sec": [[t, v[0], v[1]] for t, v in S.sec.items()], "bars": bars[-180:],
                        "mid": {s: sorted(v.items()) for s, v in S.hist_mid.items()}}
        write(os.path.join(OUT, "state.json"), state)
        if hist:
            write(os.path.join(OUT, "hist.json"), hist)
        if now - last_base > 6 * 3600:
            last_base = now
            rebuild_baseline()
        time.sleep(max(0.05, 1.0 - (time.time() - now)))


def main():
    seed()
    feeds = [
        ("hl", "wss://api.hyperliquid.xyz/ws", [{"method": "subscribe", "subscription": {"type": "trades", "coin": "BTC"}},
                                                {"method": "subscribe", "subscription": {"type": "l2Book", "coin": "BTC"}}],
         on_hl, {"method": "ping"}),
        ("cb", "wss://ws-feed.exchange.coinbase.com", [{"type": "subscribe", "product_ids": ["BTC-USD"], "channels": ["ticker"]}], on_cb, None),
        ("kr", "wss://ws.kraken.com/v2", [{"method": "subscribe", "params": {"channel": "ticker", "symbol": ["BTC/USD"]}}], on_kr, None),
    ]
    for name, url, subs, fn, ping in feeds:
        threading.Thread(target=ws_loop, args=(name, url, subs, fn, ping), daemon=True, name=f"ws-{name}").start()
    threading.Thread(target=pm_ws_loop, daemon=True, name="pm-ws").start()
    threading.Thread(target=official_loop, daemon=True, name="pm-official").start()
    threading.Thread(target=pm_loop, daemon=True, name="pm").start()
    main_loop()


if __name__ == "__main__":
    main()

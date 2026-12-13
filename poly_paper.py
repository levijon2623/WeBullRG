"""
poly_paper.py -- PAPER trading engine for the Polymarket US BTC Up/Down page (user, 2026-12-12, Phase 2). LOCAL ONLY.
NO REAL ORDERS: this module has no trading endpoint, no signing, no credentials. It simulates fills against the live book
and trade tape that poly_live.py keeps, and logs everything.

ORDERS (requests come from poly.html -> serve_viewer POST /poly-order -> live/poly/requests/*.json)
  buy     market: walks the live book (Up = the market's offers; Down = 1 - its bids), taker fee THETA x qty x p (1 - p),
          THETA = 0.0695 (Polymarket US API rate; user chose to simulate it). limit: rests; fills only when a trade prints
          THROUGH the price (Up: Up trade <= limit - 1c; Down: Up trade >= 1 - limit + 1c) -> maker, no fee.
  tp      resting sell for a position at X: fills when a trade prints through X (Up: Up trade >= X + 1c; Down: Up trade
          <= 1 - X - 1c) -> maker, no fee.
  stop    BTC (BRTI proxy) level: Up position stops when proxy <= level, Down when proxy >= level; then a market SELL walks
          the bids (Up) / offers (Down), taker fee. Gaps count.
  close   market sell now (taker).
  queue   arm "buy SIDE at the next {5m|15m} start, max price M, qty Q": at the window's first seconds a market buy if the
          ask <= M, else skipped (logged).
  cancel  a resting limit / TP / queue / stop.
SETTLEMENT  OFFICIAL first: settlementPx from GET /v1/markets/{slug}/bbo (1.0 = Up won, 0.0 = Down), published seconds after
          the end (seen 12-12). Fallback only if it is still missing 120 s after the end: the proxy (final 60-s mean vs the strike,
          as the contract defines with BRTI) -- marked official=False.
GUARDS    qty 1..20 per order (default 20, user), max 3 open positions, daily paper loss stop $50 (realised, ET day):
          new entries refused after it.
LOGS      live/poly/paper/events.jsonl (every request, fill, settlement, refusal), live/poly/paper/state.json (open positions,
          resting orders, queue, today's P&L) -- survives restarts.
"""
from __future__ import annotations

import datetime as dt
import glob
import itertools
import json
import os
import time
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
REQ = os.path.join(ROOT, "live", "poly", "requests")
OUT = os.path.join(ROOT, "live", "poly", "paper")
NY = ZoneInfo("America/New_York")
THETA = 0.0695
MAX_QTY, MAX_OPEN, DAY_LOSS = 20, 3, 50.0
TICK = 0.01


def fee(qty, p):
    return round(THETA * qty * p * (1 - p), 5)


def walk(levels, qty):
    """fill qty against [[price, size], ...] best-first -> (filled, vwap) or (0, None)."""
    left, cost = qty, 0.0
    for px, sz in levels:
        take = min(left, sz)
        cost += take * px
        left -= take
        if left <= 1e-9:
            break
    filled = qty - max(left, 0)
    return (filled, cost / filled) if filled > 0 else (0, None)


class Paper:
    def __init__(self):
        os.makedirs(OUT, exist_ok=True); os.makedirs(REQ, exist_ok=True)
        self.state_path = os.path.join(OUT, "state.json")
        s = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {}
        self.positions = s.get("positions", [])       # open
        self.orders = s.get("orders", [])             # resting limit buys
        self.queue = s.get("queue", [])
        self.day = s.get("day")
        self.realised = s.get("realised", 0.0)
        self.closed_today = s.get("closed_today", [])
        self.seq = itertools.count(int(time.time() * 1000))

    # ---------------------------------------------------------------- helpers
    def log(self, kind, **kw):
        rec = {"t": time.time(), "kind": kind, **kw}
        with open(os.path.join(OUT, "events.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    def nid(self, p):
        return f"{p}{next(self.seq)}"

    def save(self):
        doc = {"positions": self.positions, "orders": self.orders, "queue": self.queue, "day": self.day,
               "realised": round(self.realised, 4), "closed_today": self.closed_today[-50:],
               "limits": {"max_qty": MAX_QTY, "max_open": MAX_OPEN, "day_loss": DAY_LOSS, "theta": THETA}}
        with open(self.state_path + ".tmp", "w") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        os.replace(self.state_path + ".tmp", self.state_path)

    def roll_day(self, now):
        d = dt.datetime.fromtimestamp(now, NY).date().isoformat()
        if d != self.day:
            self.day, self.realised, self.closed_today = d, 0.0, []

    def blocked(self):
        if self.realised <= -DAY_LOSS:
            return f"daily paper loss stop (${-self.realised:.2f} >= ${DAY_LOSS:.0f})"
        if len(self.positions) >= MAX_OPEN:
            return f"max {MAX_OPEN} open positions"
        return None

    @staticmethod
    def side_book(book, side, action):
        """levels to trade against, in the SIDE's own price terms, best-first."""
        bids, asks = book.get("bids") or [], book.get("asks") or []
        if side == "Up":
            return asks if action == "buy" else bids
        # Down = 1 - Up: buying Down hits Up bids, selling Down lifts Up offers
        return [[round(1 - p, 4), q] for p, q in (bids if action == "buy" else asks)]

    def open_position(self, mkt, side, qty, px, how, now, tp=None, stop=None):
        p = {"id": self.nid("P"), "slug": mkt["slug"], "kind": mkt["kind"], "start": mkt["start"], "end": mkt["end"],
             "strike": mkt.get("strike"), "side": side, "qty": qty, "avg": round(px, 4), "fee_in": fee(qty, px) if how == "taker" else 0.0,
             "opened": now, "how": how, "tp": tp, "stop": stop}
        self.positions.append(p)
        self.log("fill_open", pos=p)
        return p

    def close_position(self, p, px, how, why, now, official=None):
        fee_out = fee(p["qty"], px) if how == "taker" else 0.0
        pnl = round((px - p["avg"]) * p["qty"] - p["fee_in"] - fee_out, 4)
        self.positions = [x for x in self.positions if x["id"] != p["id"]]
        rec = dict(p, exit=round(px, 4), exit_how=how, why=why, fee_out=fee_out, pnl=pnl, closed=now, official=official)
        self.realised += pnl
        self.closed_today.append(rec)
        self.log("fill_close", pos=rec)
        return rec

    # ---------------------------------------------------------------- requests
    def handle(self, req, markets, books, now):
        act = req.get("action")
        self.log("request", req=req)
        if act == "buy":
            mkt = markets.get(req.get("slug"))
            side = req.get("side")
            qty = int(req.get("qty") or MAX_QTY)
            if not mkt or side not in ("Up", "Down") or not 1 <= qty <= MAX_QTY:
                return self.log("refused", req=req, why="bad market / side / qty")
            if now >= mkt["end"]:
                return self.log("refused", req=req, why="window over")
            why = self.blocked()
            if why:
                return self.log("refused", req=req, why=why)
            if req.get("type") == "limit":
                lim = float(req.get("limit") or 0)
                if not 0.01 <= lim <= 0.99:
                    return self.log("refused", req=req, why="limit 0.01..0.99")
                o = {"id": self.nid("L"), "slug": mkt["slug"], "side": side, "qty": qty, "limit": lim, "placed": now,
                     "tp": req.get("tp"), "stop": req.get("stop")}
                self.orders.append(o)
                return self.log("rest", order=o)
            book = books.get(mkt["slug"])
            if not book:
                return self.log("refused", req=req, why="no live book")
            filled, vwap = walk(self.side_book(book, side, "buy"), qty)
            if filled < qty:
                return self.log("refused", req=req, why=f"book too thin ({filled}/{qty})")
            return self.open_position(mkt, side, qty, vwap, "taker", now, tp=req.get("tp"), stop=req.get("stop"))
        if act in ("tp", "stop"):
            p = next((x for x in self.positions if x["id"] == req.get("id")), None)
            if not p:
                return self.log("refused", req=req, why="no such position")
            v = req.get("value")
            p[act] = None if v is None else float(v)
            return self.log(f"set_{act}", id=p["id"], value=p[act])
        if act == "close":
            p = next((x for x in self.positions if x["id"] == req.get("id")), None)
            book = books.get(p["slug"]) if p else None
            if not p or not book:
                return self.log("refused", req=req, why="no position / no book")
            filled, vwap = walk(self.side_book(book, p["side"], "sell"), p["qty"])
            if filled < p["qty"]:
                return self.log("refused", req=req, why="book too thin to close")
            return self.close_position(p, vwap, "taker", "manual close", now)
        if act == "queue":
            kind, side = req.get("kind"), req.get("side")
            qty, mx = int(req.get("qty") or MAX_QTY), float(req.get("max") or 0)
            if kind not in ("5m", "15m") or side not in ("Up", "Down") or not 1 <= qty <= MAX_QTY or not 0.01 <= mx <= 0.99:
                return self.log("refused", req=req, why="bad queue")
            start = int(now // (300 if kind == "5m" else 900) * (300 if kind == "5m" else 900)) + (300 if kind == "5m" else 900)
            q = {"id": self.nid("Q"), "kind": kind, "side": side, "qty": qty, "max": mx, "start": start,
                 "tp": req.get("tp"), "stop": req.get("stop")}
            self.queue.append(q)
            return self.log("queued", q=q)
        if act == "cancel":
            i = req.get("id")
            n0 = len(self.orders) + len(self.queue)
            self.orders = [o for o in self.orders if o["id"] != i]
            self.queue = [q for q in self.queue if q["id"] != i]
            return self.log("cancelled" if len(self.orders) + len(self.queue) < n0 else "refused", id=i)
        return self.log("refused", req=req, why="unknown action")

    def poll_requests(self, markets, books, now):
        for f in sorted(glob.glob(os.path.join(REQ, "*.json"))):
            try:
                req = json.load(open(f))
            except (OSError, ValueError):
                req = None
            try:
                os.remove(f)
            except OSError:
                pass
            if req:
                self.handle(req, markets, books, now)

    # ---------------------------------------------------------------- every second
    def step(self, markets, books, trades, proxy, settle_px, now, official=None):
        """markets: slug -> view (kind, start, end, strike); books: slug -> {bids, asks} (Up terms);
        trades: slug -> [(t, up_price)] since the last step; proxy: BTC proxy now;
        settle_px: slug -> final 60-s proxy mean once the window has ended (None before)."""
        self.roll_day(now)
        self.poll_requests(markets, books, now)
        # queued entries at the window start
        for q in list(self.queue):
            if now < q["start"]:
                continue
            slug = next((s for s, m in markets.items() if m["kind"] == q["kind"] and m["start"] == q["start"]), None)
            book = books.get(slug) if slug else None
            self.queue.remove(q)
            if not book:
                self.log("queue_skip", q=q, why="no book at the start"); continue
            why = self.blocked()
            levels = self.side_book(book, q["side"], "buy")
            if why or not levels or levels[0][0] > q["max"]:
                self.log("queue_skip", q=q, why=why or f"ask {levels[0][0] if levels else None} > max {q['max']}"); continue
            filled, vwap = walk([l for l in levels if l[0] <= q["max"]], q["qty"])
            if filled < q["qty"]:
                self.log("queue_skip", q=q, why=f"only {filled} at <= max"); continue
            self.open_position(markets[slug], q["side"], q["qty"], vwap, "taker", now, tp=q.get("tp"), stop=q.get("stop"))
        # resting limit buys
        for o in list(self.orders):
            m = markets.get(o["slug"])
            if not m or now >= m["end"]:
                self.orders.remove(o); self.log("expired", order=o); continue
            hit = any((up <= o["limit"] - TICK) if o["side"] == "Up" else (up >= 1 - o["limit"] + TICK) for _t, up in trades.get(o["slug"], []))
            if hit and not self.blocked():
                self.orders.remove(o)
                self.open_position(m, o["side"], o["qty"], o["limit"], "maker", now, tp=o.get("tp"), stop=o.get("stop"))
        # positions: TP, stop, settlement
        for p in list(self.positions):
            tr = trades.get(p["slug"], [])
            if p.get("tp") is not None and any((up >= p["tp"] + TICK) if p["side"] == "Up" else (up <= 1 - p["tp"] - TICK) for _t, up in tr):
                self.close_position(p, p["tp"], "maker", "take-profit", now); continue
            if p.get("stop") is not None and proxy and now < p["end"]:
                trig = proxy <= p["stop"] if p["side"] == "Up" else proxy >= p["stop"]
                book = books.get(p["slug"])
                if trig and book:
                    filled, vwap = walk(self.side_book(book, p["side"], "sell"), p["qty"])
                    px = vwap if filled >= p["qty"] else 0.01
                    self.close_position(p, px, "taker", f"stop (BTC {proxy:,.2f} vs {p['stop']:,.2f})", now); continue
            if now >= p["end"] + 2:
                off = (official or {}).get(p["slug"])
                if off is not None:
                    up_won = off >= 0.5
                    won = up_won if p["side"] == "Up" else not up_won
                    self.close_position(p, 1.0 if won else 0.0, "settle", f"settled OFFICIAL ({'Up' if up_won else 'Down'} won)", now, official=True)
                    continue
                k = p.get("strike") or (markets.get(p["slug"]) or {}).get("strike")
                fin = settle_px.get(p["slug"])
                if now >= p["end"] + 120 and k and fin:
                    up_won = fin >= k
                    won = up_won if p["side"] == "Up" else not up_won
                    self.close_position(p, 1.0 if won else 0.0, "settle", f"settled by PROXY {fin:,.2f} vs strike {k:,.2f} (no official result yet)", now, official=False)
        self.save()

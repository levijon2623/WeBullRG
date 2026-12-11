"""
uw_ws_shadow.py -- SHADOW LOGGER for UW's websocket (user, 2026-11-19, after the Advanced upgrade). Feeds nothing.

Before the bot's flow trigger or the strike cue move from REST to the websocket, the two must agree. This connects
to wss://api.unusualwhales.com/socket (the bot does not: UW_WEBSOCKET=false in .env) and records, 09:25-16:05 ET:
  live/ws_shadow/DATE/net_flow.jsonl     every net_flow tick for the bot's rule tickers (receive time, payload)
  live/ws_shadow/DATE/opt_minutes.json   SPY / QQQ / IWM same-day option trades summed per contract per minute
                                         (ask / bid / other volume by UW's side tags, total) -- what strike_cue builds
                                         from REST option-contracts polls
  live/ws_shadow/DATE/latency.json       receive time - executed time, per minute (median / p90)
  live/ws_shadow/DATE/samples.jsonl      the first 30 raw messages of each channel (schema record)
  live/ws_shadow/DATE/latency_tk.json    per ticker per minute [trades, late > 5 s, worst lag s] (added 2026-11-19)
  live/ws_shadow/DATE/late_samples.jsonl up to 200 raw option trades that arrived > 30 s late
  live/ws_shadow/DATE/gaps.json          (2026-11-20) every reconnect gap, the minutes refilled from REST, and the
                                         duplicate counts per channel
  live/ws_shadow/DATE/net_flow_patch.json  REST net-prem-ticks minutes (net call - net put) for the gap minutes; a
                                         consumer replaces its WS minute sums with these
compare_ws_rest.py checks them against REST after the close.

2026-12-11 SPX TAPE (user: "keep the SPXW tape"; ~31-37 MB/day measured): every option_trades:SPX / :SPXW print, de-duplicated
  by id, into lake/bronze/uw-ws-spx-tape/date=D/part-HHMMSS.parquet every 10 minutes (and at the end of the session):
  executed_at (ms), rx, root, expiry, type, strike, price, size, side (+1 ask / -1 bid / 0 other), tags, trade_code,
  exchange, report_flags, NBBO bid / ask / sizes, iv, delta, gamma, theta, vega, open_interest, multi_vol,
  stock_multi_vol, channel. The receive loop only appends a tuple of raw fields; typing happens at write time.
  underlying_price arrives EMPTY for SPX prints -- the SPX level has to come from elsewhere (gex:SPX price / SPY x ratio).

2026-11-28 SPX TEST (user: "set up the SPX websocket test for Monday"; UW's docs imply index options are in
option_trades -- underlying "e.g. AAPL, SPX", an "index" tag -- but never name SPXW / 0DTE or the join string):
  joins option_trades:SPX AND option_trades:SPXW on the same connection (one token per host) and records, SEPARATELY
  from everything above (not in opt_minutes / latency / gap refill):
  live/ws_shadow/DATE/spx_minutes.json   per channel per minute: [prints, ask vol, bid vol, other vol, 0DTE prints,
                                         0DTE delta flow (ask - bid size x delta x 100), lag sum s, worst lag s]
  live/ws_shadow/DATE/spx_samples.jsonl  the first 30 raw messages of EACH index channel + up to 20 non-trade
                                         messages (join acks / errors -- a wrong channel name shows up here)

2026-11-20 additions (after reading UW's own websocket examples, github unusual-whales/api-examples):
  DEDUPE   UW can resend data after a re-join. option_trades are de-duplicated by `id`, net_flow ticks by (ticker,
           time) -- over a rolling 15-minute window (memory stays bounded) -- and the duplicates are counted.
  GAP FILL a dropped connection loses everything until the re-join (11-19: 21 s and 18 s, the only real differences
           from REST). After each re-join, once the gap's last minute has closed + 90 s, the gap minutes are refilled
           from REST: net flow from /stock/T/net-prem-ticks, and every same-day SPY / QQQ / IWM contract's ask / bid /
           other volume from /option-contract/OCC/intraday (exact per minute; ~1,000 calls a gap).
  BACKOFF  reconnect after 5 s, doubling to 60 s (+ up to 1 s jitter) while connections keep dying within a minute.

    python uw_ws_shadow.py          (service: idles outside 09:25-16:05 ET on trading days)
"""
from __future__ import annotations

import json
import os
import random
import statistics as st
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from dotenv import load_dotenv                    # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))
NY = ZoneInfo("America/New_York")
OUT = os.path.join(ROOT, "live", "ws_shadow")
TAPE = os.path.join(ROOT, "lake", "bronze", "uw-ws-spx-tape")
TAPE_EVERY = 600
TAPE_F = ["executed_at", "rx", "root", "expiry", "option_type", "strike", "price", "size", "side", "tags", "trade_code",
          "exchange", "report_flags", "nbbo_bid", "nbbo_ask", "nbbo_bid_size", "nbbo_ask_size", "iv", "delta", "gamma",
          "theta", "vega", "open_interest", "multi_vol", "stock_multi_vol", "channel"]
OPT_TK = ("SPY", "QQQ", "IWM")
IDX_TEST = ("SPX", "SPXW")                         # 2026-11-28 SPX websocket test (separate output)
ON, OFF = 9 * 60 + 25, 16 * 60 + 5


def rule_tickers():
    try:
        from config import RULES
        return sorted({r["ticker"] for r in RULES if r.get("enabled", True)} | set(OPT_TK))
    except Exception:
        return list(OPT_TK)


class Shadow:
    def __init__(self, day):
        self.day = day
        self.dir = os.path.join(OUT, day.isoformat())
        os.makedirs(self.dir, exist_ok=True)
        self.lock = threading.Lock()
        self.opt = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0.0, 0.0]))   # minute -> occ -> [ask, bid, other, total]
        self.lat = defaultdict(list)
        # per ticker per minute: [trades, late > 5 s, worst lag] + up to 200 raw late trades (2026-11-19: a subset
        # arrived up to 11 min late 14:48-15:09 while the median stayed 0.09 s -- which ticker / kind was unknown)
        self.late = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0]))
        self.late_n = 0
        self.lsm = open(os.path.join(self.dir, "late_samples.jsonl"), "a")
        self.samples = defaultdict(int)
        self.nf = open(os.path.join(self.dir, "net_flow.jsonl"), "a")
        self.smp = open(os.path.join(self.dir, "samples.jsonl"), "a")
        self.msgs = 0
        self.seen_opt, self.seen_nf = {}, {}                # id / (ticker, time) -> receive time, pruned at 15 min
        self.dups = defaultdict(int)
        self.last_rx = None
        self.gaps = []                                      # [{lost, rejoined, minutes, patched_flow, patched_opt}]
        self.nf_patch = defaultdict(dict)                   # ticker -> minute -> REST net premium
        self.spx = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0]))   # ch -> minute -> row
        self.spx_smp = defaultdict(int)
        self.spx_other = 0
        self.spx_f = open(os.path.join(self.dir, "spx_samples.jsonl"), "a")
        self.tape, self.tape_seen, self.tape_at, self.tape_parts, self.tape_rows = [], {}, time.time(), 0, 0

    def on_message(self, ws, message):
        now = time.time()
        self.last_rx = now
        try:
            payload = json.loads(message)
        except ValueError:
            return
        if not (isinstance(payload, list) and len(payload) >= 2 and isinstance(payload[1], dict)):
            if self.spx_other < 20:                         # join acks / errors (SPX test: a wrong channel name shows here)
                self.spx_other += 1
                self.spx_f.write(json.dumps({"rx": now, "non_trade": payload}) + "\n"); self.spx_f.flush()
            return
        ch, d = str(payload[0]), payload[1]
        self.msgs += 1
        if ch.split(":")[0] == "option_trades" and ch.split(":")[-1] in IDX_TEST:
            return self.on_index(ch, d, now)
        base = ch.split(":")[0]
        if self.samples[base] < 30:
            self.samples[base] += 1
            self.smp.write(json.dumps({"rx": now, "ch": ch, "data": d}) + "\n"); self.smp.flush()
        if base == "net_flow":
            if "time" in d:
                k = (d.get("ticker"), d.get("time"))
                if k in self.seen_nf:
                    self.dups["net_flow"] += 1
                    return
                self.seen_nf[k] = now
            self.nf.write(json.dumps({"rx": now, "ch": ch, "data": d}) + "\n")
        elif base == "option_trades":
            tid = d.get("id")
            if tid is not None:
                if tid in self.seen_opt:
                    self.dups["option_trades"] += 1
                    return
                self.seen_opt[tid] = now
            occ = d.get("option_symbol") or d.get("option_chain_id") or d.get("symbol")
            exp = str(d.get("expiry") or "")[:10]
            if not occ or exp != self.day.isoformat():
                return
            t = d.get("executed_at") or d.get("timestamp")
            try:
                ex = datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp() if not isinstance(t, (int, float)) else (t / 1000 if t > 1e12 else t)
            except ValueError:
                ex = now
            m = datetime.fromtimestamp(ex, NY)
            mod = m.hour * 60 + m.minute
            tags = d.get("tags") or []
            size = float(d.get("size") or 0)
            k = 0 if "ask_side" in tags else (1 if "bid_side" in tags else 2)
            with self.lock:
                row = self.opt[mod][occ]
                row[k] += size; row[3] += size
                self.lat[mod].append(now - ex)
                lt = self.late[str(d.get("underlying_symbol") or ch.split(":")[-1])][mod]
                lt[0] += 1
                if now - ex > 5:
                    lt[1] += 1
                    lt[2] = max(lt[2], round(now - ex, 1))
                    if now - ex > 30 and self.late_n < 200:
                        self.late_n += 1
                        self.lsm.write(json.dumps({"rx": now, "lag": round(now - ex, 1), "data": d}) + "\n"); self.lsm.flush()

    def on_index(self, ch, d, now):
        """SPX test: per channel per minute aggregates only (no dedupe across channels on purpose -- the counts show
        whether SPX and SPXW deliver the same prints)."""
        if self.spx_smp[ch] < 30:
            self.spx_smp[ch] += 1
            self.spx_f.write(json.dumps({"rx": now, "ch": ch, "data": d}) + "\n"); self.spx_f.flush()
        t = d.get("executed_at") or d.get("timestamp")
        try:
            ex = datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp() if not isinstance(t, (int, float)) else (t / 1000 if t > 1e12 else t)
        except ValueError:
            ex = now
        m = datetime.fromtimestamp(ex, NY)
        tags = d.get("tags") or []
        try:
            size = float(d.get("size") or 0)
            delta = float(d.get("delta") or 0)
        except (TypeError, ValueError):
            size, delta = 0.0, 0.0
        sgn = 1 if "ask_side" in tags else (-1 if "bid_side" in tags else 0)
        zero = str(d.get("expiry") or "")[:10] == self.day.isoformat()
        tid = d.get("id")
        with self.lock:
            if tid is None or tid not in self.tape_seen:
                if tid is not None:
                    self.tape_seen[tid] = now
                self.tape.append((t, now, d.get("underlying_symbol"), d.get("expiry"), d.get("option_type"),
                                  d.get("strike"), d.get("price"), d.get("size"), sgn, tags, d.get("trade_code"),
                                  d.get("exchange"), d.get("report_flags"), d.get("nbbo_bid"), d.get("nbbo_ask"),
                                  d.get("nbbo_bid_size"), d.get("nbbo_ask_size"), d.get("implied_volatility"),
                                  d.get("delta"), d.get("gamma"), d.get("theta"), d.get("vega"), d.get("open_interest"),
                                  d.get("multi_vol"), d.get("stock_multi_vol"), ch))
            r = self.spx[ch][m.hour * 60 + m.minute]
            r[0] += 1
            r[1 if sgn > 0 else 2 if sgn < 0 else 3] += size
            if zero:
                r[4] += 1
                r[5] += sgn * size * delta * 100
            lag = now - ex
            r[6] += lag
            r[7] = max(r[7], round(lag, 1))

    def write_tape(self, final=False):
        """the SPX / SPXW prints since the last part -> one zstd parquet part (typed here, off the receive thread)."""
        if not final and time.time() - self.tape_at < TAPE_EVERY:
            return
        self.tape_at = time.time()
        with self.lock:
            rows, self.tape = self.tape, []
            edge = time.time() - 1800
            if len(self.tape_seen) > 400000:
                self.tape_seen = {k: v for k, v in self.tape_seen.items() if v >= edge}
        if not rows:
            return
        try:
            import polars as pl

            def f(v):
                try:
                    x = float(v)
                    return x if x == x else None
                except (TypeError, ValueError):
                    return None

            def ms(v):
                if isinstance(v, (int, float)):
                    return int(v if v > 1e12 else v * 1000)
                try:
                    return int(datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp() * 1000)
                except ValueError:
                    return None
            cols = list(zip(*rows))
            df = pl.DataFrame({
                "executed_at": pl.Series([ms(v) for v in cols[0]], dtype=pl.Int64),
                "rx": pl.Series(cols[1], dtype=pl.Float64),
                "root": pl.Series([str(v or "") for v in cols[2]]),
                "expiry": pl.Series([str(v or "")[:10] for v in cols[3]]).str.to_date(strict=False),
                "option_type": pl.Series([str(v or "") for v in cols[4]]),
                "strike": pl.Series([f(v) for v in cols[5]], dtype=pl.Float64),
                "price": pl.Series([f(v) for v in cols[6]], dtype=pl.Float64),
                "size": pl.Series([int(f(v) or 0) for v in cols[7]], dtype=pl.Int32),
                "side": pl.Series(cols[8], dtype=pl.Int8),
                "tags": pl.Series([",".join(v) if isinstance(v, list) else str(v or "") for v in cols[9]]),
                "trade_code": pl.Series([str(v or "") for v in cols[10]]),
                "exchange": pl.Series([str(v or "") for v in cols[11]]),
                "report_flags": pl.Series([",".join(v) if isinstance(v, list) else str(v or "") for v in cols[12]]),
                "nbbo_bid": pl.Series([f(v) for v in cols[13]], dtype=pl.Float64),
                "nbbo_ask": pl.Series([f(v) for v in cols[14]], dtype=pl.Float64),
                "nbbo_bid_size": pl.Series([int(f(v) or 0) for v in cols[15]], dtype=pl.Int32),
                "nbbo_ask_size": pl.Series([int(f(v) or 0) for v in cols[16]], dtype=pl.Int32),
                "iv": pl.Series([f(v) for v in cols[17]], dtype=pl.Float32),
                "delta": pl.Series([f(v) for v in cols[18]], dtype=pl.Float32),
                "gamma": pl.Series([f(v) for v in cols[19]], dtype=pl.Float32),
                "theta": pl.Series([f(v) for v in cols[20]], dtype=pl.Float32),
                "vega": pl.Series([f(v) for v in cols[21]], dtype=pl.Float32),
                "open_interest": pl.Series([int(f(v) or 0) for v in cols[22]], dtype=pl.Int32),
                "multi_vol": pl.Series([int(f(v) or 0) for v in cols[23]], dtype=pl.Int32),
                "stock_multi_vol": pl.Series([int(f(v) or 0) for v in cols[24]], dtype=pl.Int32),
                "channel": pl.Series([str(v) for v in cols[25]]),
            })
            d = os.path.join(TAPE, f"date={self.day.isoformat()}")
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, f"part-{datetime.now(NY):%H%M%S}.parquet")
            df.write_parquet(p + ".tmp", compression="zstd")
            os.replace(p + ".tmp", p)
            self.tape_parts += 1
            self.tape_rows += len(rows)
        except Exception as e:                      # noqa: BLE001 -- the tape must never stop the shadow
            print(f"ws shadow tape write failed ({len(rows)} rows lost): {type(e).__name__} {str(e)[:120]}", flush=True)

    def prune(self):
        edge = time.time() - 900
        for name in ("seen_opt", "seen_nf"):
            cur = getattr(self, name)
            if len(cur) > 20000:
                setattr(self, name, {k: v for k, v in list(cur.items()) if v >= edge})

    def backfill(self, lost, rejoined):
        """refill the gap minutes from REST once the last one has closed (+ 90 s for REST to catch up)."""
        import positioning_map as P
        from concurrent.futures import ThreadPoolExecutor
        m0 = datetime.fromtimestamp(lost, NY); m1 = datetime.fromtimestamp(rejoined, NY)
        mins = list(range(m0.hour * 60 + m0.minute, m1.hour * 60 + m1.minute + 1))
        wait = (datetime(m1.year, m1.month, m1.day, m1.hour, m1.minute, tzinfo=NY).timestamp() + 60 + 90) - time.time()
        if wait > 0:
            time.sleep(wait)
        g = {"lost": round(lost, 1), "rejoined": round(rejoined, 1), "minutes": mins, "patched_flow": 0, "patched_opt": 0}
        try:
            uw = P.UW()
            for tk in rule_tickers():
                rows = uw.get(f"/stock/{tk}/net-prem-ticks", date=self.day.isoformat()).get("data") or []
                for x in rows:
                    t = datetime.fromisoformat(str(x["tape_time"]).replace("Z", "+00:00")).astimezone(NY)
                    m = t.hour * 60 + t.minute
                    if t.date() == self.day and m in mins:
                        self.nf_patch[tk][m] = (P.num(x.get("net_call_premium")) or 0.0) - (P.num(x.get("net_put_premium")) or 0.0)
                        g["patched_flow"] += 1
            occs = set()
            with self.lock:
                for c in self.opt.values():
                    occs |= set(c)
            for tk in OPT_TK:
                rows = uw.get(f"/stock/{tk}/option-contracts", expiry=self.day.isoformat()).get("data") or []
                occs |= {x["option_symbol"] for x in rows if x.get("option_symbol") and (P.num(x.get("volume")) or 0) > 0}

            def one(occ):
                return occ, uw.get(f"/option-contract/{occ}/intraday", date=self.day.isoformat()).get("data") or []
            with ThreadPoolExecutor(16) as ex:
                got = list(ex.map(one, sorted(occs)))
            with self.lock:
                for m in mins:                              # the gap minutes are REPLACED, not added to
                    for occ in list(self.opt.get(m, {})):
                        self.opt[m].pop(occ, None)
                for occ, rows in got:
                    for r in rows:
                        t = datetime.fromisoformat(str(r["start_time"]).replace("Z", "+00:00")).astimezone(NY)
                        m = t.hour * 60 + t.minute
                        if m not in mins:
                            continue
                        a, b = P.num(r.get("volume_ask_side")) or 0.0, P.num(r.get("volume_bid_side")) or 0.0
                        o = (P.num(r.get("volume_mid_side")) or 0.0) + (P.num(r.get("volume_no_side")) or 0.0)
                        if a + b + o > 0:
                            self.opt[m][occ] = [a, b, o, a + b + o]
                            g["patched_opt"] += 1
            g["calls"] = uw.calls
        except Exception as e:                      # noqa: BLE001 -- a shadow must never die over a backfill
            g["error"] = f"{type(e).__name__} {str(e)[:120]}"
        self.gaps.append(g)
        print(f"ws shadow gap {m0:%H:%M:%S}-{m1:%H:%M:%S}: refilled {g['patched_flow']} flow minutes, "
              f"{g['patched_opt']} contract-minutes{' ' + g['error'] if 'error' in g else ''}", flush=True)

    def flush(self):
        self.prune()
        with self.lock:
            opt = {str(m): {o: v for o, v in c.items()} for m, c in self.opt.items()}
            gaps = {"gaps": list(self.gaps), "duplicates": dict(self.dups)}
            nfp = {tk: {str(m): v for m, v in mm.items()} for tk, mm in self.nf_patch.items()}
        for name, obj in (("gaps.json", gaps), ("net_flow_patch.json", nfp)):
            p = os.path.join(self.dir, name)
            json.dump(obj, open(p + ".tmp", "w"))
            os.replace(p + ".tmp", p)
        with self.lock:
            lat = {str(m): {"n": len(v), "median": round(st.median(v), 3), "p90": round(sorted(v)[int(0.9 * (len(v) - 1))], 3)}
                   for m, v in self.lat.items() if v}
            ltk = {tk: {str(m): list(v) for m, v in mm.items()} for tk, mm in self.late.items()}
        with self.lock:
            spx = {ch: {str(m): [round(x, 3) if isinstance(x, float) else x for x in v] for m, v in mm.items()}
                   for ch, mm in self.spx.items()}
        for name, obj in (("opt_minutes.json", opt), ("latency.json", lat), ("latency_tk.json", ltk), ("spx_minutes.json", spx)):
            p = os.path.join(self.dir, name)
            json.dump(obj, open(p + ".tmp", "w"))
            os.replace(p + ".tmp", p)
        self.nf.flush()
        self.write_tape()


def run_session(day):
    try:
        import uw_ws_compat as websocket      # permessage-deflate: UW requires compression from 2026-12-20
    except ImportError:
        import websocket
        print("WARNING: uw_ws_compat / websockets unavailable -- websocket-client has NO compression; UW stops "
              "sending data to uncompressed connections from 2026-12-20", flush=True)
    sh = Shadow(day)
    key = os.getenv("UW_API_KEY", "").strip()
    tks = rule_tickers()

    state = {"joined_before": False}

    def on_open(ws):
        for t in tks:
            ws.send(json.dumps({"channel": f"net_flow:{t}", "msg_type": "join"}))
        for t in OPT_TK:
            ws.send(json.dumps({"channel": f"option_trades:{t}", "msg_type": "join"}))
        for t in IDX_TEST:                                  # SPX websocket test (2026-11-28), separate output
            ws.send(json.dumps({"channel": f"option_trades:{t}", "msg_type": "join"}))
        print(f"ws shadow {day}: joined net_flow x{len(tks)}, option_trades x{len(OPT_TK)} + index test {IDX_TEST}", flush=True)
        # a RE-join: everything since the last message received is a gap -> refill it from REST in the background
        if state["joined_before"] and sh.last_rx is not None:
            th = threading.Thread(target=sh.backfill, args=(sh.last_rx, time.time()), daemon=True)
            th.start()
            state.setdefault("fills", []).append(th)
        state["joined_before"] = True

    def on_error(ws, e):
        print(f"ws shadow error: {type(e).__name__} {str(e)[:120]}", flush=True)

    attempt = 0
    while True:
        now = datetime.now(NY)
        if now.date() != day or now.hour * 60 + now.minute >= OFF:
            break
        ws = websocket.WebSocketApp(f"wss://api.unusualwhales.com/socket?token={key}", on_open=on_open,
                                    on_message=sh.on_message, on_error=on_error)
        th = threading.Thread(target=lambda: ws.run_forever(ping_interval=20, ping_timeout=10), daemon=True)
        started = time.time()
        th.start()
        while th.is_alive():
            time.sleep(15)
            sh.flush()
            now = datetime.now(NY)
            if now.date() != day or now.hour * 60 + now.minute >= OFF:
                ws.close()
                break
        # BACKOFF: 5 s after a connection that lived, doubling to 60 s while they keep dying within a minute
        attempt = 0 if time.time() - started >= 60 else attempt + 1
        time.sleep(min(60, 5 * 2 ** attempt) + random.uniform(0, 1))
    for th in state.get("fills", []):                      # a gap near the close: let its refill land first
        th.join(timeout=300)
    sh.flush()
    sh.write_tape(final=True)
    print(f"ws shadow {day}: done, {sh.msgs} messages, SPX tape {sh.tape_rows:,} prints in {sh.tape_parts} parts", flush=True)


def main():
    import market_calendar as MC
    while True:
        now = datetime.now(NY)
        mod = now.hour * 60 + now.minute
        if MC.is_trading_day(now.date()) and ON <= mod < OFF:
            try:
                run_session(now.date())
            except Exception as e:                   # noqa: BLE001 -- a shadow must never crash-loop the box
                print(f"ws shadow failed: {type(e).__name__} {str(e)[:160]}", flush=True)
                time.sleep(60)
        time.sleep(30)


if __name__ == "__main__":
    main()

"""
reconstruct_condor_day.py -- rebuild a practice-condor day the live tracker missed (user, 2026-12-08: the 12-07 Webull
US_OPTION lapse left no am implied-move band, so condor_practice skipped every track). Same rules as condor_practice.py,
with the UW LAKE in place of live quotes:

  BAND    _implied_move_cache/{day}.parquet "am" row (09:35 same-day ATM straddle + 09:35 spot, the lake version of the
          bot's Webull 09:36 take) x implied_move.RATIOS[tk]["am"][0.65] -> hi65 / lo65.
  QUOTES  lake/silver/option-contracts-1m bid_close / ask_close, the last bar within 30 min (age kept -> STALE flag
          at > 10 min, as live). EXIT legs with no bar in the last 10 min = intrinsic + $0.01 (check_band_followups.xquote).
  SPOT    the median underlying_close the lake stamped on that minute's bars.
  RUNS    every 5 minutes 09:40..15:55 like the timer: entries at 09:40 (am) / 13:00 (pm), marks, L1, touch, exit 15:55.
  FILLS   condor_practice's: mid -$0.08 / +$0.06 per contract, $0.36 fees per condor.
Output: the day file (marked "reconstructed") + per-track (day_pnl, low, traded) exactly as condor_practice folds them.
Writes nothing on the box -- apply_reconstructed() is run there separately.

    python reconstruct_condor_day.py 2026-12-07 HISTORY.json OUT.json
"""
from __future__ import annotations

import bisect
import datetime as dt
import json
import sys

import condor_practice as CP


def main(day_s, hist_path, out_path):
    import polars as pl
    import check_ic_vol_trade as VT
    import check_band_followups as BF
    import implied_move as IM
    day = dt.date.fromisoformat(day_s)
    path = f"lake/silver/option-contracts-1m/date={day_s}/bars.parquet"
    book = VT.day_book(path, day)
    U = BF.upaths(path, day)
    st = pl.read_parquet(f"_implied_move_cache/{day_s}.parquet")
    st = st.filter((pl.col("win") == "am") & (pl.col("expiry") == pl.col("date")))
    bands = {r["root"]: (float(r["spot"]), float(r["strad"])) for r in st.iter_rows(named=True) if r["strad"]}
    hist = json.load(open(hist_path))
    c = CP.CFG_DEFAULT          # the box's live/condor_practice/config.json == the default (checked 12-08)
    W, lots = float(c["wing"]), int(c["lots"])

    def chain_at(tk, m, look=30):
        out = {}
        for (e, typ, k), (mods, b, a) in book.get(tk, {}).items():
            if e != day:
                continue
            q = VT.quote(book[tk], (e, typ, k), m, look)
            if q is None:
                continue
            i = bisect.bisect_right(mods, m) - 1
            out[("C" if typ == "call" else "P", float(k))] = (q[0], q[1], (m - mods[i]) * 60)
        return out

    def exit_chain(tk, m, pos):
        ch = {}
        for r, k, _s in CP.legs_of(pos):
            q = BF.xquote(VT, book[tk], (day, "call" if r == "C" else "put", k), m, U.get(tk))
            if q is not None:
                ch[(r, k)] = (q[0], q[1], 0)
        return ch

    def spot(tk, m):
        u = U.get(tk) or {}
        ms = [x for x in u if x <= m]
        return u[max(ms)] if ms else None

    def hhmm(m):
        return f"{m // 60:02d}:{m % 60:02d}"

    D = dict(day=day_s, cfg=c, pos={}, marks=[], status="open", reconstructed=True,
             note="RECONSTRUCTED 2026-12-08 from the UW lake (Webull US_OPTION lapse 12-07: no live am band). "
                  "Band = lake 09:35 straddle x the live ratios; quotes = lake 1-min bid/ask; exit legs with no bar in "
                  "10 min = intrinsic + $0.01.")
    for m in range(CP.ENTRY_FROM + 3, CP.EXIT_AT + 1, 5):          # 09:40, 09:45, ... 15:55 (timer runs)
        now = hhmm(m)
        for tk in c["tickers"]:                                     # am entries
            if tk in D["pos"] or tk not in bands:
                continue
            A, S = bands[tk]
            up, dn = IM.RATIOS[tk]["am"][0.65]
            hi, lo = round(A + up * S, 2), round(A - dn * S, 2)
            ch = chain_at(tk, m)
            calls = sorted(k for r, k in ch if r == "C")
            puts = sorted(k for r, k in ch if r == "P")
            kc = next((k for k in calls if k >= hi), None)
            kp = next((k for k in reversed(puts) if k <= lo), None)
            rg = CP.regime(hist, tk, day_s, c["regime_n"])
            if kc is None or kp is None or ("C", kc + W) not in ch or ("P", kp - W) not in ch:
                if m >= CP.ENTRY_GIVEUP:
                    D["pos"][tk] = dict(skipped="strikes not quoted")
                continue
            pos = dict(kc=kc, kp=kp, W=W, A=round(A, 2), S=round(S, 3), hi=hi, lo=lo, regime=rg,
                       wild=bool(rg is not None and rg >= c["vol_cut"]))
            q = [ch[(r, k)] for r, k, _s in CP.legs_of(pos)]
            credit = (CP.mid(q[0]) - CP.SELL_C / 100) + (CP.mid(q[1]) - CP.SELL_C / 100) - (CP.mid(q[2]) + CP.BUY_C / 100) \
                - (CP.mid(q[3]) + CP.BUY_C / 100)
            if credit <= 0:
                if m >= CP.ENTRY_GIVEUP:
                    D["pos"][tk] = dict(skipped=f"no credit ({credit:.2f})")
                continue
            pos.update(entry_at=now, credit=round(credit, 4), credit_mid=round(CP.debit_mid(ch, pos)[0], 4),
                       stale=[f"{r}{k:g}" for (r, k, _s), x in zip(CP.legs_of(pos), q) if x[2] > CP.STALE_S],
                       entry_quotes={f"{r}{k:g}": [x[0], x[1]] for (r, k, _s), x in zip(CP.legs_of(pos), q)},
                       low=0.0, touched=None)
            D["pos"][tk] = pos
        for tk in c["tickers"]:                                     # 13:00 pm entries
            key = f"{tk}@13"
            if key in D["pos"] or m < CP.PM_AT or tk not in bands:
                continue
            A, S = bands[tk]
            up, dn = IM.RATIOS[tk]["am"][0.65]
            sp = spot(tk, m)
            f = ((CP.M_C - m) / (CP.M_C - CP.M_A)) ** 0.5
            hi, lo = sp + up * S * f, sp - dn * S * f
            ch = chain_at(tk, m)
            calls = sorted(k for r, k in ch if r == "C")
            puts = sorted(k for r, k in ch if r == "P")
            kc = next((k for k in calls if k >= hi), None)
            kp = next((k for k in reversed(puts) if k <= lo), None)
            if kc is None or kp is None or ("C", kc + W) not in ch or ("P", kp - W) not in ch:
                if m >= CP.PM_GIVEUP:
                    D["pos"][key] = dict(skipped="strikes not quoted", pm=True)
                continue
            pos = dict(kc=kc, kp=kp, W=W, A=round(A, 2), S=round(S, 3), hi=round(hi, 2), lo=round(lo, 2), spot_in=sp,
                       scale=round(f, 3), pm=True, regime=None, wild=False)
            q = [ch[(r, k)] for r, k, _s in CP.legs_of(pos)]
            credit = (CP.mid(q[0]) - CP.SELL_C / 100) + (CP.mid(q[1]) - CP.SELL_C / 100) - (CP.mid(q[2]) + CP.BUY_C / 100) \
                - (CP.mid(q[3]) + CP.BUY_C / 100)
            if credit <= 0:
                continue
            pos.update(entry_at=now, credit=round(credit, 4), credit_mid=round(CP.debit_mid(ch, pos)[0], 4),
                       stale=[f"{r}{k:g}" for (r, k, _s), x in zip(CP.legs_of(pos), q) if x[2] > CP.STALE_S],
                       entry_quotes={f"{r}{k:g}": [x[0], x[1]] for (r, k, _s), x in zip(CP.legs_of(pos), q)},
                       low=0.0, touched=None)
            D["pos"][key] = pos
        marks = {}
        for tk, pos in D["pos"].items():                            # marks / L1 / exit
            if "credit" not in pos or pos.get("exit") is not None:
                continue
            ut = tk.split("@")[0]
            sp = spot(ut, m)
            if sp and pos["touched"] is None and (sp >= pos["kc"] or sp <= pos["kp"]):
                pos["touched"] = now
            if m >= CP.EXIT_AT:
                dc = CP.close_user(exit_chain(ut, m, pos), pos)
                pos["exit"], pos["exit_at"] = round(dc, 4), now
                pos["pnl"] = round((pos["credit"] - dc) * 100 - CP.FEE, 2)
                if pos.get("l1_pnl") is None:
                    pos["l1_pnl"] = pos["pnl"]
                if sp and not pos.get("pm"):
                    hist.setdefault(tk, {})[day_s] = dict(A=pos["A"], S=pos["S"], close=sp, src="reconstructed")
                continue
            ch = chain_at(ut, m, look=10)
            dm, _q = CP.debit_mid(ch, pos)
            if dm is None:
                continue
            open_pnl = round((pos["credit"] - dm) * 100 - CP.FEE, 2)
            pos["low"] = min(pos["low"], open_pnl)
            if pos.get("l1_at") is None and dm - pos["credit_mid"] >= pos["credit_mid"]:
                dc = CP.close_user(ch, pos)
                if dc is not None:
                    pos["l1_at"] = now
                    pos["l1_pnl"] = round((pos["credit"] - dc) * 100 - CP.FEE, 2)
            marks[tk] = [open_pnl, pos["l1_pnl"] if pos.get("l1_at") else open_pnl]
        if marks:
            D["marks"].append(dict(t=now, **marks))
    D["status"], D["updated"] = "done", "reconstructed"
    traded = {tk: p for tk, p in D["pos"].items() if "credit" in p}
    tracks = {}
    for name, key, j in (("hold", "pnl", 0), ("L1", "l1_pnl", 1), ("wild", "pnl", 0), ("pm", "pnl", 0), ("qqq", "pnl", 0)):
        use = {tk: p for tk, p in traded.items()
               if (name == "pm") == bool(p.get("pm")) and (name != "wild" or p.get("wild")) and (name != "qqq" or tk == "QQQ")}
        mult = lots * (len(c["tickers"]) if name == "qqq" else 1)
        day_pnl = sum(p[key] for p in use.values()) * mult
        low = min([sum(mk[tk][j] for tk in use if tk in mk) * mult for mk in D["marks"]] + [0.0])
        tracks[name] = dict(day_pnl=round(day_pnl, 2), low=round(low, 2), traded=bool(use))
    json.dump(dict(day=D, tracks=tracks, hist=hist), open(out_path, "w"), indent=1)
    for tk, p in D["pos"].items():
        if "credit" in p:
            print(f"{tk:7} band {p['lo']:.2f}-{p['hi']:.2f}  short {p['kp']:g}P / {p['kc']:g}C  credit ${p['credit'] * 100:.0f}  "
                  f"in {p['entry_at']}  low ${p['low']:.0f}  touched {p['touched']}  L1 {p.get('l1_at')} ${p['l1_pnl']:+.2f}  "
                  f"exit ${p['exit'] * 100:.0f}  pnl ${p['pnl']:+.2f}/condor  stale {p['stale']}")
        else:
            print(tk, p)
    for k, v in tracks.items():
        print(f"track {k:5} day ${v['day_pnl']:+.2f}  low ${v['low']:.2f}  traded {v['traded']}")


if __name__ == "__main__":
    main(*sys.argv[1:4])

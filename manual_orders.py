"""
manual_orders.py
================
Discretionary orders fired from flow_viewer, executed by bot_runner.

🚨 THE VIEWER NEVER PLACES AN ORDER. It writes a REQUEST file; bot_runner picks
it up, validates it and executes. That is deliberate:
  - only one process ever holds Webull credentials or an order connection
  - the marketable-limit convention, the allocator and the ledger stay in ONE
    place instead of being reimplemented in a web handler
  - the resulting position lives in bot_runner's memory, so the EOD flatten and
    the entry block work on it automatically rather than by remembering to

🚨 ARMING IS SEPARATE FROM DRY_RUN, ON PURPOSE
    `DRY_RUN` means "the BOT sends nothing". If manual orders rode on it, the
    startup banner would read `DRY_RUN = True` while real orders were leaving
    the machine -- and that banner is exactly what you check to confirm you are
    safe. `MANUAL_TRADING_ARMED` is independent, defaults False, and is echoed
    into live/state.json so the chart and the engine can never disagree.

POSITION HANDLING -- chosen by the user 2026-09-22
    Manual fills are NOT adopted into the bot's bracket logic: no trail, no
    stop. Two things are enforced anyway:
      1. AN ENTRY BLOCK. `active_snipes` is what the scanner's guard keys on,
         so without this the bot would happily open its own IWM position on top
         of a manual one and double the exposure. Only while the bot is LIVE
         since 2026-11-05: a paper position is no exposure (_bot_blocks).
      2. AN EOD FLATTEN, which TRUMPS "unmanaged". A 0DTE with no stop that is
         simply forgotten expires worthless; the user has done it before. This
         is the one exit that protects against absence rather than price.

VALIDATION, all of it before anything is sent
    armed · known contract with a live quote · qty and premium caps · a price
    collar against the live mid, so a stale quote cannot fill something absurd.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import time

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "orders")
STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live",
                     "manual_positions.json")

ALLOWED = {"IWM", "SPY", "QQQ"}

# 🚨 CONTRACTS TRACKED FOR THE HAND, NOT FOR THE BOT.
# The deployed rules for these three are CALL-only (SPY CHOP CALL, QQQ HIVOL
# CALL, IWM HIVOL CALL), so `_determine_required_dtes` only ever asked for
# calls, only calls were subscribed on MQTT, and the strike strip could show
# nothing else. Discretionary trading needs both sides.
#
# THIS CANNOT MAKE THE BOT TRADE A PUT. The basket is INVENTORY; config.RULES
# is AUTHORITY. bot_runner derives its direction from flow momentum and then
# requires `_match_rule(ticker, direction, state)` to return an enabled rule
# for that exact (ticker, direction) pair -- there is no SPY/QQQ/IWM PUT rule,
# so the scanner hits `if not trade_rules: continue` and the extra contracts
# sit in memory unused. They cost MQTT subscriptions (~25 more) and nothing
# else. Adding a PUT rule to config.RULES is what would change behaviour, and
# that is a research decision, not this one.
EXTRA_DIRECTIONS = {"IWM": ("PUT",), "SPY": ("PUT",), "QQQ": ("PUT",)}

MAX_CONTRACTS = 20
# 🚨 A CEILING, NOT THE CAP. The binding limit is a fraction of REAL account
# cash -- see max_premium(). A fixed $5,000 was 2.5x the actual account on
# 2026-09-24, so the desk would happily stage an order the broker had to
# reject, and the viewer's "over the cap" warning could never fire.
MAX_PREMIUM = 5_000.0          # dollars per order, absolute ceiling
# Self-discipline on top of buying power: the most of it one order may spend.
#
# 🚨 THIS WAS 1.0 -- I.E. NO LIMIT AT ALL -- UNTIL 2026-09-26.
# That was defensible while the account held test money and buying power was
# itself the binding constraint: the worst case was losing a few hundred dollars
# you had already written off. It stops being defensible the moment the account
# is funded, because "no extra limit" means one mistyped quantity on one 0DTE
# can commit the entire balance to a contract that may be worth nothing by
# 16:00. A cap whose value is 100% is not a cap, it is a comment.
#
# 0.20 is the figure to start from: five independent mistakes to lose the
# account rather than one, and still ample for the 1-3 contract orders this desk
# actually sends. Raise it deliberately, per-environment, not by editing this
# line -- and note that this is a fraction of REAL option buying power, so it
# tightens automatically as the account shrinks.
MANUAL_MAX_PREMIUM_PCT = float(
    (os.getenv("MANUAL_MAX_PREMIUM_PCT") or "0.20").strip() or 0.20)
# 🚨 THE BINDING LIMIT SINCE 2026-10-08: TOTAL exposure, not per order. The
# operator day-trades every morning and wanted "25% at any given time, rather
# than per trade". A per-order fraction of BUYING POWER never caps the total:
# each fill shrinks buying power, so 25% + 25% of the rest + ... approaches
# 100%. So: everything manually in play -- open holds at cost, pending entries
# at their limit -- may not exceed this fraction of the ACCOUNT (net
# liquidation value, which does not shrink when you buy). A new order gets
# whatever room is left, and never more than real buying power.
MANUAL_MAX_EXPOSURE_PCT = float(
    (os.getenv("MANUAL_MAX_EXPOSURE_PCT") or "0.25").strip() or 0.25)

_CASH = {"v": None, "at": 0.0, "dt": None}
# Was 300s; the operator wanted the balance fresher (2026-10-07). One Webull
# account call per TTL, made from the viewer's snapshot tick. A fill also
# expires it at once (_cash_stale), so the cap and the readout move with the
# trade instead of up to a TTL later.
CASH_TTL_S = float((os.getenv("MANUAL_CASH_TTL_S") or "30").strip() or 30)


def _cash_stale():
    """A fill changed the balance: the next account_cash() reads fresh."""
    _CASH["at"] = 0.0


def account_cash(eng, force=False):
    """REAL option buying power, never the paper bankroll.

    🚨 DRY_RUN's PAPER_EQUITY ($30k by default) is a research device -- it
    keeps the bot's capital gate deterministic regardless of what is in the
    linked account (bot_runner:1189). Manual orders spend ACTUAL money
    whatever DRY_RUN says, so sizing them off that number would let a $68
    account stage $5,000 orders. Same separation as ARMED vs DRY_RUN.

    🚨 THE FIELD NAMES ARE FROM THE ACTUAL PAYLOAD, NOT FROM GUESSES.
    The first version tried cash_balance / buying_power / net_liquidation and
    matched NONE of them, so it silently fell back to a constant that was
    larger than the whole account. Observed 2026-09-24:
      total_net_liquidation_value, total_cash_balance, total_market_value,
      day_trades_left, account_currency_assets[0].{option_buying_power,
      cash_balance, day_buying_power, net_liquidation_value}
    `option_buying_power` is the one that governs buying an option, so it is
    preferred over cash.

    Cached for CASH_TTL_S. Returns None only if it has NEVER been read.
    """
    if not force and _CASH["v"] is not None and \
            time.time() - _CASH["at"] < CASH_TTL_S:
        return _CASH["v"]
    try:
        h = eng.webull.get_account_health() or {}
        assets = h.get("account_currency_assets") or []
        node = assets[0] if isinstance(assets, list) and assets else {}
        for src, keys in ((node, ("option_buying_power", "day_buying_power",
                                  "cash_balance", "net_liquidation_value")),
                          (h, ("total_cash_balance",
                               "total_net_liquidation_value"))):
            for k in keys:
                v = src.get(k)
                if v not in (None, ""):
                    nlv = node.get("net_liquidation_value")
                    if nlv in (None, ""):
                        nlv = h.get("total_net_liquidation_value")
                    try:
                        nlv = float(nlv) if nlv not in (None, "") else None
                    except (TypeError, ValueError):
                        nlv = None
                    _CASH.update(v=float(v), at=time.time(), nlv=nlv,
                                 dt=h.get("day_trades_left"))
                    return _CASH["v"]
        print(f"  ⚠️ account_cash: no known balance field in {sorted(h)}")
    except Exception as e:                      # noqa: BLE001 -- deliberate
        print(f"  ⚠️ account_cash: {type(e).__name__}: {e}")
    # keep the LAST GOOD value rather than inventing one -- a transient API
    # blip must not raise the cap
    _CASH["at"] = time.time()
    return _CASH["v"]


def in_play(eng):
    """Dollars manually committed right now: open holds at cost (qty x entry),
    pending entries at their limit. Exits in flight still count until the
    fill pops the hold -- the money is not back until then."""
    tot = 0.0
    for pos in (load_positions(eng) or {}).values():
        try:
            px = pos.get("limit") if pos.get("pending") else pos.get("entry")
            tot += float(px or 0) * float(pos.get("qty") or 0) * 100
        except (TypeError, ValueError):
            continue
    return tot


def max_premium(eng):
    """(cap_dollars, basis) for the NEXT discretionary order.

    The tightest of: MAX_PREMIUM; MANUAL_MAX_PREMIUM_PCT of buying power (per
    order); and the room left under MANUAL_MAX_EXPOSURE_PCT of the account
    once everything already in play is counted (in_play).

    🚨 UNREADABLE MEANS ZERO, NOT A DEFAULT. A cap we cannot compute is not a
    cap. Returning a constant here is how a $68 account got a $250 allowance
    on the first attempt at this function; refusing is the only safe answer,
    and the message says exactly why.
    """
    bp = account_cash(eng)
    if bp is None:
        return 0.0, "buying power unreadable — orders refused until it reads"
    if bp <= 0:
        return 0.0, "no option buying power"
    used = in_play(eng)
    nlv = _CASH.get("nlv")
    acct = nlv if nlv and nlv > 0 else bp + used
    room = max(0.0, acct * MANUAL_MAX_EXPOSURE_PCT - used)
    cap = max(0.0, min(MAX_PREMIUM, bp * MANUAL_MAX_PREMIUM_PCT, room))
    basis = (f"{MANUAL_MAX_EXPOSURE_PCT:.0%} of ${acct:,.2f} account at any time"
             f" — ${used:,.0f} in play, ${room:,.0f} left")
    if cap < room:
        basis += (f"; per order: ${MAX_PREMIUM:,.0f} ceiling" if cap == MAX_PREMIUM
                  else f"; per order: ${cap:,.0f} of ${bp:,.2f} buying power")
    return cap, basis


# ---- the day goal (operator, 2026-10-12) ----------------------------------
# A FLAG, never a gate. Once the account's net gain for the day reaches
# MANUAL_DAY_GOAL_PCT (+5%) the staging panel says so, and it STAYS said for
# the rest of the day, with the peak, after the gain slips back. 10-12: the
# first trade made +5.3% by 11:50 and five stop-outs gave it all back by
# 12:21 -- the flag is for the moment it is easiest to forget.
#
# Gain = NLV now vs the day's START, kept in a file so a restart cannot reset
# it. The start is the first NLV read of the ET day less any P&L already
# booked today in LEDGER, so a mid-day restart still measures from the open.
# NLV carries open positions at Webull's marks, and a deposit or withdrawal
# during the day reads as gain or loss.
DAY_GOAL_PCT = float(os.getenv("MANUAL_DAY_GOAL_PCT") or 0.05)
DAY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live",
                        "day_nlv.json")


def _realized_on(day):
    """P&L of manual round trips closed on ET date `day`, from LEDGER."""
    from zoneinfo import ZoneInfo
    ny, tot = ZoneInfo("America/New_York"), 0.0
    try:
        with open(LEDGER, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("kind") == "close" and r.get("pnl") is not None and \
                            _dt.datetime.fromtimestamp(r["ts"], ny).date().isoformat() == day:
                        tot += float(r["pnl"])
                except (ValueError, KeyError, TypeError):
                    continue
    except OSError:
        pass
    return tot


def day_gain(eng):
    """Today's net account gain vs the start of the day, with the goal flag
    and the peak. None until NLV has been read at least once."""
    account_cash(eng)
    nlv = _CASH.get("nlv")
    if not nlv or nlv <= 0:
        return None
    today, now = _et_today(), int(time.time())
    st = _read(DAY_FILE) or {}
    dirty = False
    # 🚨 THE DAY STARTS AT 09:25 ET, NOT AT THE FIRST READ AFTER MIDNIGHT (2026-11-21). The bot runs all night, so
    # the first read of the date used to be ~00:00; on 11-19 that was BEFORE a deposit posted, and at 03:46 the
    # deposit read as the day's gain ("DAY GOAL +5232%") for the whole session. Transfers post
    # overnight or pre-market, so measuring from the 09:25 read keeps them out. A transfer made DURING the session
    # still reads as gain / loss -- make withdrawals before 09:25.
    from zoneinfo import ZoneInfo
    _n = _dt.datetime.now(ZoneInfo("America/New_York"))
    if (st.get("date") != today or not st.get("start")) and _n.hour * 60 + _n.minute < 9 * 60 + 25:
        return None
    if st.get("date") != today or not st.get("start"):
        booked = _realized_on(today)
        st = dict(date=today, start=round(nlv - booked, 2), start_at=now,
                  booked_at_start=round(booked, 2), peak_pct=0.0,
                  peak_at=now, hit_at=None)
        dirty = True
    start = float(st["start"])
    pct = (nlv - start) / start
    if round(pct, 4) > (st.get("peak_pct") or 0.0):
        st.update(peak_pct=round(pct, 4), peak_at=now)
        dirty = True
    if pct >= DAY_GOAL_PCT and not st.get("hit_at"):
        st["hit_at"] = now
        dirty = True
        _event(True, f"DAY GOAL reached: {pct:+.1%} (+${nlv - start:,.2f}) "
                     f"— consider the sideline")
    if dirty:
        try:
            _write_atomic(DAY_FILE, st)
        except OSError as e:
            print(f"  ⚠️ day goal file write failed: {type(e).__name__}: {e}")
    return dict(goal=DAY_GOAL_PCT, start=round(start, 2), nlv=round(nlv, 2),
                pnl=round(nlv - start, 2), pct=round(pct, 4),
                peak_pct=st.get("peak_pct"), peak_at=st.get("peak_at"),
                hit_at=st.get("hit_at"))
# 🚨 THE COLLAR GATES ON SPREAD WIDTH, NOT ON LIMIT-vs-MID.
# The first version compared the limit to the mid -- but the limit IS derived
# from the mid (min(mid+0.01, ask)), so it can never be more than ~1c away and
# the check could never fire. A bid 0.10 / ask 3.00 quote (a 187% spread,
# plainly stale) passed it and filled at 1.56. Spread width is the thing that
# actually says "do not trust this quote". IWM/SPY/QQQ 0DTE normally run
# 1-4% of mid, so 15% is loose enough for a genuinely fast tape and still
# rejects a blown-out book.
MAX_SPREAD_PCT = 0.15
MAX_QUOTE_AGE = 20.0           # seconds; live_option_quotes carries a timestamp
EOD_FLATTEN_MOD = 15 * 60 + 55  # 15:55 ET
# 🚨 NO ENTRIES BEFORE THE 09:30 BELL (2026-10-19). Cboe now trades these
# options 07:30-09:25 ET (Global Trading Hours), so from Monday the quotes this
# module prices a marketable limit off are LIVE before the open -- thin and
# wide, not yesterday's frozen close. Webull's OpenAPI trades options in
# regular hours only, so a pre-open buy would rest until 09:30 at a limit set
# off a pre-market book, or be refused by the broker. Refused here instead,
# with a reason. Exits are never gated (a 0DTE hold cannot exist pre-open).
RTH_OPEN_MOD = 9 * 60 + 30
PRE_OPEN_MSG = ("before the 09:30 open — no new positions (pre-market option "
                "quotes are Cboe GTH, and the broker API trades options in "
                "regular hours only)")

# ---- exits ---------------------------------------------------------------
EXIT_MARKETABLE = "marketable"
EXIT_911 = "911"
EXIT_CHASE = "chase"
# unfilled this long -> cancel and re-price. Was 20s; on 2026-09-28 a 0DTE
# bid ran away from a marketable close in well under that, so 10s. 5s since
# 2026-11-24: of 285 marketable exits filled since September, 93% filled within
# 4s (the 3s status poll is most of that) and 98% within 8s -- a stall past 5s
# is the bid running away, not an order on its way.
EXIT_CHASE_S = 5.0
# 🚨 THE CHASE FOLLOWS THE BID; IT DOES NOT DIVE (user, 2026-11-24). Until today
# a stalled exit was re-sent ONCE at the 911 price (half the bid), and of 26
# such re-prices since September Webull CANCELLED 17 within ~2.6s (no reason
# given -- consistent with option exchanges' limit-order price protection,
# which rejects a sell priced far below the bid) and 9 filled. A cancelled
# re-price restored the hold and WAITED for a click, so the position sat with
# no working exit (2026-11-24 09:35: 28s). Now each
# stall cancels and re-sells at the LIVE bid less a small cushion, round after
# round. An exit cancelled by anyone but us (the Webull app, or the broker)
# restores the hold and is NOT re-sent: the user confirmed 2026-11-26 that the
# stalled exits of 11-24/25 were cancelled by hand, so a re-send would fight
# a cancel made on purpose (the 11-24 BROKER_RESEND_MAX path, removed).
CHASE_CUSHION = (0.05, 0.10)      # bid - max($0.05, 10% of bid)
CUSHION_911 = (0.10, 0.20)        # 911: bid - max($0.10, 20%), floored at EXIT_FLOOR_FRAC of the bid
CHASE_WARN_ROUNDS = 5             # from this round on, every re-price also says CHECK THE BROKER
NO_BID_ASK_MAX = 0.05             # EOD sweep: no bid + ask <= this (or none) on an expiring contract = worthless, not chased
NO_BID_AGE_MAX = 30.0             # ...judged only on a quote at most this old (s); otherwise we cannot tell, and it sells
REPLACE_POLL_S = 1.5              # status poll while a cancel-for-re-price is in flight (else STATUS_POLL_S)
# 🚨 A REPLACE IS CANCEL -> CONFIRMED -> PLACE, NEVER CANCEL + PLACE. Until the
# broker confirms the cancel, the contract is still committed to the old SELL,
# and a second SELL for the same quantity is refused as "in excess of current
# holding quantity" (OPENAPI_OPTION_LONG_POSITION_MUST_BE_CLOSE_THAN_SELL_SHORT).
# That is exactly what happened 2026-09-28 13:20:23: the escalation was
# rejected, the rejection was logged as "sent", and a live IWM 0DTE sat with
# NO working exit for four minutes until it was closed from the phone.
# ---- underlying TP/SL (operator design, 2026-09-28) ----------------------
# A manual hold can carry a take-profit and/or stop-loss on the UNDERLYING's
# price, set by T/S + click on the viewer chart, on a live hold or on a staged
# order (attached when it fills). Webull cannot trigger an option order off
# another instrument's price (its only linked type, OTO, triggers on a FILL),
# so the BOT watches: _check_levels, every loop pass, against its own live
# spot. When spot has stayed at/through a level for UL_CONFIRM_S -- one bad
# print cannot fire it -- the hold is closed through flatten(): marketable,
# escalating to 911 on a stall, exactly like the Close button. Theta is left
# to you; the 15:55 flatten still applies. Levels live on the hold record, so
# they survive a restart -- but NOTHING watches them while the bot is down.
UL_CONFIRM_S = 2.0             # spot must hold through the level this long
UL_STALE_S = 30.0              # no underlying tick for this long -> say "blind"
EXIT_REPLACE_WAIT_S = 6.0      # cancel unconfirmed this long -> send it again
EXIT_RETRY_S = 1.0             # a rejected exit is re-sent after this
EXIT_RETRY_MAX = 5             # sends in total, then it is on you
# ...and the AUTOMATIC exits (sweep, levels) wait this long before another round.
# "On you" used to last one loop pass: on 2026-11-05 a restart adopted a position
# after the close and the sweep sent 36,540 SELLs in 6 hours, all refused. A
# button press is never held back by this; you can always try again yourself.
EXIT_COOLDOWN_S = 30.0
# 🚨 A QUEUED ENTRY GOES STALE. A request waits in live/orders until the loop reads
# it. On 2026-11-06 two clicks waited about a minute through a stall and only the
# arming check stopped them; with the window open they would have opened positions
# at whatever the price had become. The click was a decision about THAT price. Exits
# and 911 never expire: being out late beats not being out.
STALE_ENTRY_S = 10.0
# An unfilled ENTRY is not chased. An exit must happen at almost any price; an
# entry is optional, and a marketable limit that has not filled in 20s means
# the book moved away -- the setup you pressed the button on is gone. Chasing
# it is how you buy the top of the move you were trying to catch.
ENTRY_CHASE_S = 20.0
# AGGR (user, 2026-11-24: "late on the trigger at least twice this morning"). The normal entry limit is
# min(mid + 0.01, ask) -- with SPY 0DTE spreads of 1-2c at the open that is already the ask, and the misses come from
# the ask moving between the quote and the order's arrival. AGGR sends ask + AGGR_CUSHION instead: a marketable limit
# still fills at the best ask on arrival, so the cushion is only spent when the ask has just jumped. Measured on the
# 11-19/20/23 tape (SPY 0DTE within $1, 09:30-09:52): the ask rose >= 5c within 1 s 6-18% of the time, >= 10c 0-5%.
# The cushion is fixed here, never taken from the request; the request only says aggr true/false. The 20 s
# no-chase cancel, the premium cap and the spread collar all still apply.
AGGR_CUSHION = 0.05


# 🚨 EXIT AGGR (user, 2026-11-26: "1/4 of a second is all it takes"). The tape for the two stalled closes showed REAL
# bids, not stale quotes: 11-24 09:35:00 SPY 713C at 4.92 = the NBBO bid at 09:34:59.67, gone (4.87) 0.25s later; 11-25
# 10:00:15 SPY 700C at 6.73 = the bid 1.5s earlier, 6.48 by the time it landed. A close priced AT the bid (marketable =
# bid - spread * FILL_COST, ~the bid on a 1c spread) cannot fill once the bid ticks down. With EXIT AGGR on, every
# MARKETABLE close (viewer close, TP/SL, swap, EOD, X+B) goes out at no more than bid - EXIT_AGGR_CUSHION. A SELL limit
# below the bid still fills at the resting bid on arrival; the cushion is only used when the bid just dropped. ONE
# setting held by the engine (live/exit_aggr.json), not by the page, because most exits are fired by the engine itself.
# Chase / 911 re-prices already sit further below the bid and are unchanged.
EXIT_AGGR_CUSHION = 0.05
EXIT_AGGR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "exit_aggr.json")


def exit_aggr_on():
    s = _read(EXIT_AGGR_FILE)
    return bool(isinstance(s, dict) and s.get("on"))


def set_exit_aggr(on):
    on = bool(on)
    try:
        _write_atomic(EXIT_AGGR_FILE, dict(on=on, at=int(time.time())))
    except OSError as e:
        return False, f"could not save EXIT AGGR ({e})"
    _event(True, f"EXIT AGGR {'ON' if on else 'off'} — closes at "
                 + (f"bid - {EXIT_AGGR_CUSHION:.2f}" if on else "the bid"))
    return True, f"exit aggr {'on' if on else 'off'}"


def _entry_limit(bid, ask, aggr=False):
    """the BUY limit for a new position: the bot's marketable limit, or ask + AGGR_CUSHION when aggr."""
    if aggr:
        return round(ask + AGGR_CUSHION, 2)
    return min(round((bid + ask) / 2.0 + 0.01, 2), round(ask, 2))
# 🚨 DO NOT HAMMER get_order_detail. poll() runs every loop pass, and checking
# an in-flight order on every one of them earned a 429 TOO_MANY_REQUESTS from
# Webull on 2026-09-23 -- which then read as "still working" (see below) and
# kept the order in flight, which kept it being polled. The rate limit and the
# blind-status bug fed each other.
STATUS_POLL_S = 3.0
# Consecutive unreadable status checks before we stop guessing and go look at
# the actual position.
BLIND_BEFORE_VERIFY = 5

# ---- session arming ------------------------------------------------------
# 🚨 TWO FACTORS, BECAUSE REMOTE CHANGES THE THREAT.
# MANUAL_TRADING_ARMED (env, read at import, dies with the process) says this
# machine MAY trade by hand. That was sufficient when arming meant walking to
# your own keyboard. Once the viewer is reachable from a phone over Tailscale,
# a forgotten tab or a picked-up unlocked laptop is armed indefinitely -- so
# the env flag now only grants the CAPABILITY, and an explicit session arm
# grants the WINDOW. The window expires on its own.
#
# EXITS ARE NOT GATED ON EITHER. Arming governs opening; a position you
# already own must always be closeable. Same rule as before.
ARM_WINDOW_S = 900.0           # 15 minutes per arm
ARM_MAX_S = 3600.0             # refuse to arm for longer than this


def arm(eng, seconds=ARM_WINDOW_S):
    """Open the trading window. Returns (ok, message)."""
    from config import MANUAL_TRADING_ARMED
    if not MANUAL_TRADING_ARMED:
        return False, ("MANUAL_TRADING_ARMED is False — the capability is off "
                       "on this machine, so there is nothing to arm")
    if sidelined():
        return False, "SIDELINED until tomorrow — not armed"
    s = max(60.0, min(float(seconds or ARM_WINDOW_S), ARM_MAX_S))
    eng.manual_armed_until = time.time() + s
    _event(True, f"ARMED for {s/60:.0f} min — expires "
                 f"{_dt.datetime.fromtimestamp(eng.manual_armed_until):%H:%M:%S}")
    return True, f"armed {s/60:.0f} min"


def disarm(eng, why="manual"):
    eng.manual_armed_until = 0.0
    _event(True, f"DISARMED ({why})")
    return True, "disarmed"


def arm_left(eng):
    """Seconds of arming left. 0 when closed. Never negative."""
    return max(0.0, float(getattr(eng, "manual_armed_until", 0.0) or 0.0)
               - time.time())


def is_armed(eng):
    """Capability AND an open window."""
    try:
        from config import MANUAL_TRADING_ARMED
    except Exception:
        return False
    return (bool(MANUAL_TRADING_ARMED) and arm_left(eng) > 0
            and not sidelined())


# ---- the sideline (operator design, 2026-09-29) ---------------------------
# "Done for the day" as a switch rather than a resolution. SIDELINE disarms
# and refuses every arm and every entry until the next ET calendar day. It is
# a FILE, not engine memory, so a restart or a second browser tab cannot
# quietly lift it; the date in it is what expires it.
#
# Lifting it early means answering one question: "Are you trying to give back
# profits, or increase losses?" -- YES lifts it, NO keeps it. Every answer is
# appended to SIDELINE_LOG with a note, never pruned: the record of when you
# came back in, and what happened next, is the useful part.
#
# EXITS ARE NOT GATED ON IT, for the same reason they are not gated on arming:
# sitting out must never trap you in a position you already own.
SIDELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live",
                        "sideline.json")
SIDELINE_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "manual_sideline.jsonl")
SIDELINE_Q = "Are you trying to give back profits or increase losses?"
# 🚨 THE HARD STOP (user, 2026-11-26: "Shut the whole thing down at -$150 on the day"). When the day's account P&L
# (day_gain: NLV against the 09:25 read, open marks included) reaches -DAY_HARD_STOP_USD, the engine sidelines itself
# with hard=True -- no question, no way back in until the next ET day -- disarms, cancels staged triggers and pending
# entries, and (HARD_STOP_FLATTEN) sells every manual hold by the bid-following chase. Separate from the qualifying
# test's -$80 daily limit, which stays a warning and a behaviour-fail mark (qual_test.py). A WITHDRAWAL MADE DURING THE
# SESSION reads as a loss here (see day_gain) -- make withdrawals before 09:25.
# 2026-11-27 (user: "Daily Hard Stop at -$100, and a daily hard stop of -20% of peak once over $100, no other rules
# beyond the max drawdown -- it's simpler"): the loss stop moves -$150 -> -$100, and a GIVE-BACK stop joins it: once the
# day's peak P&L (the same NLV measure, open marks included) has been above $100, giving back 20% of that peak is a hard
# stop too. Both cannot be lifted. A TRANSFER is not P&L: while the account is truly flat (no holds, extras, pending
# entries or late-fill watches for 90 s, and Webull showing no option position), a change in NLV can only be money in
# or out, so it moves the day's base instead (DAY_FILE "transfers"); otherwise a mid-session withdrawal of the day's
# profit would read as giving it all back. Trades placed in the Webull app are still outside these stops.
DAY_HARD_STOP_USD = float((os.getenv("MANUAL_DAY_HARD_STOP_USD") or "100").strip() or 100)
HARD_GIVEBACK_FRAC = 0.20
HARD_GIVEBACK_MIN_PEAK = 100.0
HARD_STOP_FLATTEN = True
HARD_STOP_EVERY_S = 5.0
FLAT_SETTLE_S = 90.0
_HARD = {"at": 0.0, "nonflat_at": 0.0, "flat_nlv": None}


def _et_today():
    try:
        from zoneinfo import ZoneInfo
        return _dt.datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    except Exception:                           # noqa: BLE001 -- box runs ET
        return _dt.date.today().isoformat()


def _eod_mod():
    """Today's EOD flatten minute: 5 minutes before the close -- 15:55, or
    12:55 on a 1:00 PM early close, when a 0DTE stops trading at 13:00 and a
    15:55 sweep would find it already expired. EOD_FLATTEN_MOD if the calendar
    cannot answer."""
    try:
        import market_calendar as MC
        return MC.close_mod(_dt.date.fromisoformat(_et_today())) - 5
    except Exception:                           # noqa: BLE001
        return EOD_FLATTEN_MOD


def _sweep_end_mod():
    """When SPY/QQQ/IWM options stop trading: 15 minutes after the close, so 16:15,
    or 13:15 on an early close. A SELL after this cannot fill."""
    return _eod_mod() + 20


def _options_open():
    return _is_trading_day_et() and RTH_OPEN_MOD <= _now_mod() < _sweep_end_mod()


def _exit_cooling(pos):
    return time.time() < float(pos.get("exit_cool_until") or 0)


def _hhmm(mod):
    return f"{mod // 60}:{mod % 60:02d}"


def _overnight(rec):
    """Marked to be held past TODAY's EOD flatten. The mark is a DATE, so it
    lapses by itself: tomorrow the position is swept again unless re-marked."""
    return bool(rec) and rec.get("overnight") == _et_today()


def set_overnight(eng, tk, req):
    """Exempt one contract from today's EOD flatten (on=true), or take the
    exemption back. Exit-side bookkeeping, sends nothing, so like CLOSE it is
    not gated on ARMED or the sideline. The 911 FLATTEN ignores the mark."""
    on = bool(req.get("on"))
    oid = str(req.get("option_id") or "")
    holds, extras = load_positions(eng), load_extras(eng)
    h = holds.get(tk)
    if h and (not oid or h.get("option_id") == oid):
        rec, save = h, save_positions
    elif oid in extras and extras[oid].get("ticker") == tk:
        rec, save = extras[oid], save_extras
    else:
        return False, f"no manual {tk} position {oid} to mark".rstrip()
    name = f"{tk} {rec.get('qty')}x {rec.get('option_id')}"
    if on:
        if rec.get("pending"):
            return False, f"{tk} entry has not filled — nothing to hold overnight"
        exp = str(rec.get("expiry") or "")
        if not exp:
            return False, f"{name}: expiry unknown — not exempted"
        if exp <= _et_today():
            return False, f"{name} expires today — it cannot be held overnight"
        rec["overnight"] = _et_today()
        msg = f"{name} HELD OVERNIGHT — skipped by today's {_hhmm(_eod_mod())} flatten"
    else:
        rec.pop("overnight", None)
        msg = f"{name} back on today's {_hhmm(_eod_mod())} flatten"
    save(eng)
    _event(True, msg)
    return True, msg


def _stale_entry(req, path):
    """Seconds this entry request has been queued if that is too long, else None."""
    if str(req.get("action") or "buy").lower() not in ("buy", "swap", "trigger"):
        return None
    try:
        at = float(req.get("requested_at") or 0) or os.path.getmtime(path)
    except (TypeError, ValueError, OSError):
        return None
    age = time.time() - at
    return age if age > STALE_ENTRY_S else None


def _eod_missed(eng):
    """Past the sweep window with a hold still on the flatten: send nothing, say
    so once a day (and once after a restart)."""
    today = _et_today()
    if getattr(eng, "manual_missed_told", None) == today:
        return
    eng.manual_missed_told = today
    for tk, pos in list((getattr(eng, "manual_holds", {}) or {}).items()):
        if _overnight(pos) or pos.get("pending") or pos.get("exit_coid"):
            continue
        name = f"{tk} {pos.get('qty')}x {pos.get('option_id')}"
        _event(False, (f"{name} expired or expiring today and was NOT sold — check the broker; "
                       f"CLOSE here releases it once it is gone"
                       if str(pos.get("expiry") or "") <= today else
                       f"{name} was NOT swept: options stopped trading at "
                       f"{_hhmm(_sweep_end_mod())}. It stays open; next flatten is the next session's"))


def _eod_rotate(eng):
    """EOD: a ticker whose tracked hold is held overnight would never free its
    slot, so a waiting extra that is NOT exempt would never be swept. Park the
    hold (its whole record) as an extra and let the extra take the slot."""
    holds, extras = load_positions(eng), load_extras(eng)
    for tk, h in list(holds.items()):
        if not _overnight(h) or h.get("pending") or h.get("exit_coid"):
            continue
        if not any(x.get("ticker") == tk and not _overnight(x) for x in extras.values()):
            continue
        extras[h["option_id"]] = dict(h, parked=True)
        holds.pop(tk)
        save_extras(eng)
        save_positions(eng)
        nxt = min((x for x in extras.values() if x.get("ticker") == tk and not _overnight(x)),
                  key=lambda x: (x.get("expiry") or "", x.get("option_id")))
        # promote THE one to sweep now, not whatever sorts first
        extras.pop(nxt["option_id"])
        extras[nxt["option_id"]] = nxt
        _promote_one(eng, nxt["option_id"])


def _is_trading_day_et():
    """Weekday and not an NYSE holiday. True if the calendar cannot answer --
    a missed EOD flatten on a real session costs more than a refused order."""
    try:
        import market_calendar as MC
        return MC.is_trading_day(_dt.date.fromisoformat(_et_today()))
    except Exception:                           # noqa: BLE001
        return True


def sideline_state():
    """The sideline record if it is in force TODAY, else None."""
    s = _read(SIDELINE)
    return s if isinstance(s, dict) and s.get("date") == _et_today() else None


def sidelined():
    return sideline_state() is not None


def hard_stopped():
    s = sideline_state()
    return bool(s and s.get("hard"))


def _sideline_log(kind, **extra):
    try:
        rec = dict(kind=kind, ts=int(time.time()), date=_et_today(), **extra)
        with open(SIDELINE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
    except Exception as e:                      # noqa: BLE001 -- never block
        print(f"  ⚠️ sideline log write failed: {type(e).__name__}: {e}")


def sideline(eng):
    """Disarm and refuse entries until tomorrow. Returns (ok, message)."""
    if sidelined():
        return True, "already sidelined until tomorrow"
    held = sorted(load_positions(eng))
    try:
        _write_atomic(SIDELINE, dict(date=_et_today(), at=int(time.time())))
    except OSError as e:
        return False, f"could not write the sideline ({e}) — NOT sidelined"
    eng.manual_armed_until = 0.0
    _sideline_log("sideline", holds=held)
    _event(True, "SIDELINED until tomorrow — arming and new entries refused"
                 + (f"; exits on {', '.join(held)} still work" if held else ""))
    return True, "sidelined until tomorrow"


def unsideline(eng, answer, note=""):
    """Answer the question. 'yes' lifts the sideline, 'no' keeps it."""
    s = sideline_state()
    if not s:
        return False, "not sidelined"
    if s.get("hard"):
        return False, (f"HARD STOP ({s.get('why') or 'day limit'}) — it cannot be lifted; trading resumes tomorrow")
    answer = str(answer or "").lower()
    if answer not in ("yes", "no"):
        return False, "answer must be yes or no"
    note = str(note or "")[:500]
    _sideline_log("answer", answer=answer, note=note, question=SIDELINE_Q,
                  sidelined_at=s.get("at"),
                  mins_out=round((time.time() - float(s.get("at") or 0)) / 60, 1))
    if answer == "no":
        _event(True, "stayed on the sideline (answered NO) — until tomorrow")
        return True, "still sidelined until tomorrow"
    try:
        os.unlink(SIDELINE)
    except FileNotFoundError:
        pass
    except OSError as e:
        return False, f"could not lift the sideline ({e})"
    _event(True, "sideline LIFTED (answered YES) — arm to trade")
    return True, "sideline lifted — arm to trade"


def _flat_now(eng):
    """no manual holds, extras, pending entries or late-fill watches (the engine's own view)."""
    return not load_positions(eng) and not extra_oids(eng) and not _rest_load()


def _transfer_guard(eng, now):
    """while truly flat, an NLV change is money in / out: move the day's base by it (see HARD_GIVEBACK_FRAC)."""
    if not _flat_now(eng):
        _HARD["nonflat_at"], _HARD["flat_nlv"] = now, None
        return
    if now - _HARD["nonflat_at"] < FLAT_SETTLE_S:
        return                                   # just went flat: let the last fill reach the NLV first
    account_cash(eng)
    nlv = _CASH.get("nlv")
    if not nlv:
        return
    prev = _HARD["flat_nlv"]
    _HARD["flat_nlv"] = nlv
    if prev is None or abs(nlv - prev) < 1.0:
        return
    if _position_gone_all(eng) is not True:      # Webull shows a position (an app trade) or cannot tell: not a transfer
        _HARD["flat_nlv"] = None
        return
    st = _read(DAY_FILE) or {}
    if st.get("date") != _et_today() or not st.get("start"):
        return
    delta = nlv - prev
    start = float(st["start"])
    peak_usd = float(st.get("peak_pct") or 0.0) * start
    st["start"] = round(start + delta, 2)
    st["peak_pct"] = round(peak_usd / st["start"], 4) if st["start"] else 0.0
    st.setdefault("transfers", []).append(dict(at=int(now), amount=round(delta, 2)))
    try:
        _write_atomic(DAY_FILE, st)
    except OSError as e:
        print(f"  ⚠️ transfer guard: {type(e).__name__}: {e}")
        return
    _event(True, f"balance {'+' if delta > 0 else '−'}${abs(delta):,.2f} while flat — treated as a "
                 f"{'deposit' if delta > 0 else 'withdrawal'}, not P&L: the day's base moved, the hard stops measure from it")


def _position_gone_all(eng):
    """True if Webull shows NO option position, False if it shows one, None if we cannot tell."""
    try:
        pos = eng.webull.get_open_option_positions(raise_errors=True) or []
    except Exception:                           # noqa: BLE001
        return None
    return not any(p.get("quantity") for p in pos)


# ---- Webull cash activities (2026-11-27) ------------------------------------
# The account's own ledger of money in / out and every trade's cash (incl. trades placed in the Webull app), via the
# SDK's /openapi/trade/activities/cash. Pulled every ACTIVITIES_EVERY_S into live/account_activities.json (last
# ACTIVITIES_KEEP rows, newest first) for qual_test, which records withdrawals / deposits from it (wire + its fee = one
# transfer; checked 11-27: every hand-recorded withdrawal since 11-23 matched to the cent). Read-only, one REST call.
ACTIVITIES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "account_activities.json")
ACTIVITIES_EVERY_S = 300.0
ACTIVITIES_KEEP = 300
_ACT = {"at": 0.0}


def _pull_activities(eng, force=False):
    now = time.time()
    if not force and now - _ACT["at"] < ACTIVITIES_EVERY_S:
        return
    _ACT["at"] = now
    try:
        tc = getattr(eng.webull, "trade_client", None)
        acct = getattr(eng.webull, "account_id", None)
        if tc is None or not acct:
            return
        r = tc.activity.get_activities(acct, page_size=100)
        j = r.json() if hasattr(r, "json") else r
        rows = j if isinstance(j, list) else (j or {}).get("data", [])
    except Exception as e:                      # noqa: BLE001 -- a ledger read must never touch trading
        print(f"  ⚠️ cash activities: {type(e).__name__}: {str(e)[:120]}")
        return
    old = (_read(ACTIVITIES_FILE) or {}).get("rows", [])
    seen = {x.get("id") for x in rows}
    merged = rows + [x for x in old if x.get("id") not in seen]
    merged.sort(key=lambda x: str(x.get("biz_time") or ""), reverse=True)
    try:
        _write_atomic(ACTIVITIES_FILE, {"ts": now, "rows": merged[:ACTIVITIES_KEEP]})
    except OSError as e:
        print(f"  ⚠️ cash activities write: {type(e).__name__}: {e}")


def _check_hard_stop(eng):
    """The day's hard stops (see DAY_HARD_STOP_USD / HARD_GIVEBACK_FRAC). Every HARD_STOP_EVERY_S; never raises."""
    now = time.time()
    if now - _HARD["at"] < HARD_STOP_EVERY_S:
        return
    _HARD["at"] = now
    if hard_stopped() or not _is_trading_day_et():
        return
    try:
        _transfer_guard(eng, now)
    except Exception as e:                      # noqa: BLE001 -- never block the stops themselves
        print(f"  ⚠️ transfer guard: {type(e).__name__}: {e}")
    g = day_gain(eng)
    if not g or g.get("pnl") is None:
        return
    pnl = float(g["pnl"])
    peak_usd = float(g.get("peak_pct") or 0.0) * float(g.get("start") or 0.0)
    why = None
    if DAY_HARD_STOP_USD > 0 and pnl <= -DAY_HARD_STOP_USD:
        why = f"the day is {pnl:+,.2f} (limit -${DAY_HARD_STOP_USD:,.0f})"
        tag = f"HARD STOP -${DAY_HARD_STOP_USD:,.0f}"
    elif peak_usd > HARD_GIVEBACK_MIN_PEAK and pnl <= (1 - HARD_GIVEBACK_FRAC) * peak_usd:
        why = (f"gave back {(peak_usd - pnl) / peak_usd:.0%} of a +${peak_usd:,.2f} peak (now {pnl:+,.2f}; limit "
               f"{HARD_GIVEBACK_FRAC:.0%} once the peak is over ${HARD_GIVEBACK_MIN_PEAK:,.0f})")
        tag = f"HARD STOP give-back {HARD_GIVEBACK_FRAC:.0%}"
    if not why:
        return
    try:
        _write_atomic(SIDELINE, dict(date=_et_today(), at=int(now), hard=True, pnl=round(pnl, 2), peak=round(peak_usd, 2),
                                     limit=DAY_HARD_STOP_USD, why=why))
    except OSError as e:
        print(f"  ⚠️ hard stop: could not write the sideline: {type(e).__name__}: {e}")
        return
    eng.manual_armed_until = 0.0
    held = sorted(load_positions(eng))
    _sideline_log("hard_stop", pnl=round(pnl, 2), peak=round(peak_usd, 2), why=why, holds=held)
    sold = []
    if HARD_STOP_FLATTEN:
        for tk in held:
            # a pending entry is CANCELLED by flatten(), an exit in flight is left to its chase
            if flatten(eng, tk, tag, EXIT_CHASE):
                sold.append(tk)
        ex = extra_oids(eng)
        if ex:
            eng.manual_panic_oids = set(ex)     # poll() sells extras one at a time as each slot frees
            sold.append(f"{len(ex)} extra contract(s)")
    _event(True, f"🛑 {tag}: {why} — trading OFF until tomorrow, cannot be lifted; triggers and pending entries "
                 f"cancelled" + (f"; selling {', '.join(sold)}" if sold else "; nothing held"))


def extra_dtes(ticker, required):
    """DTEs to track for `ticker` in the manual-only directions.

    Mirrors whatever DTEs the ticker ALREADY tracks for its rules, so the
    manual side of the strip shows the same expiries the bot's own side does
    (SPY 0DTE only; QQQ/IWM 0 and 1). Falls back to 0DTE if a ticker somehow
    has no rules at all. Returns {} when the feature is switched off.
    """
    from config import MANUAL_CHAIN_EXTRAS
    if not MANUAL_CHAIN_EXTRAS:
        return {}
    dirs = EXTRA_DIRECTIONS.get(ticker)
    if not dirs:
        return {}
    have = set().union(*required.values()) if required else set()
    return {d: (have or {0}) for d in dirs}


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_atomic(path, obj):
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


def _result(req_path, ok, msg, extra=None):
    out = dict(ok=ok, msg=msg, at=int(time.time()))
    if extra:
        out.update(extra)
    try:
        _write_atomic(req_path.replace(".json", ".result.json"), out)
        os.unlink(req_path)
    except OSError:
        pass
    print(f"  {'✅' if ok else '🚫'} manual order: {msg}")
    return out


def load_positions(eng):
    """Rehydrate manual holds after a restart, so the block and the EOD flatten
    survive the bot being bounced mid-session."""
    if getattr(eng, "manual_holds", None) is None:
        eng.manual_holds = _read(STATE) or {}
    return eng.manual_holds


def save_positions(eng):
    try:
        _write_atomic(STATE, getattr(eng, "manual_holds", {}) or {})
    except OSError:
        pass


# 🚨 A SECOND CONTRACT ON A HELD TICKER. Holds are keyed by ticker -- one per
# ticker, everywhere (entry block, levels, swap, viewer). On 2026-11-02 the
# broker held IWM 2x 11/02 282C AND 3x 11/04 288C; startup adopted one and the
# other had no EOD flatten and no viewer row. EXTRAS are the contracts beyond
# the tracked one: quoted, shown, and PROMOTED into the ticker's slot as soon
# as it frees -- so every exit (TP/SL, CLOSE, EOD, 911) still runs through
# flatten()/_check_exits. Nothing in this block sends an order.
EXTRAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live",
                      "manual_extras.json")


def load_extras(eng):
    """{option_id: record} for broker positions beyond each ticker's hold."""
    if getattr(eng, "manual_extras", None) is None:
        eng.manual_extras = _read(EXTRAS) or {}
    return eng.manual_extras


def save_extras(eng):
    try:
        _write_atomic(EXTRAS, getattr(eng, "manual_extras", {}) or {})
    except OSError:
        pass


def extra_oids(eng):
    return set(load_extras(eng))


def sync_broker(eng, now_mod=None):
    """The viewer's SYNC button (user, 2026-11-13): pick up option positions
    opened in the broker app since startup -- the same adopt_all the startup
    reconcile runs, on demand. Sends no orders.

    A contract that does not expire today is held overnight on its adoption day
    (_shield_adopted); a 0DTE one goes on today's flatten like any manual hold.
    🚨 REFUSED INSIDE THE SWEEP WINDOW: a 0DTE adopted between the EOD flatten and
    the end of the sweep would be sold the same second (the 11-11 restart sold a
    lotto exactly that way)."""
    if (now_mod is not None and _is_trading_day_et()
            and _eod_mod() <= now_mod < _sweep_end_mod()):
        return False, (f"SYNC is off during the EOD sweep ({_hhmm(_eod_mod())}–{_hhmm(_sweep_end_mod())}): "
                       f"a same-day contract picked up now would be sold at once. Press it after "
                       f"{_hhmm(_sweep_end_mod())}")
    try:
        positions = eng.webull.get_open_option_positions(raise_errors=True)
    except Exception as e:                      # noqa: BLE001 -- a failed read is not "nothing held"
        return False, f"SYNC could not read the broker ({type(e).__name__}) — nothing changed"
    shown = [p.get("occ") for p in positions or [] if p.get("underlying") in ALLOWED]
    # ...and the other way (user, 2026-11-13): a hold the broker no longer shows --
    # expired, or closed in the app -- is released, as CLOSE would release it.
    # Not a pending entry or an exit in flight (their orders are the truth), not
    # a paper hold (never at the broker), not one opened in the last 60 s (a
    # fresh fill can take a moment to appear in the positions read).
    released = []
    holds = load_positions(eng)
    for tk, h in list(holds.items()):
        oid = h.get("option_id")
        if (not oid or oid in shown or h.get("pending") or h.get("exit_coid") or h.get("dry")
                or time.time() - float(h.get("opened") or 0) < 60):
            continue
        cancel_resting(eng, oid, why="gone at the broker (sync)")
        holds.pop(tk, None)
        released.append(oid)
    if released:
        save_positions(eng)
    before = {h.get("option_id") for h in load_positions(eng).values()} | set(load_extras(eng))
    for occ in adopt_all(eng, positions):
        try:
            eng.webull.subscribe_to_option(occ)
        except Exception:                       # noqa: BLE001 -- quote only
            pass
    after = {h.get("option_id") for h in load_positions(eng).values()} | set(load_extras(eng))
    new = sorted(o for o in after - before if o)
    other = len(positions or []) - len(shown)
    tail = (f"; released {len(released)} the broker no longer shows ({', '.join(released)})" if released else "") \
        + (f"; {other} on other tickers left alone" if other else "")
    if not new:
        return True, (f"SYNC: nothing new — {len(after - {None})} tracked, "
                      f"{len(shown)} at the broker on {'/'.join(sorted(ALLOWED))}{tail}")
    return True, f"SYNC: picked up {len(new)} — {', '.join(new)}{tail}"


def _shield_adopted(rec):
    """A contract ADOPTED today that does not expire today is held overnight
    by default on its adoption day (user, 2026-11-11). Returns True if marked.

    🚨 WHY. On 11-11 a restart at 16:07 -- inside the 15:55-16:15 sweep window --
    adopted the user's broker-app SPY 11-13 770C lotto and the EOD flatten sold
    it in the same second, before the hold-overnight toggle could be pressed.
    A position opened in the broker app was a deliberate decision this process
    never saw; sweeping it on sight is the bot overriding it. Same mark as the
    viewer's moon toggle (a DATE, so it lapses by itself tomorrow), so the
    toggle shows it and one press puts the contract back on today's flatten.
    0DTE is never shielded: it cannot be held overnight."""
    exp = str(rec.get("expiry") or "")
    if not exp or exp <= _et_today():
        return False
    rec["overnight"] = _et_today()
    rec["shielded"] = _et_today()
    return True


def adopt_all(eng, positions):
    """Startup: adopt EVERY broker option position on an ALLOWED ticker.

    The nearest expiry becomes the ticker's hold (it is the one the EOD
    flatten is most urgent for) unless the hold on record is still at the
    broker, which keeps its state; the rest become extras. Extras the broker
    no longer shows (sold in the app while the bot was down) are dropped.
    Returns every adopted contract, for the caller to subscribe quotes.
    """
    by_tk = {}
    for p in positions or []:
        und, occ, qty = p.get("underlying"), p.get("occ"), p.get("quantity", 0)
        if und in ALLOWED and occ and qty:
            by_tk.setdefault(und, []).append(p)
    holds, extras = load_positions(eng), load_extras(eng)
    seen = {p["occ"] for ps in by_tk.values() for p in ps}
    for oid in [o for o in extras if o not in seen]:
        extras.pop(oid, None)
    for tk, ps in by_tk.items():
        ps.sort(key=lambda p: (_parse_occ(p["occ"])[1] or "", p["occ"]))
        cur = (holds.get(tk) or {}).get("option_id")
        prim = next((p for p in ps if p["occ"] == cur), ps[0])
        if prim["occ"] != cur and prim["occ"] in extras:
            # already on record as an extra (parked at EOD, or marked to hold
            # overnight): restore THAT record rather than re-adopt a blank one
            c = holds.get(tk)
            if c and not (c.get("pending") or c.get("exit_coid")):
                _event(True, f"{tk} hold was {c.get('option_id')}, broker shows "
                             f"{prim['occ']} — the record was stale, replacing it")
                holds.pop(tk)
            if tk not in holds:
                _promote_one(eng, prim["occ"], check=False)
        else:
            adopt(eng, tk, prim["occ"], prim["quantity"], prim.get("cost_price"))
        # adopt() can refuse (an order in flight on the old record), so
        # "extra" = anything that is not the ticker's hold AFTER it ran
        tracked = (holds.get(tk) or {}).get("option_id")
        for p in ps:
            if p["occ"] != tracked:
                _add_extra(eng, tk, p)
            else:
                extras.pop(p["occ"], None)          # never both hold and extra
    save_extras(eng)
    return sorted(seen)


def _add_extra(eng, tk, p):
    extras, occ = load_extras(eng), p["occ"]
    qty = int(abs(p.get("quantity") or 0))
    new = occ not in extras
    if not new:
        # keep what the record carries (an overnight mark, a parked hold's
        # levels) -- only the size comes from the broker
        extras[occ]["qty"] = qty
        return
    _t, exp, right, strike = _parse_occ(occ)
    extras[occ] = dict(ticker=tk, option_id=occ, qty=qty,
                       entry=float(p.get("cost_price") or 0) or None,
                       expiry=exp, right=right, strike=strike,
                       seen=int(time.time()))
    shielded = _shield_adopted(extras[occ])
    if new:
        _event(True, f"ALSO HELD {tk} {qty}x {occ} — one {tk} contract is "
                     f"tracked at a time; this one is quoted and shown, and "
                     f"takes over the {tk} slot (exits, EOD flatten) once the "
                     f"current one closes"
                     + (f". Adopted today and not expiring today, so it is HELD OVERNIGHT today "
                        f"(not swept at {_hhmm(_eod_mod())}); the moon toggle puts it back on" if shielded else ""))


def _promote_extras(eng):
    """Move an extra into its ticker's slot once the slot is free. Nearest
    expiry first. Runs every poll pass, BEFORE the EOD sweep, so at EOD each
    ticker's contracts are flattened one after another."""
    extras = load_extras(eng)
    if not extras:
        return
    holds = load_positions(eng)
    for oid, x in sorted(list(extras.items()),
                         key=lambda kv: (kv[1].get("expiry") or "", kv[0])):
        tk = x.get("ticker")
        if tk and tk not in holds:
            _promote_one(eng, oid)


def _promote_one(eng, oid, check=True):
    """Extra `oid` -> its ticker's hold (the slot must be free). `check` asks
    the broker first; the startup reconcile, which has just read the
    positions, passes False."""
    extras, holds = load_extras(eng), load_positions(eng)
    x = extras.pop(oid, None)
    if not x:
        return False
    tk = x.get("ticker")
    save_extras(eng)
    if check and _position_gone(eng, oid) is True:
        _event(True, f"{tk} extra {oid} is no longer held at the broker "
                     f"— dropped")
        return False
    if x.get("parked"):
        # a full hold record moved aside by _eod_rotate: put it back as it
        # was (levels, bracket, entry), not re-adopted from scratch
        rec = dict(x)
        rec.pop("parked", None)
        holds[tk] = rec
        save_positions(eng)
    else:
        adopt(eng, tk, oid, x.get("qty") or 0, x.get("entry"))
        if tk in holds:
            holds[tk]["note"] = "promoted from extras"
            # the extra's own mark wins, either way: adopt() shields a contract
            # not expiring today, which would undo a moon toggle switched OFF
            for k in ("overnight", "shielded"):
                if x.get(k):
                    holds[tk][k] = x[k]
                else:
                    holds[tk].pop(k, None)
            save_positions(eng)
    try:
        eng.webull.subscribe_to_option(oid)
    except Exception:                           # noqa: BLE001 -- quote only
        pass
    return True


def adopt(eng, tk, occ, qty, cost):
    """Take an EXISTING broker position under management as a manual hold.

    🚨 THIS IS WHAT THE STARTUP RECONCILE SHOULD DO FOR SPY/QQQ/IWM.
    Its old behaviour -- FLATTEN anything the bot has no record of -- is right
    for a stale bot position left by a crash, and exactly wrong for a
    discretionary position opened deliberately in the broker app: starting the
    bot would sell it out from under you. Adopting instead gives the position
    everything a viewer-placed one gets:
      · the entry block, so the bot will not stack its own trade on top
      · the 15:55 EOD flatten
      · live P&L and the exit buttons in the viewer

    `cost` is Webull's per-share cost_price (0.18 for a $18 contract), the
    same units as a quote, so it drops straight into `entry`.

    Does NOT adopt over an existing hold -- a hold already here came from a
    known fill and carries state (exit_coid) this would destroy.
    """
    holds = load_positions(eng)
    cur = holds.get(tk)
    if cur:
        # 🚨 A HOLD ON THE SAME TICKER IS NOT THE SAME POSITION.
        # This used to `return False` on any existing hold, so swapping one
        # contract for another in the broker app (sell the put, buy the call)
        # left us tracking a contract you no longer owned while the one you
        # DID own had no entry block and no 15:55 flatten. Observed
        # 2026-09-24: recorded 2x IWM 280P, actually held 1x IWM 282C.
        if cur.get("option_id") == occ:
            if int(cur.get("qty") or 0) != int(abs(qty)):
                cur["qty"] = int(abs(qty))
                save_positions(eng)
                _event(True, f"{tk} size corrected to {cur['qty']}x from the "
                             f"broker")
            return False
        if cur.get("pending") or cur.get("exit_coid"):
            # mid-flight: something is in the air on the old contract and
            # stomping the record would orphan it
            _event(False, f"{tk} broker shows {occ} but our hold "
                          f"({cur.get('option_id')}) has an order in flight "
                          f"— NOT replacing it. Check the broker.")
            return False
        _event(True, f"{tk} hold was {cur.get('option_id')}, broker shows "
                     f"{occ} — the record was stale, replacing it")
        holds.pop(tk, None)
    holds[tk] = dict(ticker=tk, option_id=occ, qty=int(abs(qty)),
                     limit=None, entry=float(cost or 0) or None,
                     coid=None, opened=int(time.time()), dry=False,
                     trade_id=f"adopt-{occ}-{int(time.time())}",
                     strike=None, expiry=None, right=None,
                     adopted=True, note="adopted at startup")
    t, exp, right, strike = _parse_occ(occ)
    holds[tk].update(strike=strike, expiry=exp, right=right)
    shielded = _shield_adopted(holds[tk])
    if shielded:
        holds[tk]["note"] = "adopted at startup · held overnight today (not expiring today)"
    save_positions(eng)
    # 🚨 `entry` here is the broker's COST BASIS, not a fill we observed, and
    # `opened` is when we adopted it, not when you bought it. The row is
    # flagged adopted=True so analysis can exclude these: the entry context
    # is the state at ADOPTION, which is not the state you decided in.
    _log_manual("open", holds[tk], _context(eng, tk), source="adopted")
    _event(True, f"ADOPTED existing {tk} {int(abs(qty))}x {occ}"
                 + (f" @ {float(cost):.2f}" if cost else "")
                 + (f" — entry block now covers it; HELD OVERNIGHT today (not expiring today, so "
                    f"not swept at {_hhmm(_eod_mod())}): the moon toggle puts it back on the flatten"
                    if shielded else " — entry block + 15:55 flatten now cover it"))
    return True


def _parse_occ(oid):
    """OCC -> (ticker, expiry, right, strike). Mirrors live_state.parse_occ;
    duplicated so this module has no import-time dependency on the emitter."""
    try:
        tk = "".join(c for c in str(oid)[:6] if c.isalpha())
        r = str(oid)[len(tk):]
        return (tk, f"20{r[0:2]}-{r[2:4]}-{r[4:6]}", r[6], int(r[7:]) / 1000.0)
    except (IndexError, ValueError):
        return (None, None, None, None)


def resting_orders(eng, option_id):
    """Open broker orders that would SELL this exact contract.

    🚨 INCLUDING ONES THIS API CANNOT CREATE. A TP/SL bracket set by hand in
    the Webull app shows up here as TWO orders sharing a `combo_order_id`
    (STOP_LOSS + STOP_PROFIT, each for the FULL position). Observed
    2026-09-23 on a live IWM 284C.

    That matters because the position payload has no available/reserved
    quantity field -- nothing tells us whether those contracts are already
    spoken for. Sending our own SELL on top is either rejected for
    insufficient quantity or, worse, is not, and fills into a short.

    Matching is by OCC rebuilt from the order LEG, because every order's
    top-level `symbol` is the underlying ("IWM"), not the contract.
    """
    out = []
    try:
        for o in (eng.webull.get_open_orders() or []):
            if "OPTION" not in str(o.get("instrument_type", "")).upper():
                continue
            coid = o.get("client_order_id")
            if not coid:
                continue
            raw = o.get("raw") or {}
            for od in (raw.get("orders") or [raw]):
                for lg in (od.get("legs") or []):
                    if str(lg.get("side", "SELL")).upper() != "SELL":
                        continue
                    built = eng.webull._occ_from_leg(lg.get("symbol"), lg)
                    if built and built == option_id:
                        out.append(dict(coid=coid,
                                        kind=raw.get("combo_type")
                                             or od.get("order_type") or "?",
                                        qty=od.get("total_quantity")))
    except Exception as e:                      # noqa: BLE001 -- deliberate
        # 🚨 LOUD, AND IN THE FEED. Failing to LOOK for resting orders is not
        # the same as there being none: the exit still goes out (getting out
        # matters more than being tidy), but it may now be a second SELL on
        # top of a live bracket. That has to be visible in the viewer, not
        # only in a console nobody is reading during a flatten.
        _event(False, f"could not check resting orders on {option_id} "
                      f"({type(e).__name__}: {e}) — the exit will still be "
                      f"sent, but CHECK THE BROKER for duplicate SELLs")
    return out


def cancel_resting(eng, option_id, why="exit"):
    """Clear the book on a contract before we sell it. Returns what it killed."""
    killed = []
    for r in resting_orders(eng, option_id):
        try:
            if eng.webull.cancel_option_order(r["coid"]):
                killed.append(f"{r['kind']} x{r['qty']}")
        except Exception as e:                  # noqa: BLE001
            print(f"  ⚠️ cancel resting {r['coid']}: {type(e).__name__}: {e}")
    if killed:
        _event(True, f"cancelled {len(killed)} resting order(s) on "
                     f"{option_id} before the {why}: {', '.join(killed)}")
    return killed


def _bot_blocks(eng, tk):
    """Does the bot's own position on `tk` refuse a manual entry?

    🚨 ONLY WHEN THAT POSITION IS REAL (operator, 2026-11-05). A DRY_RUN position
    is paper: nothing at the broker to double up on or net against, so refusing
    a real order because of it blocked the hand for no reason, all session on
    the tickers the bot trades most. A LIVE bot still blocks: two real positions
    would stack, and on one contract the broker nets them into one line.
    """
    from config import DRY_RUN
    return not DRY_RUN and tk in (getattr(eng, "active_snipes", {}) or {})


def attach_bracket(eng, tk, tp=None, sl=None, tp_pct=None, sl_pct=None,
                   dry=False, combo="PAIR"):
    """Put a broker-side TP/SL on a manual hold.

    🚨 WHY THIS IS WORTH HAVING AT ALL, given we already flatten at 15:55:
    our sweep only runs while bot_runner does. Process dies, laptop sleeps,
    MQTT stalls, the machine reboots -- nothing flattens. A GTC bracket
    living at the broker survives every one of those. For the failure the
    user actually named (forgetting a 0DTE), it is strictly more robust than
    anything we can run locally. That is the argument; convenience is not.

    🚨 AND WHY IT IS MANUAL-ONLY. The bot's own exits are a measured model --
    the trail, CUSHION_CAP, EXIT_FLOOR_FRAC, the fill behaviour sim_core
    calibrated. A broker stop underneath one of those would fire first and
    silently change the thing that was measured. Never bracket active_snipes.

    Prices: absolute (`tp`/`sl`) or as a percentage of the entry fill
    (`tp_pct`/`sl_pct`, e.g. 100 and -50). Absolute wins if both are given.

    A stop on a 0DTE option triggers on the OPTION's price, which is erratic
    on a thin book -- this is a disaster backstop, not a risk tool, and a
    tight stop will be taken out by noise.
    """
    holds = load_positions(eng)
    pos = holds.get(tk)
    if not pos:
        return {"ok": False, "err": f"no manual hold on {tk}"}
    if pos.get("pending"):
        return {"ok": False, "err": f"{tk} entry has not filled yet — there "
                                    f"is no position to protect"}
    if pos.get("exit_coid"):
        return {"ok": False, "err": f"{tk} is already exiting"}
    if _bot_blocks(eng, tk):
        return {"ok": False, "err": f"{tk} is a BOT position — its exits are "
                                    f"a measured model, never bracket it"}
    if pos.get("bracket"):
        return {"ok": False, "err": f"{tk} already has a bracket "
                                    f"({pos['bracket'].get('combo_order_id')})"}
    # a bracket on top of existing resting SELLs is the double-sell we spent
    # yesterday building cancel_resting to prevent -- refuse to create one
    existing = resting_orders(eng, pos["option_id"])
    if existing:
        return {"ok": False, "err": f"{tk} already has {len(existing)} resting "
                                    f"SELL(s) — cancel them first"}

    entry = float(pos.get("entry") or 0)
    if entry <= 0:
        return {"ok": False, "err": f"{tk} has no known entry price"}
    if tp is None and tp_pct is not None:
        tp = entry * (1 + float(tp_pct) / 100.0)
    if sl is None and sl_pct is not None:
        sl = entry * (1 + float(sl_pct) / 100.0)
    if tp is None or sl is None:
        return {"ok": False, "err": "need tp and sl (absolute or _pct)"}
    tp, sl = round(float(tp), 2), round(float(sl), 2)
    if sl < 0.01 or tp < 0.01:
        return {"ok": False, "err": f"prices must be >= 0.01 (tp {tp}, sl {sl})"}
    if not (sl < tp):
        return {"ok": False, "err": f"stop {sl} must be BELOW target {tp} — "
                                    f"this is a long position"}

    res = eng.webull.place_option_bracket(
        ticker=tk, option_id=pos["option_id"], quantity=int(pos["qty"]),
        tp_limit=tp, sl_stop=sl, dry=dry, combo=combo)
    if dry:
        return {"ok": True, "dry": True, "payload": res.get("payload")}
    if not res.get("accepted"):
        err = str(res.get("error") or res.get("raw"))
        # 🚨 NAME THE LIKELY CAUSE. This error cost an hour of hunting for a
        # payload bug that did not exist: the shape was right and the broker
        # was margining the unnetted leg. Two closing orders exist against one
        # position, and until one fills the other is a potential short --
        # cheap on a call, ~strike x 100 of collateral on a put.
        if "BUYING_POWER" in err.upper():
            err += ("  |  NOT a payload problem: the broker margins the "
                    "unnetted leg. Puts are far more expensive to collateralise "
                    "than calls, and a small account will be refused on a put "
                    "bracket it would accept on a call.")
        _event(False, f"{tk} bracket REJECTED (TP {tp:.2f} / SL {sl:.2f}): {err}")
        return {"ok": False, "err": err}

    pos["bracket"] = dict(combo_order_id=res.get("combo_order_id"),
                          client_order_ids=res.get("client_order_ids"),
                          tp=tp, sl=sl, at=int(time.time()))
    save_positions(eng)
    _event(True, f"{tk} bracket attached: TP {tp:.2f} / SL {sl:.2f} on "
                 f"{pos['qty']}x {pos['option_id']} (GTC, broker-side — "
                 f"survives this process dying)")
    return {"ok": True, "tp": tp, "sl": sl,
            "combo_order_id": res.get("combo_order_id")}


def _quote(eng, option_id):
    q = (eng.webull.tick_builder.live_option_quotes or {}).get(option_id)
    if not q:
        return None, None, None
    b, a = float(q.get("bid") or 0), float(q.get("ask") or 0)
    ts = q.get("timestamp")
    age = (time.time() - float(ts)) if ts else None
    return (b if b > 0 else None), (a if a > 0 else None), age


# ---- the direction swap (operator, 2026-10-14) ----------------------------
# One button: close the hold, and once the close is CONFIRMED FILLED, buy the
# at-the-money contract of the OTHER right, same expiry. Built with guardrails
# because the operator's own ledger argued against making reversals faster:
# 6 reversals within 5 min over 10 days, next trade mean -$2, win 2/6, and 5 of
# the 6 came straight after a loss (the revenge pattern; the research says the
# direction right after a fast move is a coin flip). So:
#   * the entry leg goes through _execute -- every entry guard applies (armed,
#     sideline, 15:55, quote age, spread collar, exposure cap), checked at the
#     moment of the re-entry, not at the click;
#   * ATM of the NEW right at the CURRENT spot, not the same strike: after a
#     losing call the same-strike put is in the money and dearer, a silent
#     size-up. Same qty, cut to fit the cap;
#   * the second swap of the ET day needs the sideline question answered YES
#     (enforced here, not just in the viewer); every swap is logged to
#     SWAP_LOG with its answer, and the entry carries note "swap #n";
#   * if the close takes longer than SWAP_MAX_WAIT_S to fill, the re-entry is
#     dropped -- the market the click was about is gone;
#   * underlying TP/SL do not carry over (they belonged to the other side).
SWAP_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "manual_swaps.jsonl")
SWAP_MAX_WAIT_S = 45.0


def swaps_today():
    n, today = 0, _et_today()
    try:
        with open(SWAP_LOG, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                n += int(r.get("kind") == "swap" and r.get("date") == today)
    except OSError:
        pass
    return n


_MDAY = {"key": None, "v": None}


def manual_day():
    """Today's REAL manual closes, oldest first, plus the swap count -- for the
    viewer's against-the-tape flag (stop-out streaks). Re-read only when the
    ledger or the swap log changes."""
    try:
        key = tuple(os.stat(p).st_mtime_ns if os.path.exists(p) else 0
                    for p in (LEDGER, SWAP_LOG)) + (_et_today(),)
    except OSError:
        key = None
    if key is not None and key == _MDAY["key"]:
        return _MDAY["v"]
    from zoneinfo import ZoneInfo
    ny, today, closes = ZoneInfo("America/New_York"), _et_today(), []
    try:
        with open(LEDGER, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("kind") != "close" or r.get("dry"):
                        continue
                    if _dt.datetime.fromtimestamp(r["ts"], ny).date().isoformat() != today:
                        continue
                    closes.append(dict(tk=r.get("ticker"), right=r.get("right"),
                                       pnl=r.get("pnl"), ts=r["ts"],
                                       reason=str(r.get("exit_reason") or "")[:40]))
                except (ValueError, KeyError, TypeError):
                    continue
    except OSError:
        pass
    v = dict(closes=closes, swaps=swaps_today())
    _MDAY.update(key=key, v=v)
    return v


def _swap_log(**rec):
    try:
        with open(SWAP_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(ts=int(time.time()), date=_et_today(), **rec),
                               separators=(",", ":"), default=str) + "\n")
    except OSError as e:
        print(f"  ⚠️ swap log write failed: {type(e).__name__}: {e}")


def _atm_contract(eng, tk, expiry, right):
    """(option_id, strike, bid, ask, age) of the live-quoted `right` contract
    on `expiry` nearest the current spot, or None."""
    spot = _spot(eng, tk)[0]
    if not spot:
        return None
    best = None
    for oid in list((eng.webull.tick_builder.live_option_quotes or {}).keys()):
        t, exp, r, k = _parse_occ(oid)
        if t != tk or exp != expiry or r != right or k is None:
            continue
        b, a, age = _quote(eng, oid)
        if b is None or a is None:
            continue
        d = abs(k - spot)
        if best is None or d < best[0]:
            best = (d, oid, k, b, a, age)
    return best[1:] if best else None


def _now_mod():
    from zoneinfo import ZoneInfo
    t = _dt.datetime.now(ZoneInfo("America/New_York"))
    return t.hour * 60 + t.minute


def swap(eng, tk, req, now_mod=None):
    """Start a swap: guards, log, then a marketable close. The entry leg runs
    from _check_exits on the close's confirmed fill (_swap_enter)."""
    from config import MANUAL_TRADING_ARMED
    if not MANUAL_TRADING_ARMED:
        return False, "MANUAL_TRADING_ARMED is False — not swapped"
    if sidelined():
        return False, "SIDELINED until tomorrow — not swapped (use CLOSE to exit)"
    if arm_left(eng) <= 0:
        return False, "the arming window is CLOSED — arm first (a swap opens a position)"
    if now_mod is not None and now_mod >= _eod_mod():
        return False, f"past the {_hhmm(_eod_mod())} flatten — no new positions; use CLOSE"
    pos = load_positions(eng).get(tk)
    if not pos:
        return False, f"no manual hold on {tk} to swap"
    if pos.get("pending") or pos.get("exit_coid") or pos.get("cancel_sent") or pos.get("swap"):
        return False, f"{tk} is pending, exiting or already swapping — not swapped"
    if pos.get("dry"):
        return False, f"{tk} is a DRY hold — swap needs a real position"
    # the no-stop rule (user, 2026-11-21): the re-entry carries the closing hold's stop DISTANCE, mirrored to the
    # other side of spot. No stop on the hold -> nothing to carry -> no swap (CLOSE, then buy with a stop).
    spot_now = _spot(eng, tk)[0]
    if pos.get("ul_sl") is None or not spot_now:
        return False, (f"{tk} has no underlying SL to carry into the swap — not swapped "
                       f"(set one, or CLOSE and buy with a stop)")
    sl_dist = round(abs(spot_now - float(pos["ul_sl"])), 2)
    if sl_dist < 0.05:
        return False, f"{tk}: spot is at the SL ({pos['ul_sl']:.2f}) — not swapped"
    n = swaps_today()
    ans = str(req.get("answer") or "").lower()
    if n >= 1 and ans != "yes":
        _swap_log(kind="refused", tk=tk, n=n + 1, answer=ans or None,
                  note=str(req.get("note") or "")[:300])
        return False, (f"swap #{n + 1} today — {SIDELINE_Q} Answered "
                       f"{ans.upper() or 'nothing'}: not swapped")
    old = _right(pos)
    new = "P" if old == "C" else "C"
    expiry = pos.get("expiry") or _parse_occ(pos["option_id"])[1]
    pick = _atm_contract(eng, tk, expiry, new)
    if not pick:
        return False, (f"no live quote for a {expiry} {new} on {tk} — not swapped "
                       f"(the position is untouched)")
    oid, k, b, a, _age = pick
    mid = (b + a) / 2.0
    if mid > 0 and (a - b) / mid > MAX_SPREAD_PCT:
        return False, (f"the {k:g}{new} spread {b:.2f}/{a:.2f} is over "
                       f"{MAX_SPREAD_PCT:.0%} of mid — not swapped (untouched)")
    # 🚨 HOW MANY TO OPEN (user, 2026-11-13: "x closed, x opened"). The swap still
    # closes the WHOLE hold (one hold per ticker); the re-entry size is chosen:
    #   count   : open_qty contracts (default: the same count as held)
    #   dollars : about the same premium -- held bid x qty / the new ask
    # _swap_enter re-checks the premium cap at the fill and cuts the count to fit.
    held = int(pos.get("qty") or 1)
    size = str(req.get("size") or "count")
    if size == "dollars":
        hb, _ha, _age = _quote(eng, pos["option_id"])
        value = float(hb or 0) * held
        open_qty = int(value // a) if a > 0 and value > 0 else held
        how = f"same dollars: ~${value * 100:,.0f} at the bid ÷ {a:.2f}"
    else:
        try:
            open_qty = int(req.get("open_qty") or held)
        except (TypeError, ValueError):
            open_qty = held
        how = "same count" if open_qty == held else f"{open_qty} chosen"
    open_qty = max(1, min(open_qty, 50))
    pos["swap"] = dict(at=time.time(), right=new, expiry=expiry,
                       qty=open_qty, size=size, n=n + 1, sl_dist=sl_dist,
                       aggr=req.get("aggr") is True,
                       note=str(req.get("note") or "")[:200])
    save_positions(eng)
    if not flatten(eng, tk, f"SWAP {old}->{new}", EXIT_MARKETABLE):
        pos.pop("swap", None)
        save_positions(eng)
        return False, f"{tk} swap: the close FAILED to send — position still open, no swap"
    _swap_log(kind="swap", tk=tk, n=n + 1, answer=ans or None, from_oid=pos["option_id"],
              from_right=old, to_right=new, planned_oid=oid, qty=pos["swap"]["qty"],
              close_qty=held, size=size, note=pos["swap"]["note"])
    return True, (f"{tk} SWAP #{n + 1} {old}→{new}: closing {held}x now, then buying "
                  f"{open_qty}x the ATM {new} (~{k:g}; {how}) once the close fills")


def _swap_enter(eng, tk, intent):
    """The swap's entry leg, run on the close's confirmed fill."""
    waited = time.time() - float(intent.get("at") or 0)
    if waited > SWAP_MAX_WAIT_S:
        _event(False, f"{tk} swap: the close took {waited:.0f}s to fill — re-entry "
                      f"NOT sent (over {SWAP_MAX_WAIT_S:.0f}s; that market is gone). Flat.")
        return
    pick = _atm_contract(eng, tk, intent["expiry"], intent["right"])
    if not pick:
        _event(False, f"{tk} swap: closed, but no live {intent['right']} quote — "
                      f"re-entry NOT sent. Flat.")
        return
    oid, k, b, a, _age = pick
    limit = _entry_limit(b, a, intent.get("aggr") is True)
    cap, _basis = max_premium(eng)
    qty = int(intent.get("qty") or 1)
    if limit > 0 and limit * qty * 100 > cap:
        qty = int(cap // (limit * 100))
    if qty < 1:
        _event(False, f"{tk} swap: closed, but one {k:g}{intent['right']} at "
                      f"{limit:.2f} is over the ${cap:,.0f} cap — re-entry NOT sent. Flat.")
        return
    # the stop carried over: the same distance from spot, on the new position's losing side
    spot, _a = _spot(eng, tk)
    dist = intent.get("sl_dist")
    if not dist or not spot:
        _event(False, f"{tk} swap: closed, but no stop distance / live price to protect the re-entry — "
                      f"re-entry NOT sent. Flat.")
        return
    ul_sl = round(spot - dist, 2) if intent["right"] == "C" else round(spot + dist, 2)
    req = dict(action="buy", ticker=tk, option_id=oid, qty=qty, strike=k,
               expiry=intent["expiry"], right=intent["right"], ul_sl=ul_sl,
               aggr=intent.get("aggr") is True,
               note=(f"swap #{intent.get('n')}" + (f" · {intent['note']}"
                                                   if intent.get("note") else "")))
    p = os.path.join(DIR, f"{int(time.time()*1e6)}-swap.json")
    _execute(eng, req, p, _now_mod())        # every entry guard, at THIS moment


# ---- entry triggers (operator, 2026-10-14) ---------------------------------
# "Buy the ATM call/put when price touches X." Webull cannot hold an option
# order conditional on the UNDERLYING, so the bot holds it, like the
# underlying TP/SL. One trigger per ticker, in a file (a restart keeps it).
#   * placing needs the arming window (a deliberate act); the trigger then has
#     its OWN expiry (default 30 min, max 60) and fires through _execute with
#     armed_override -- every other entry guard re-runs at the touch: 15:55,
#     quote age, spread collar, exposure cap (qty cut to fit), one hold per
#     ticker. Sideline, an expiry, 15:55 or the ticker becoming held cancel it.
#   * TOUCH, not a hold: spot at/through the level on any loop pass fires it
#     (operator's choice -- a real limit does not wait 2 s). Direction is set
#     at placement: a level above spot fires on the way UP, below on the way
#     DOWN. A stale feed never fires it; a stopped bot never fires it (flat is
#     the safe failure).
#   * the contract is ATM AT THE TOUCH, same right and expiry as staged.
#   * staged underlying TP/SL are checked against the LEVEL when placed and
#     against spot again at the fill (an overshoot past the TP refuses the
#     entry rather than open a position already at its target).
TRIGGERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live",
                        "manual_triggers.json")
TRIGGER_TTL_S = 30 * 60.0
TRIGGER_MAX_S = 60 * 60.0


def load_triggers():
    return _read(TRIGGERS) or {}


def _save_triggers(d):
    try:
        _write_atomic(TRIGGERS, d)
    except OSError as e:
        print(f"  ⚠️ trigger file write failed: {type(e).__name__}: {e}")


def place_trigger(eng, tk, req, now_mod=None):
    from config import MANUAL_TRADING_ARMED
    if not MANUAL_TRADING_ARMED:
        return False, "MANUAL_TRADING_ARMED is False — no trigger"
    if sidelined():
        return False, "SIDELINED until tomorrow — no trigger"
    if arm_left(eng) <= 0:
        return False, "the arming window is CLOSED — arm first to place a trigger"
    if now_mod is not None and now_mod >= _eod_mod():
        return False, f"past the {_hhmm(_eod_mod())} flatten — no new positions"
    if now_mod is not None and now_mod < RTH_OPEN_MOD:
        return False, PRE_OPEN_MSG
    if tk in load_positions(eng):
        return False, f"{tk} already held manually — close it first"
    if _bot_blocks(eng, tk):
        return False, f"{tk} is held by the BOT"
    right = str(req.get("right") or "").upper()[:1]
    if right not in ("C", "P"):
        return False, "trigger needs right C or P"
    expiry = str(req.get("expiry") or "")
    try:
        _dt.date.fromisoformat(expiry)
    except ValueError:
        return False, "trigger needs the staged contract's expiry"
    try:
        level = _num_or_none(req.get("level"))
        qty = int(req.get("qty") or 0)
        ul_tps, ul_sl = _req_tps(req), _num_or_none(req.get("ul_sl"))
    except (TypeError, ValueError):
        return False, "trigger level / qty / TP / SL must be numbers"
    if level is None or level <= 0:
        return False, "trigger needs a level"
    if ul_sl is None:                           # the no-stop rule (user, 2026-11-21), checked when it is placed
        return False, "no stop — stage an underlying SL with the trigger (S + click); every new position needs one"
    if qty < 1 or qty > MAX_CONTRACTS:
        return False, f"qty {qty} outside 1..{MAX_CONTRACTS}"
    spot, age = _spot(eng, tk)
    if not spot or (age is not None and age > UL_STALE_S):
        return False, f"no live {tk} price — cannot place a trigger blind"
    if abs(level - spot) < 0.01:
        return False, f"{level:.2f} is spot — buy now instead"
    if ul_tps or ul_sl is not None:
        why = (validate_ladder(right, level, ul_tps, qty)
               or validate_levels(right, level, sl=ul_sl))
        if why:
            return False, f"trigger TP/SL vs the trigger level: {why}"
    ttl = min(TRIGGER_MAX_S, max(60.0, float(req.get("minutes") or TRIGGER_TTL_S / 60) * 60))
    up = level > spot
    now = time.time()
    d = load_triggers()
    replaced = tk in d
    d[tk] = dict(right=right, expiry=expiry, level=level, dir="up" if up else "down",
                 qty=qty, ul_tps=ul_tps, ul_sl=ul_sl, ul_be=bool(req.get("ul_be")),
                 aggr=req.get("aggr") is True,
                 placed_at=now, expires_at=now + ttl,
                 spot_at=spot, note=str(req.get("note") or "")[:200])
    _save_triggers(d)
    exp = _dt.datetime.fromtimestamp(now + ttl).strftime("%H:%M")
    return True, (f"{tk} TRIGGER: buy {qty}x ATM {'call' if right == 'C' else 'put'} when {tk} "
                  f"{'≥' if up else '≤'} {level:.2f} (spot {spot:.2f}) · until {exp}"
                  + (" · replaced the previous trigger" if replaced else ""))


def cancel_trigger(eng, tk, why):
    d = load_triggers()
    if tk not in d:
        return False, f"no trigger on {tk}"
    t = d.pop(tk)
    _save_triggers(d)
    return True, f"{tk} trigger {t['level']:.2f} cancelled ({why})"


def _check_triggers(eng, now_mod=None):
    d = load_triggers()
    if not d:
        return
    changed, now, side = False, time.time(), sidelined()
    for tk, t in list(d.items()):
        why = ("sidelined" if side
               else "expired" if now >= float(t.get("expires_at") or 0)
               else f"past {_hhmm(_eod_mod())}" if now_mod is not None and now_mod >= _eod_mod()
               else "its expiry has passed" if str(t.get("expiry")) < _et_today()
               else f"{tk} is now held" if (tk in load_positions(eng) or _bot_blocks(eng, tk))
               else None)
        if why:
            d.pop(tk)
            changed = True
            _event(False, f"{tk} entry trigger {t['level']:.2f} CANCELLED — {why}")
            continue
        spot, age = _spot(eng, tk)
        if spot <= 0 or (age is not None and age > UL_STALE_S):
            if not t.get("blind"):
                t["blind"] = True
                changed = True
                _event(False, f"{tk} entry trigger BLIND — no live {tk} price; it will "
                              f"not fire until the price is back")
            continue
        if t.pop("blind", None):
            changed = True
        lv = float(t["level"])
        if not (spot >= lv if t.get("dir") == "up" else spot <= lv):
            continue
        if now_mod is not None and now_mod < RTH_OPEN_MOD:
            continue                    # a pre-market print is not a touch (PRE_OPEN_MSG)
        d.pop(tk)                       # one-shot: gone BEFORE it fires
        _save_triggers(d)
        changed = False
        _event(True, f"{tk} TRIGGER {lv:.2f} touched (spot {spot:.2f}) — buying the ATM "
                     f"{'call' if t['right'] == 'C' else 'put'}")
        _trigger_enter(eng, tk, t, now_mod)
    if changed:
        _save_triggers(d)


def _trigger_enter(eng, tk, t, now_mod):
    pick = _atm_contract(eng, tk, t["expiry"], t["right"])
    if not pick:
        _event(False, f"{tk} trigger: no live {t['expiry']} {t['right']} quote — NOT bought")
        return
    oid, k, b, a, _age = pick
    limit = _entry_limit(b, a, t.get("aggr") is True)
    cap, _basis = max_premium(eng)
    qty = int(t.get("qty") or 1)
    if limit > 0 and limit * qty * 100 > cap:
        qty = int(cap // (limit * 100))
    if qty < 1:
        _event(False, f"{tk} trigger: one {k:g}{t['right']} at {limit:.2f} is over the "
                      f"${cap:,.0f} cap — NOT bought")
        return
    fit = dict(qty=qty, ul_tps=ladder(t))      # the cap may have cut qty: trim far tiers to fit
    _fit_ladder(fit)
    req = dict(action="buy", ticker=tk, option_id=oid, qty=qty, strike=k,
               expiry=t["expiry"], right=t["right"], ul_tps=fit["ul_tps"], ul_sl=t.get("ul_sl"),
               ul_be=t.get("ul_be"), aggr=t.get("aggr") is True,
               note=f"trigger {'≥' if t.get('dir') == 'up' else '≤'} {float(t['level']):.2f}"
                    + (f" · {t['note']}" if t.get("note") else ""))
    _execute(eng, req, os.path.join(DIR, f"{int(time.time()*1e6)}-trigger.json"),
             now_mod if now_mod is not None else _now_mod(), armed_override=True)


def _execute(eng, req, path, now_mod=None, armed_override=False):
    """`armed_override` is a PARAMETER, never a request field: only the
    engine's own entry trigger (_trigger_enter) sets it, because a trigger was
    placed while armed and has its own expiry. A request file cannot."""
    from config import MANUAL_TRADING_ARMED, DRY_RUN
    tk = str(req.get("ticker", "")).upper()
    oid = str(req.get("option_id", ""))
    qty = int(req.get("qty") or 0)

    # 🚨 EXITS ARE NOT GATED ON ARMED. Arming is what lets a position be
    # OPENED; gating the exit on it too would mean disarming mid-session traps
    # you in a 0DTE with no stop. Nor are they gated on the EOD window, the
    # spread collar or the quote age -- every one of those is a reason to
    # REFUSE AN ENTRY and none of them is a reason to refuse an exit.
    act = str(req.get("action") or "buy").lower()
    if act in ("arm", "disarm"):
        ok, msg = (arm(eng, req.get("seconds")) if act == "arm"
                   else disarm(eng, "viewer"))
        return _result(path, ok, msg)
    if act == "exit_aggr":
        # a pricing preference for exits: like CLOSE, not gated on ARMED or the sideline
        return _result(path, *set_exit_aggr(req.get("on")))
    if act == "sideline":
        return _result(path, *sideline(eng))
    if act == "unsideline":
        return _result(path, *unsideline(eng, req.get("answer"), req.get("note")))
    if act == "sync":
        # bookkeeping only (sends no orders), so like CLOSE not gated on ARMED
        return _result(path, *sync_broker(eng, now_mod))
    if act == "panic":
        r = panic(eng, "911")
        return _result(path, not r["skipped"],
                       f"911: closed {len(r['closed'])}"
                       + (f", COULD NOT CLOSE {r['skipped']}"
                          if r["skipped"] else ""))
    if tk not in ALLOWED:
        return _result(path, False, f"{tk} not in {sorted(ALLOWED)}")
    if act == "swap":
        return _result(path, *swap(eng, tk, req, now_mod))
    if act == "trigger":
        return _result(path, *place_trigger(eng, tk, req, now_mod))
    if act == "untrigger":
        return _result(path, *cancel_trigger(eng, tk, "cancelled from the viewer"))
    if act == "close":
        mode = EXIT_911 if str(req.get("mode")) == EXIT_911 else EXIT_MARKETABLE
        if tk not in load_positions(eng):
            # also clears a hold whose position you closed in the broker app,
            # which would otherwise keep the ticker blocked and send 15:55
            # chasing something you no longer own
            return _result(path, False, f"no manual hold on {tk} to close")
        try:
            n = int(req["qty"]) if req.get("qty") not in (None, "") else None
        except (TypeError, ValueError):
            return _result(path, False, "qty must be a whole number of contracts")
        hp = load_positions(eng)[tk]
        if not hp.get("exit_coid") and not hp.get("replacing"):
            for k in _CHASE_KEYS:                  # a fresh close starts its own chase count
                hp.pop(k, None)
        ok = flatten(eng, tk, "viewer close" if n is None else f"viewer scale-out {n}x",
                     mode, qty=n)
        return _result(path, ok, (f"{tk} close sent ({mode})" if n is None
                                  else f"{tk} closing {n}x ({mode})") if ok
                       else f"{tk} close FAILED — position still open")
    if act == "chase":
        # exit-side, like close: not gated on ARMED or the sideline
        return _result(path, *bid_chase(eng, tk))
    if act == "overnight":
        # exit-side bookkeeping: not gated on ARMED or the sideline
        return _result(path, *set_overnight(eng, tk, req))
    if act == "levels":
        # underlying TP/SL: exit-side, so like `close` it is not gated on ARMED
        ok, msg = set_levels(eng, tk, req)
        return _result(path, ok, msg)
    if not MANUAL_TRADING_ARMED:
        return _result(path, False, "MANUAL_TRADING_ARMED is False — not sent")
    if sidelined():
        return _result(path, False, "SIDELINED until tomorrow — not sent")
    if not armed_override and arm_left(eng) <= 0:
        return _result(path, False,
                       "the arming window is CLOSED — arm from the viewer "
                       f"(it opens for {ARM_WINDOW_S/60:.0f} min and expires "
                       f"on its own)")
    # 🚨 NO BUYS ONCE THE FLATTEN WINDOW IS OPEN. poll() runs the EOD sweep
    # BEFORE it drains requests, so an order fired at 15:56 would open a
    # position the sweep has already passed over -- it would sit there until
    # the NEXT loop pass sold it, paying the spread both ways for nothing, and
    # at 15:59 it would sit there until tomorrow.
    if now_mod is not None and now_mod >= _eod_mod():
        return _result(path, False, f"past the {_hhmm(_eod_mod())} flatten — no new "
                                    f"positions")
    if now_mod is not None and now_mod < RTH_OPEN_MOD:
        return _result(path, False, PRE_OPEN_MSG)
    if qty < 1 or qty > MAX_CONTRACTS:
        return _result(path, False, f"qty {qty} outside 1..{MAX_CONTRACTS}")
    if _bot_blocks(eng, tk):
        return _result(path, False, f"{tk} already held by the BOT")
    if tk in load_positions(eng):
        return _result(path, False, f"{tk} already held manually")

    bid, ask, age = _quote(eng, oid)
    if bid is None or ask is None:
        return _result(path, False, f"no live quote for {oid}")
    if age is not None and age > MAX_QUOTE_AGE:
        return _result(path, False, f"quote is {age:.0f}s stale (max "
                                    f"{MAX_QUOTE_AGE:.0f}s)")
    mid = (bid + ask) / 2.0
    if mid > 0 and (ask - bid) / mid > MAX_SPREAD_PCT:
        return _result(path, False,
                       f"spread {bid:.2f}/{ask:.2f} is "
                       f"{(ask-bid)/mid*100:.0f}% of mid (max "
                       f"{MAX_SPREAD_PCT:.0%}) — quote not trustworthy")
    # the same marketable limit bot_runner._fire_entry uses (bot_runner.py:1416), or ask + cushion with AGGR
    aggr = req.get("aggr") is True
    limit = _entry_limit(bid, ask, aggr)
    prem = limit * qty * 100
    cap, basis = max_premium(eng)
    if prem > cap:
        return _result(path, False,
                       f"premium ${prem:,.0f} over the ${cap:,.0f} cap "
                       f"({basis})")
    # Underlying TP/SL STAGED with the order: checked now, BEFORE anything is
    # sent -- you asked for protection, so an order whose protection is
    # nonsensical is refused rather than sent naked.
    try:
        ul_tps, ul_sl = _req_tps(req), _num_or_none(req.get("ul_sl"))
    except (TypeError, ValueError) as e:
        return _result(path, False, f"underlying TP/SL must be prices ({e})")
    # 🚨 NO ENTRY WITHOUT A STOP (user, 2026-11-21: "I genuinely can't imagine a scenario in which having no stop
    # loss could be advantageous"). No override, by the user's choice. Every new position from the viewer -- a buy,
    # an entry trigger at its touch, a swap's re-entry -- carries an underlying SL or is refused here, before
    # anything is sent. Trades placed in the Webull app are outside this guard.
    if ul_sl is None:
        return _result(path, False, "no stop — set an underlying SL first (S + click the chart); "
                                    "every new position needs one")
    if ul_tps or ul_sl is not None:
        spot0 = _spot(eng, tk)[0]
        why = (validate_ladder(_right(oid), spot0, ul_tps, qty)
               or validate_levels(_right(oid), spot0, sl=ul_sl))
        if why:
            return _result(path, False, f"not sent — underlying levels: {why}")

    # 🚨 ARMED MEANS REAL. DRY_RUN GOVERNS THE BOT, NOT YOUR HAND.
    # This used to send only when DRY_RUN was False, which meant the single
    # config that let you trade by hand also turned the bot loose on all nine
    # tickers -- there was no way to run a live hand against a paper bot, which
    # is the only sane way to roll this out. The flags are now what the module
    # docstring always said they were: MANUAL_TRADING_ARMED decides whether
    # YOUR orders are real, DRY_RUN decides whether the BOT's are. There is
    # deliberately no "armed but pretend" state; the whole lesson of this
    # codebase is that a thing which looks live while being fake is the
    # dangerous thing. Disarmed shows the entire UI and refuses at the guard.
    res = eng.webull.place_option_order(
        ticker=tk, option_id=oid, action="BUY", quantity=qty,
        is_closing=False, order_type="LIMIT", limit_price=limit)
    coid = (res or {}).get("client_order_id")
    if not coid:
        return _result(path, False, f"broker rejected: {res}")

    # 🚨 PENDING, NOT HELD. The old code wrote `fill = limit` the instant the
    # order was SENT -- the same assume-don't-confirm bug that was on the exit
    # side, and worse here: an unfilled marketable limit created a hold for a
    # position that does not exist, which 15:55 then tried to SELL. It also
    # recorded the price we were WILLING to pay as the price we GOT, so the
    # panel P&L and every exit decision inherited the slippage as profit --
    # the "paper ledger fiction" _fire_exit's docstring warns about, rebuilt.
    # _check_entries promotes this to a real hold on a CONFIRMED fill, at the
    # ACTUAL fill price and the ACTUAL filled quantity.
    load_positions(eng)[tk] = dict(
        ticker=tk, option_id=oid, qty=qty, limit=limit, entry=None,
        coid=coid, entry_coid=coid, entry_at=time.time(), pending=True,
        trade_id=coid,          # the broker's own id links open to close
        opened=int(time.time()), dry=False,
        strike=req.get("strike"), expiry=req.get("expiry"),
        right=req.get("right"), note=str(req.get("note", ""))[:200],
        ul_tps=ul_tps, ul_sl=ul_sl,     # watched once it fills (_check_levels)
        be_after_tp=bool(req.get("ul_be")),
        aggr=aggr, ask0=round(ask, 2))  # the ask the limit was priced from (fill - ask0 = what AGGR cost)
    save_positions(eng)
    lv = "".join([f" · AGGR (ask {ask:.2f} + {AGGR_CUSHION:.2f})" if aggr else "",
                  f" · TP {_tps_text(ul_tps)}" if ul_tps else "",
                  f" · SL {ul_sl:.2f}" if ul_sl is not None else "",
                  " · SL → entry after a TP" if req.get("ul_be") else ""])
    return _result(path, True,
                   f"{tk} BUY {qty}x {oid} @ limit {limit:.2f} "
                   f"(${prem:,.0f}){lv} — SENT, awaiting fill",
                   dict(limit=limit, qty=qty, premium=prem, coid=coid))


KEEP_EVENTS = 400              # the viewer only ever reads the newest 60

# 🚨 A SEPARATE FILE FROM bot_executions_log.jsonl, AND IT MUST STAY SEPARATE.
# That ledger is the RESEARCH POPULATION -- research_rules and the sim read it,
# and every study's trade counts come out of it. Discretionary trades are
# selected by a human on unrecorded criteria; folding them in would silently
# contaminate the population that every backtest result is measured against.
# They are a dataset of their OWN, to be analysed on their own terms.
#
# Never pruned. The telemetry feed (live/orders) is a rolling window capped at
# KEEP_EVENTS; this is the permanent record. A manual round trip used to exist
# ONLY in that rolling window, so the P&L of a completed discretionary trade
# evaporated -- which is exactly the mechanism by which winners get remembered
# and the identical setups that failed never get enumerated.
LEDGER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "manual_executions.jsonl")


def _log_manual(kind, pos, ctx=None, **extra):
    """Append one append-only row. `kind` is "open" or "close", linked by
    trade_id, so an entry survives even if the exit never happens (expiry, a
    crash, a hand-close in the app) and orphans stay VISIBLE rather than
    quietly absent. Never raises -- a ledger write must not break a fill."""
    try:
        # A hold persisted by an older build has no trade_id. Synthesise a
        # stable one rather than writing null, or the open/close join silently
        # collapses every such trade into a single "None" bucket.
        tid = pos.get("trade_id") or (
            f"legacy-{pos.get('option_id')}-{pos.get('opened') or 0}")
        rec = dict(kind=kind, ts=int(time.time()), trade_id=tid,
                   ticker=pos.get("ticker"), option_id=pos.get("option_id"),
                   strike=pos.get("strike"), right=pos.get("right"),
                   expiry=pos.get("expiry"), qty=pos.get("qty"),
                   entry=pos.get("entry"), entry_limit=pos.get("limit"),
                   adopted=bool(pos.get("adopted")),
                   dry=bool(pos.get("dry")), note=pos.get("note") or "")
        # STOP RECORDER (user, 2026-11-23): every row carries the stop as it stands; an entry also records spot at
        # the fill and how far the stop sat from it ($ and bp). Stop MOVES are their own "stop" rows (_log_stop).
        rec["ul_sl"] = pos.get("ul_sl")
        if kind == "open":
            sp, sl = pos.get("ul_at_fill"), pos.get("ul_sl")
            rec["spot_at_fill"] = sp
            if sp and sl is not None:
                rec["sl_dist"] = round(abs(float(sp) - float(sl)), 2)
                rec["sl_dist_bp"] = round(abs(float(sp) - float(sl)) / float(sp) * 1e4, 1)
        rec.update(extra)
        if ctx:
            rec["ctx"] = ctx
        with open(LEDGER, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, separators=(",", ":"),
                               default=str) + "\n")
    except Exception as e:                      # noqa: BLE001 -- deliberate
        print(f"  ⚠️ manual ledger write failed ({kind}): "
              f"{type(e).__name__}: {e}")


def _log_stop(eng, tk, pos, old, new, why):
    """A stop MOVE (user, 2026-11-23): old -> new, spot at that moment and the new distance. Ledger kind "stop";
    every ledger reader filters kind "open" / "close", so these rows never change a P&L."""
    spot, _age = _spot(eng, tk)
    _log_manual("stop", pos, None, sl_from=old, sl_to=new, why=why,
                spot=round(spot, 2) if spot else None,
                sl_dist=round(abs(spot - new), 2) if spot and new is not None else None,
                sl_dist_bp=round(abs(spot - new) / spot * 1e4, 1) if spot and new is not None else None)


def _context(eng, tk):
    """Market state at this instant, for the ledger. Same schema as the
    viewer's note capture, so notes and fills join field-for-field."""
    try:
        import live_state
        return live_state.decision_context(eng, tk)
    except Exception:
        return None


def _event(ok, msg):
    """A telemetry event with no originating request -- EOD sweeps, 911s and
    fill confirmations. Written into live/orders as a bare .result.json so it
    lands in the viewer's Guard Telemetry feed alongside everything else; an
    exit that happened without you asking is exactly what the feed is for.

    Pruned, because these are no longer only user-initiated: fills, stalls and
    escalations all write one, the viewer re-lists the whole directory every
    5s, and nothing else ever deletes them.
    """
    try:
        _write_atomic(os.path.join(DIR, f"{int(time.time()*1e6)}.result.json"),
                      dict(ok=bool(ok), msg=str(msg), at=int(time.time())))
        fns = sorted(f for f in os.listdir(DIR) if f.endswith(".result.json"))
        for f in fns[:-KEEP_EVENTS]:            # filenames are microsecond ts
            try:
                os.unlink(os.path.join(DIR, f))
            except OSError:
                pass
    except OSError:
        pass
    print(f"  {'✅' if ok else '🚫'} {msg}")


def _exit_price(bid, ask, mode):
    """Where to put a closing SELL limit.

    🚨 THE LIMIT IS NOT THE PRICE YOU GET. A marketable SELL limit fills
    against the RESTING BID (86.4% at exactly the bid; sim_core:195), so the
    number here is not what you receive -- it is how far the bid may fall
    while the order travels and still find you. Both modes normally fill at
    the bid. 911 is not "sell for half"; it is "sell even if the bid halves
    on the way".

    marketable : the house convention for a non-directional exit, the same
                 arithmetic as the shutdown flatten (bot_runner.py:879) and
                 the startup reconcile -- bid less FILL_COST spreads, floored
                 at EXIT_FLOOR_FRAC of the bid.
    chase      : a stalled exit's re-price: bid - max($0.05, 10%) (CHASE_CUSHION).
    911        : bid - max($0.10, 20%) (CUSHION_911), floored at EXIT_FLOOR_FRAC
                 of the bid. It WAS the floor itself (half the bid) until
                 2026-11-24 -- deep enough that Webull cancelled 17 of 26 such
                 orders within seconds (see CHASE_CUSHION).
    """
    from config import EXIT_FLOOR_FRAC, FILL_COST
    b = float(bid or 0.0)
    floor = max(0.01, round(b * EXIT_FLOOR_FRAC, 2))
    if b <= 0:
        return floor
    if mode in (EXIT_CHASE, EXIT_911):
        lo, frac = CHASE_CUSHION if mode == EXIT_CHASE else CUSHION_911
        return max(floor, round(b - max(lo, b * frac), 2))
    spread = max(0.0, float(ask or 0.0) - b)
    px = b - spread * FILL_COST
    if exit_aggr_on():
        px = min(px, b - EXIT_AGGR_CUSHION)        # EXIT AGGR (see EXIT_AGGR_CUSHION)
    return max(floor, round(px, 2))


def flatten(eng, tk, reason="MANUAL EOD", mode=EXIT_MARKETABLE, qty=None):
    """Place a closing SELL for a manual hold -- all of it, or `qty`
    contracts of it (a scale-out, operator 2026-10-14). Fills are booked as
    they arrive (_book_exit), so a scale-out shrinks the hold and leaves the
    rest watched by its TP/SL and the 15:55 sweep.

    🚨 THE HOLD IS NOT DROPPED UNTIL THE FILL IS CONFIRMED. The first version
    popped manual_holds[tk] the moment the order was SENT. A rejected or
    unfilled exit therefore left a live 0DTE position the bot had forgotten:
    the ticker unblocked for a bot entry on top of it, and the 15:55 sweep no
    longer knew it existed. The coid is stored on the position and
    `_check_exits` pops it on FILLED, chasing if it stalls.

    Returns True when an exit is in flight or already filled.
    """
    from config import DRY_RUN
    pos = load_positions(eng).get(tk)
    if not pos:
        return False
    if pos.get("exit_coid"):
        return True                     # already in flight; _check_exits owns it
    if pos.get("pending"):
        # Nothing is owned yet -- the right "close" is to cancel the ENTRY.
        # Selling here would open a short in a contract we do not hold.
        if not pos.get("cancel_sent") and pos.get("entry_coid"):
            try:
                eng.webull.cancel_option_order(pos["entry_coid"])
            except Exception as e:              # noqa: BLE001
                print(f"  ⚠️ cancel pending entry {tk}: {type(e).__name__}: {e}")
            pos["cancel_sent"] = True
            save_positions(eng)
            _event(True, f"{tk} entry still pending — CANCELLED instead of sold "
                         f"({reason})")
        return True
    # 🚨 THREE VALUES. `_quote` grew an `age` return when the spread collar was
    # rewritten (2026-09-22) and this call was left unpacking two, so flatten()
    # raised ValueError on EVERY call -- swallowed by poll()'s except, which
    # printed a warning and left the position open. The one exit that protects
    # against forgetting a 0DTE was silently dead. Caught by test_order_loop.
    bid, ask, _age = _quote(eng, pos["option_id"])
    # 🚨 NOTHING TO SELL INTO. On 2026-12-08 the 15:55 sweep chased 2x IWM 272C (0DTE, IWM ~270.5, no bid) with
    # $0.01 SELLs, cancelled and re-sent every 5 s -- 21 rounds before the bot was stopped by hand, and it would
    # have gone on to 16:15. An AUTOMATIC end-of-day exit of a contract expiring today, whose fresh quote shows
    # no bid and an ask of at most NO_BID_ASK_MAX (or none), is left to expire: nothing is sent, said once. Every
    # pass checks again, so a bid that comes back before 16:15 is sold into. A button (Close, 911, bid chase)
    # always sends; so does a hold whose quote is missing or stale (then we cannot tell).
    if (bid is None and _base_reason(reason).startswith("EOD") and _age is not None and _age <= NO_BID_AGE_MAX
            and (ask is None or ask <= NO_BID_ASK_MAX) and str(pos.get("expiry") or "9999") <= _et_today()):
        today = _et_today()
        if pos.get("no_bid_told") != today:
            pos["no_bid_told"] = today
            save_positions(eng)
            _event(False, f"{tk} {pos.get('qty')}x {pos.get('option_id')} has NO BID (ask "
                          f"{'none' if ask is None else f'{ask:.2f}'}) — left to EXPIRE WORTHLESS, no $0.01 orders sent. "
                          f"It is sold if a bid appears before {_hhmm(_sweep_end_mod())}; press Close to send one anyway")
        return False
    px = _exit_price(bid, ask, mode)
    held = int(pos["qty"])
    qty = held if qty is None else max(1, min(int(qty), held))

    if pos.get("dry"):
        # a simulated fill gets a simulated exit: book at the bid, not at the
        # limit, the way _fire_exit does
        fill = max(0.01, round(min(bid or px, max(px, bid or px)), 2))
        _event(True, f"{tk} CLOSED {qty}x @ ~{fill:.2f} ({reason}) [DRY]")
        entry = float(pos.get("entry") or 0)
        _log_manual("close", pos, _context(eng, tk), exit=fill, qty=qty,
                    exit_mode=mode, exit_reason=reason, remaining=held - qty,
                    roe_pct=(round((fill - entry) / entry * 100, 2)
                             if entry > 0 else None))
        if qty < held:
            pos["qty"] = held - qty
        else:
            load_positions(eng).pop(tk, None)
        save_positions(eng)
        return True

    # 🚨 A REAL POSITION ALWAYS GETS A REAL EXIT. No DRY_RUN check, no ARMED
    # check. `dry` is a property of the POSITION, not of a global flag: a hold
    # adopted from the broker, or one opened while armed, is real regardless of
    # what the bot is doing. Both flags govern OPENING -- gating the exit on
    # them means a paper or disarmed bot watches your 0DTE expire because it
    # was not "allowed" to close it, which is the exact failure the 15:55
    # sweep exists to prevent. Closing is only ever risk-reducing, and the
    # only way manual_holds contains a real position is that you own it.
    if DRY_RUN:
        print(f"  ⚠️ {tk}: DRY_RUN=True but this position is REAL — sending a "
              f"real closing order. DRY_RUN governs the BOT's trades.")

    # 🚨 DOES THE POSITION STILL EXIST? Ask before selling it.
    # We adopt at startup and then never re-check. On 2026-09-23 a broker-side
    # bracket closed an adopted IWM position mid-session; our hold went stale,
    # and at 15:55 the sweep sent a SELL for 2 contracts that were not there.
    # It was tagged SELL_TO_CLOSE so nothing bad came of it, but the order
    # should never have left. One extra call on a path taken a handful of
    # times a day is cheap insurance against selling what you do not own.
    # `None` means we could not tell -- proceed, because failing to check is
    # not a reason to block an exit.
    if _position_gone(eng, pos["option_id"]) is True:
        # 🚨 PULL THE BOOK ON THE WAY OUT. If a bracket leg filled and the OCO
        # linkage did not cancel its partner, that partner is still resting on
        # a contract we no longer own -- a live SELL with nothing behind it.
        cancel_resting(eng, pos["option_id"], why="position gone")
        _event(True, f"{tk} is no longer held at the broker (closed by hand "
                     f"or by your own bracket) — nothing to sell, releasing "
                     f"the hold instead of sending an order")
        load_positions(eng).pop(tk, None)
        save_positions(eng)
        return True

    # 🚨 CLEAR THE BOOK FIRST. A bracket set by hand in the broker app rests
    # as two SELLs for the FULL position; ours would be a third. Cancelling is
    # unambiguously right here -- flatten is only ever called because you have
    # decided to be out, and a TP that fires after we sell is a naked short.
    if cancel_resting(eng, pos["option_id"], why=reason):
        # the bracket is gone from the book, so the record of it must go too,
        # or a re-armed exit would refuse to re-attach one later
        pos.pop("bracket", None)
        save_positions(eng)

    try:
        res = eng.webull.place_option_order(
            ticker=tk, option_id=pos["option_id"], action="SELL",
            quantity=qty, is_closing=True, order_type="LIMIT", limit_price=px)
    except Exception as e:                      # noqa: BLE001 -- deliberate
        pos["exit_cool_until"] = time.time() + EXIT_COOLDOWN_S
        save_positions(eng)
        _event(False, f"{tk} exit FAILED to send: {type(e).__name__}: {e} "
                      f"— POSITION STILL OPEN")
        return False
    coid = (res or {}).get("client_order_id")
    if not coid or (res or {}).get("accepted") is False:
        # 🚨 NOT SENT. A coid comes back even for a rejected order (it is
        # minted locally), so `accepted` is the test. Schedule a retry --
        # _check_exits re-sends it -- rather than tracking a ghost.
        why = (res or {}).get("error") or "rejected"
        n = int((pos.get("exit_retry") or {}).get("n") or 0) + 1   # sends so far
        if n < EXIT_RETRY_MAX:
            pos["exit_retry"] = dict(mode=mode, reason=reason, n=n, at=time.time(),
                                     qty=(qty if qty < held else None))
            save_positions(eng)
            _event(False, f"{tk} exit NOT ACCEPTED ({why[:120]}) — attempt "
                          f"{n}/{EXIT_RETRY_MAX}, retrying in {EXIT_RETRY_S:.0f}s, "
                          f"POSITION STILL OPEN")
        else:
            pos.pop("exit_retry", None)
            pos["exit_cool_until"] = time.time() + EXIT_COOLDOWN_S
            save_positions(eng)
            _event(False, f"{tk} exit rejected {EXIT_RETRY_MAX}x ({why[:120]}) — "
                          f"POSITION STILL OPEN, CLOSE IT IN THE BROKER APP")
        return False
    pos.pop("exit_retry", None)
    pos.pop("exit_cool_until", None)
    pos.update(exit_coid=coid, exit_at=time.time(), exit_px=px,
               exit_mode=mode, exit_reason=reason, exit_qty=qty, exit_booked=0)
    save_positions(eng)
    _event(True, f"{tk} exit sent: SELL {qty}x"
                 + (f" of {held}" if qty < held else "")
                 + f" @ limit {px:.2f} ({reason}, {mode}"
                 + (f", EXIT AGGR bid {float(bid or 0):.2f} - {EXIT_AGGR_CUSHION:.2f}"
                    if mode == EXIT_MARKETABLE and exit_aggr_on() else "") + ")")
    return True


def _right(pos_or_oid):
    """'C' or 'P' from a hold (its `right`, else its OCC) or an OCC string."""
    if isinstance(pos_or_oid, dict):
        r = str(pos_or_oid.get("right") or "").upper()[:1]
        if r in ("C", "P"):
            return r
        pos_or_oid = pos_or_oid.get("option_id") or ""
    s = str(pos_or_oid)
    return s[-9] if len(s) >= 9 and s[-9] in ("C", "P") else None


def _spot(eng, tk):
    """(price, seconds since the last underlying tick). Age None if unknown."""
    try:
        px = float(eng.get_spot_price(tk) or 0)
    except Exception:                           # noqa: BLE001
        px = 0.0
    last = (getattr(eng.webull.tick_builder, "last_tick_at", None) or {}).get(tk)
    return px, (time.time() - last) if last else None


def _beyond(right, kind, spot, level):
    """Is spot at/through `level`? A call profits UP, a put DOWN."""
    up = (right == "C") == (kind == "tp")
    return spot >= level if up else spot <= level


def validate_levels(right, spot, tp=None, sl=None):
    """None if the levels make sense for this option at this spot, else why not.
    A level already on the wrong side of spot would fire the instant it is
    set -- a slipped click, not a stop -- so it is refused."""
    if right not in ("C", "P"):
        return "cannot tell call from put for this contract"
    if not spot or spot <= 0:
        return "no live underlying price to check the levels against"
    for kind, lv in (("tp", tp), ("sl", sl)):
        if lv is None:
            continue
        if lv <= 0:
            return f"{kind.upper()} must be a positive price"
        if _beyond(right, kind, spot, lv):
            side = "above" if (right == "C") == (kind == "tp") else "below"
            return (f"{kind.upper()} {lv:.2f} must be {side} spot {spot:.2f} for a "
                    f"{'call' if right == 'C' else 'put'}")
    return None


def _num_or_none(v):
    if v is None or v == "":
        return None
    return round(float(v), 2)


# ---- TP LADDER (operator, 2026-10-17) ---------------------------------------
# Up to MAX_TP_TIERS underlying take-profits per hold, each selling its own
# number of contracts: `ul_tps` = [[level, qty], ...], NEAREST FIRST. A tier
# with qty None means "everything still held" -- a single plain TP, which is
# exactly the pre-ladder behaviour, so a hold that only ever had `ul_tp` reads
# as [[ul_tp, None]]. Contracts no tier claims are the RUNNER: they leave on
# the SL, by hand, or at 15:55. Every contract that is SOLD -- a tier firing
# or a manual scale-out -- comes off the NEAREST tier first (_consume_ladder),
# so a manual scale-out counts as taking TP1 early (operator's choice). The
# SL always closes everything left.
MAX_TP_TIERS = 3


def ladder(pos):
    """The hold's TP tiers, nearest first: [[level, qty or None], ...]."""
    t = pos.get("ul_tps")
    if t is None and pos.get("ul_tp") is not None:
        t = [[pos["ul_tp"], None]]
    return [list(x) for x in (t or [])]


def _parse_tps(raw):
    """A request's tier list -> [[level, qty or None], ...]; ValueError if malformed."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)) or len(raw) > MAX_TP_TIERS:
        raise ValueError(f"at most {MAX_TP_TIERS} TP tiers")
    out = []
    for x in raw:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("each TP tier is [level, contracts]")
        lv = _num_or_none(x[0])
        q = None if x[1] in (None, "") else int(x[1])
        if lv is None:
            raise ValueError("a TP tier needs a level")
        if q is not None and q < 1:
            raise ValueError("a TP tier sells at least 1 contract")
        out.append([lv, q])
    return out


def validate_ladder(right, ref, tps, qty):
    """None if the tiers make sense, else why not. Sorts `tps` nearest first
    in place. `ref` is spot (or the trigger level for a staged trigger)."""
    if not tps:
        return None
    for lv, _q in tps:
        why = validate_levels(right, ref, tp=lv)
        if why:
            return why
    tps.sort(key=lambda x: x[0], reverse=(right == "P"))
    lv = [x[0] for x in tps]
    if len(set(lv)) != len(lv):
        return "two TP tiers at the same level"
    if len(tps) > 1 and any(q is None for _, q in tps):
        return "with more than one TP tier, every tier needs a contract count"
    tot = sum(q for _, q in tps if q is not None)
    if qty and tot > int(qty):
        return f"TP tiers add up to {tot} contracts; the position is {int(qty)}"
    return None


def _tps_text(tps):
    return ", ".join(f"{lv:.2f}" + (f"×{q}" if q else "") for lv, q in tps) or "—"


def _req_tps(req):
    """An order/trigger request's ladder: `ul_tps`, else the single `ul_tp`."""
    if req.get("ul_tps") is not None:
        return _parse_tps(req["ul_tps"])
    tp = _num_or_none(req.get("ul_tp"))
    return [[tp, None]] if tp is not None else []


def _fit_ladder(pos):
    """Trim the FARTHEST tiers until they fit the hold (a partial entry fill,
    or a trigger whose qty the premium cap cut)."""
    t = pos.get("ul_tps")
    if not t:
        return
    over = sum(q for _, q in t if q) - int(pos.get("qty") or 0)
    while over > 0 and t and t[-1][1]:
        take = min(t[-1][1], over)
        t[-1][1] -= take
        over -= take
        if not t[-1][1]:
            t.pop()


def _consume_ladder(pos, n):
    """`n` contracts were sold: take them off the NEAREST tiers first."""
    t = pos.get("ul_tps")
    if not t:
        return
    for tier in list(t):
        if n <= 0:
            break
        if tier[1] is None:
            continue                            # "all that's left" -- still is
        take = min(tier[1], n)
        tier[1] -= take
        n -= take
        if not tier[1]:
            t.remove(tier)
    pos.pop("ul_tp_since", None)


def _sl_to_entry(eng, tk, pos):
    """BREAK-EVEN AFTER A TP (opt-in per hold, `be_after_tp`). Move the SL to
    the underlying's price at the fill (`ul_at_fill`), only if that TIGHTENS
    it, and only if it is still on the stop side of spot -- otherwise it would
    fire the instant it is set."""
    lv, right, cur = pos.get("ul_at_fill"), _right(pos), pos.get("ul_sl")
    if lv is None:
        _event(False, f"{tk} SL not moved to entry — no underlying price was recorded at the fill")
        return
    if cur is not None and not (lv > cur if right == "C" else lv < cur):
        return
    spot, _age = _spot(eng, tk)
    why = validate_levels(right, spot, sl=lv)
    if why:
        _event(False, f"{tk} SL NOT moved to the entry level {lv:.2f}: {why}")
        return
    _log_stop(eng, tk, pos, cur, lv, "break-even after a TP")
    pos["ul_sl"] = lv
    pos.pop("ul_sl_since", None)
    _event(True, f"{tk} TP filled — SL moved to the entry level {lv:.2f} "
                 f"for the {int(pos.get('qty') or 0)} still held")


def set_levels(eng, tk, req):
    """Viewer action `levels`: set / move / clear the underlying TP ladder and
    SL on a manual hold (pending or filled). Only the keys PRESENT in the
    request are touched; a present key with null clears it. `tps` is the whole
    ladder; `tp` (a single level) is the pre-ladder form and means one tier
    for everything held. `be` turns break-even-after-a-TP on or off. Not gated
    on ARMED -- these only ever close."""
    pos = load_positions(eng).get(tk)
    if not pos:
        return False, f"no manual hold on {tk} to attach levels to"
    if pos.get("exit_coid") or pos.get("exit_retry"):
        return False, f"{tk} is already exiting — levels not changed"
    try:
        sl_new = _num_or_none(req["sl"]) if "sl" in req else None
        if "tps" in req:
            tps = _parse_tps(req["tps"])
        elif "tp" in req:
            tp = _num_or_none(req["tp"])
            tps = [[tp, None]] if tp is not None else []
        else:
            tps = None                          # ladder unchanged
    except (TypeError, ValueError) as e:
        return False, f"{tk}: levels must be prices ({e})"
    spot, _age = _spot(eng, tk)
    right = _right(pos)
    if tps is not None:
        why = validate_ladder(right, spot, tps, pos.get("qty"))
        if why:
            return False, f"{tk}: {why}"
    if sl_new is not None:
        why = validate_levels(right, spot, sl=sl_new)   # only what changed
        if why:
            return False, f"{tk}: {why}"
    if "be" in req and bool(req["be"]) and pos.get("ul_at_fill") is None and not pos.get("pending"):
        return False, f"{tk}: no underlying price was recorded at this fill — break-even unavailable"
    if tps is not None:
        pos["ul_tps"] = tps
        pos.pop("ul_tp", None)
        pos.pop("ul_tp_since", None)
    if "sl" in req:
        if sl_new != pos.get("ul_sl"):
            _log_stop(eng, tk, pos, pos.get("ul_sl"), sl_new, str(req.get("why") or "viewer")[:40])
        pos["ul_sl"] = sl_new
        pos.pop("ul_sl_since", None)
    if "be" in req:
        pos["be_after_tp"] = bool(req["be"])
    save_positions(eng)
    sl = pos.get("ul_sl")
    msg = (f"{tk} underlying levels: TP {_tps_text(ladder(pos))}"
           + (f" · SL {sl:.2f}" if sl is not None else " · SL —")
           + (" · SL → entry after a TP" if pos.get("be_after_tp") else ""))
    return True, msg + f" (spot {spot:.2f})"


def _check_levels(eng):
    """Fire a hold's underlying TP/SL. Runs every loop pass; cheap, and only
    writes the hold file when something actually changes."""
    for tk, pos in list((getattr(eng, "manual_holds", None) or {}).items()):
        tps, sl = ladder(pos), pos.get("ul_sl")
        if not tps and sl is None:
            continue
        if (pos.get("pending") or pos.get("exit_coid") or pos.get("exit_retry")
                or pos.get("cancel_sent") or _exit_cooling(pos)):
            continue                            # not held yet, or already leaving
        # a pre-market or after-hours print is not a touch: the broker refuses the
        # SELL anyway. A level gapped through overnight fires at the open instead.
        if not _options_open():
            continue
        spot, age = _spot(eng, tk)
        if spot <= 0 or (age is not None and age > UL_STALE_S):
            if not pos.get("ul_blind"):
                pos["ul_blind"] = True
                save_positions(eng)
                _event(False, f"{tk} underlying TP/SL BLIND — no live {tk} price"
                              + (f" for {age:.0f}s" if age else "")
                              + "; levels are NOT being watched")
            continue
        if pos.pop("ul_blind", None):
            save_positions(eng)
            _event(True, f"{tk} underlying price back — TP/SL watching again")
        right = _right(pos)
        now = time.time()
        # the ladder is nearest first, so if any tier is through, tier 1 is;
        # its confirm clock gates the whole ladder, and a gap through several
        # tiers sells them together in one order
        for kind, lv in (("tp", tps[0][0] if tps else None), ("sl", sl)):
            if lv is None:
                continue
            key = f"ul_{kind}_since"
            if not _beyond(right, kind, spot, lv):
                pos.pop(key, None)
                continue
            since = pos.setdefault(key, now)
            if now - since < UL_CONFIRM_S:
                continue
            n = None                            # SL: everything
            label = f"{lv:.2f}"
            if kind == "tp":
                hit = [x for x in tps if _beyond(right, "tp", spot, x[0])]
                held = int(pos.get("qty") or 0)
                n = (None if any(q is None for _, q in hit)
                     else sum(q for _, q in hit))
                if n is not None and n >= held:
                    n = None
                label = _tps_text(hit)
            reason = (f"UNDERLYING {kind.upper()} {label} "
                      f"(spot {spot:.2f}, held {now - since:.1f}s)")
            _event(True, f"{tk} {reason} — closing "
                         + (f"{n} of {int(pos.get('qty') or 0)}" if n else "all")
                         + ", marketable, then chasing the bid")
            pos.pop(key, None)
            flatten(eng, tk, reason, EXIT_MARKETABLE, qty=n)
            break


def _poll_due(pos, key):
    """True if this order is due for a status check. Rate-limit protection.

    🚨 THE KEY IS PER-PHASE, NOT PER-POSITION. Entry and exit polls both live
    on the same dict; sharing one timestamp meant a just-promoted entry
    blocked the first exit status check for STATUS_POLL_S, and on a fast
    close the exit looked unconfirmed for no reason.
    """
    # a cancel-for-re-price in flight is polled faster, for those few seconds only
    gap = REPLACE_POLL_S if (key == "last_exit_poll" and pos.get("replacing")) else STATUS_POLL_S
    if time.time() - float(pos.get(key) or 0) < gap:
        return False
    pos[key] = time.time()
    return True


def _status(eng, coid):
    """(status, filled_qty, fill_price, readable).

    🚨 `readable=False` MEANS WE ARE BLIND, NOT THAT THE ORDER IS WORKING.
    get_order_status returns status=None when the CHECK failed -- a 429, a
    network blip, a parse error. Treating that as "not filled yet" is what
    kept a dead IWM exit in flight for minutes on 2026-09-23, warning every
    20s about an order for a position that no longer existed. The distinction
    is the same one get_live_option_quote_ex draws with its `ok` flag, and it
    matters for the same reason.
    """
    try:
        s = eng.webull.get_order_status(coid) or {}
    except Exception as e:                      # noqa: BLE001 -- deliberate
        print(f"  ⚠️ order status {coid}: {type(e).__name__}: {e}")
        return None, 0.0, 0.0, False
    st = s.get("status")
    return (st, float(s.get("filled_qty") or 0),
            float(s.get("fill_price") or 0), st is not None)


def _position_gone(eng, option_id):
    """Does the broker still show this contract? None if we cannot tell.

    The ground truth an order status cannot give us. A hold closed by hand in
    the app, or by a broker-side bracket, leaves our memory stale and every
    order we send against it meaningless.
    """
    # 🚨 A FAILED READ IS NOT AN EMPTY ACCOUNT. get_open_option_positions
    # swallows errors and returns []; on 2026-11-01 a 429 here read as "gone"
    # and released a real IWM hold. Ask it to raise instead.
    try:
        pos = eng.webull.get_open_option_positions(raise_errors=True) or []
    except Exception:                           # noqa: BLE001
        return None
    for p in pos:
        if p.get("occ") == option_id and p.get("quantity"):
            return False
    return True


def _check_entries(eng):
    """Promote a PENDING manual entry to a real hold, on a confirmed fill only.

    Mirrors _check_exits. The hold's `qty` and `entry` come from the BROKER's
    filled quantity and fill price, never from what we asked for, so the
    position in memory is the position you own and the P&L is the P&L you got.

    🚨 THE CANCEL/FILL RACE IS HANDLED BY NOT POPPING ON CANCEL-SENT.
    A stalled entry sends a cancel and then WAITS for the status to confirm
    it. If the cancel lost the race and the order actually filled, the next
    pass sees FILLED and creates the hold correctly. Popping at cancel-time
    would have left a real position with nothing tracking it -- no entry
    block, no 15:55 flatten, invisible in the viewer.
    """
    for tk, pos in list((getattr(eng, "manual_holds", None) or {}).items()):
        if not pos.get("pending"):
            continue
        coid = pos.get("entry_coid")
        if not coid or not _poll_due(pos, "last_entry_poll"):
            continue
        st, fq, fpx, readable = _status(eng, coid)
        if not readable:
            # blind, not "still working" -- never advance the stall clock on a
            # check that did not happen
            pos["blind"] = int(pos.get("blind") or 0) + 1
            if pos["blind"] == BLIND_BEFORE_VERIFY:
                _event(False, f"{tk} entry status unreadable "
                              f"{pos['blind']}x (rate limit / network) — "
                              f"state UNKNOWN, CHECK THE BROKER")
            pos["entry_at"] = time.time()       # do not time out while blind
            save_positions(eng)
            continue
        pos.pop("blind", None)
        if st == "FILLED" or (st == "PARTIAL_FILLED" and fq > 0):
            want = int(pos.get("qty") or 0)
            got = int(fq) or want
            fill = fpx or float(pos.get("limit") or 0)
            if st == "PARTIAL_FILLED" and got < want:
                # own what filled, cancel the rest -- a hold whose qty does not
                # match the account is a flatten that leaves a stub behind.
                # 🚨 AND KEEP WATCHING THE REST UNTIL THE BROKER SAYS IT IS DONE (2026-11-27): the cancel can be
                # refused (417 "Order can not be canceled" while the rest is mid-fill); the 2nd of 2 SPY 722C then
                # filled after we had dropped the order, and sat untracked until adopted.
                # _check_rest polls the order to a final status and owns any late fill (see REST_FILE).
                try:
                    eng.webull.cancel_option_order(coid)
                except Exception:               # noqa: BLE001
                    pass
                _rest_add(coid, tk, pos, want, got, fill)
            pos.update(pending=False, qty=got, entry=round(fill, 2),
                       entry_coid=None, filled_at=int(time.time()))
            spot, _age = _spot(eng, tk)
            if spot > 0:
                pos["ul_at_fill"] = round(spot, 2)  # the break-even level (_sl_to_entry)
            _fit_ladder(pos)                    # a partial fill can't carry tiers for contracts it doesn't own
            save_positions(eng)
            _cash_stale()
            slip = (fill - float(pos.get("limit") or fill))
            # context captured AT THE FILL, not at the click and not at the
            # exit -- it is the state the position was actually opened into
            # vs the ask the limit was priced from: + = paid above it (what an AGGR cushion actually cost)
            ask_slip = round(fill - float(pos["ask0"]), 4) if pos.get("ask0") else None
            _log_manual("open", pos, _context(eng, tk), source="viewer",
                        partial=(got < want), requested_qty=want,
                        slip=round(slip, 4) if pos.get("limit") else None,
                        aggr=bool(pos.get("aggr")), ask0=pos.get("ask0"), ask_slip=ask_slip,
                        fill_s=round(time.time() - float(pos.get("entry_at") or time.time()), 1))
            _event(True, f"{tk} entry FILLED {got}x @ {fill:.2f}"
                         + (f" (limit {pos['limit']:.2f}, "
                            f"{slip:+.2f} slip)" if pos.get("limit") else "")
                         + (f" [AGGR: {ask_slip:+.2f} vs ask {pos['ask0']:.2f}]"
                            if pos.get("aggr") and ask_slip is not None else "")
                         + (f" [PARTIAL of {want}]"
                            if got < want else ""))
            continue
        if st in ("CANCELLED", "FAILED"):
            load_positions(eng).pop(tk, None)
            save_positions(eng)
            _event(False, f"{tk} entry {st} — no position taken")
            continue
        if time.time() - float(pos.get("entry_at") or 0) > ENTRY_CHASE_S:
            if pos.get("cancel_sent"):
                continue                        # waiting on the status to settle
            try:
                eng.webull.cancel_option_order(coid)
            except Exception as e:              # noqa: BLE001
                print(f"  ⚠️ cancel entry {tk}: {type(e).__name__}: {e}")
            pos["cancel_sent"] = True
            save_positions(eng)
            _event(False, f"{tk} entry unfilled after {ENTRY_CHASE_S:.0f}s — "
                          f"cancel sent, not chasing")


# ---- the rest of a partly filled entry (2026-11-27) -------------------------
# A partial entry fill becomes a hold at once (it must be closeable), but the
# REST of that order is not finished until the broker says so: the cancel we
# send can be refused while the rest is mid-fill. Until 11-27 the order was
# forgotten at the partial fill, so a late fill left a contract nobody tracked
# (no exit, no stop, no 15:55 flatten). Now each such order is kept here, in a
# FILE (a restart must not forget it), and polled to a final status; a late
# fill is owned the way the user's last instruction on that ticker says:
#   still holding that contract    -> added to the hold (entry = size-weighted)
#   the hold is closing right now  -> waits for that exit, then sold the same way
#   the hold is gone (you closed)  -> a hold is made for it and SOLD at once (chase)
#   holding a DIFFERENT contract   -> cannot merge: a loud event, close it in the app
REST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "manual_rest.json")
REST_RECANCEL_S = 5.0
REST_GIVE_UP_S = 15 * 60


def _rest_load():
    d = _read(REST_FILE)
    return d if isinstance(d, dict) else {}


def _rest_save(d):
    try:
        _write_atomic(REST_FILE, d)
    except OSError as e:
        print(f"  ⚠️ rest file write failed: {type(e).__name__}: {e}")


def _rest_add(coid, tk, pos, want, got, fill):
    d = _rest_load()
    d[coid] = dict(tk=tk, option_id=pos.get("option_id"), want=int(want), counted=int(got), px0=float(fill or 0),
                   strike=pos.get("strike"), expiry=pos.get("expiry"), right=pos.get("right"),
                   trade_id=pos.get("trade_id") or coid, at=time.time(), cancel_at=time.time(), owe=0)
    _rest_save(d)
    _event(False, f"{tk} entry filled {got} of {want} — cancel sent for the rest; WATCHING that order until the broker "
                  f"confirms it is done (a late fill gets added to the hold, or sold if you have closed)")


def _rest_sell(eng, tk, r, n, px):
    """make a hold for n late-filled contracts and sell them by the chase."""
    holds = load_positions(eng)
    t, exp, right, strike = _parse_occ(r["option_id"])
    holds[tk] = dict(ticker=tk, option_id=r["option_id"], qty=int(n), limit=None, entry=round(px, 2) if px else None,
                     coid=None, opened=int(time.time()), dry=False, trade_id=f"{r['trade_id']}-late",
                     strike=strike, expiry=exp, right=right, note="late fill of a partly filled entry")
    save_positions(eng)
    _log_manual("open", holds[tk], _context(eng, tk), source="late_fill")
    flatten(eng, tk, "LATE FILL of a partly filled entry (you had closed)", EXIT_CHASE)
    _event(False, f"{tk} {n}x {r['option_id']} filled LATE after you closed — SELLING it now (chase)")


def _check_rest(eng):
    d = _rest_load()
    if not d:
        return
    changed = False
    for coid, r in list(d.items()):
        tk = r["tk"]
        holds = load_positions(eng)
        cur = holds.get(tk)
        if r.get("owe"):                             # late contracts waiting for an exit in flight to finish
            if not cur or cur.get("option_id") != r["option_id"]:
                if cur:
                    _event(False, f"{tk} {r['owe']}x {r['option_id']} filled late, but you now hold {cur.get('option_id')} "
                                  f"— CLOSE THE {r['option_id']} IN THE BROKER APP")
                else:
                    _rest_sell(eng, tk, r, r["owe"], r.get("px_late") or r["px0"])
                r["owe"] = 0; changed = True
            if r.get("final") and not r.get("owe"):
                d.pop(coid, None); changed = True
            continue
        if time.time() - float(r.get("polled") or 0) < REPLACE_POLL_S:
            continue                                 # one status call per order per 1.5 s (rate limits)
        r["polled"] = time.time(); changed = True
        st, fq, fpx, readable = _status(eng, coid)
        if not readable:
            continue
        extra = int(fq) - int(r["counted"])
        if extra > 0:
            px = ((fpx * fq - r["px0"] * r["counted"]) / extra) if fpx and r["px0"] else (fpx or r["px0"])
            r["counted"] = int(fq); r["px_late"] = round(px, 4); changed = True
            if cur and cur.get("option_id") == r["option_id"] and not cur.get("pending") and not cur.get("exit_coid"):
                q0 = int(cur.get("qty") or 0)
                e0 = float(cur.get("entry") or px)
                cur["qty"] = q0 + extra
                cur["entry"] = round((e0 * q0 + px * extra) / (q0 + extra), 2)
                _fit_ladder(cur)
                save_positions(eng)
                _cash_stale()
                _event(True, f"{tk} the rest of the entry filled LATE: +{extra}x @ {px:.2f} — hold is now "
                             f"{cur['qty']}x @ {cur['entry']:.2f}")
            elif cur and cur.get("option_id") == r["option_id"]:
                r["owe"] = extra                     # an exit is in flight on the old size: sell these after it
                _event(False, f"{tk} +{extra}x filled LATE while the hold is closing — will sell them once that exit is done")
            elif cur:
                _event(False, f"{tk} {extra}x {r['option_id']} filled LATE, but you now hold {cur.get('option_id')} "
                              f"— CLOSE THE {r['option_id']} IN THE BROKER APP")
            else:
                _rest_sell(eng, tk, r, extra, px)
        if st in ("FILLED", "CANCELLED", "FAILED"):
            if r.get("owe"):
                r["final"] = True                     # keep it until the owed contracts are sold
            else:
                d.pop(coid, None)
            changed = True
        elif time.time() - float(r.get("at") or 0) > REST_GIVE_UP_S:
            _event(False, f"{tk} entry order {coid[:8]} still {st} after {REST_GIVE_UP_S // 60:.0f} min — stopped watching; "
                          f"CHECK THE BROKER for a working order")
            d.pop(coid, None); changed = True
        elif time.time() - float(r.get("cancel_at") or 0) > REST_RECANCEL_S:
            try:
                eng.webull.cancel_option_order(coid)       # the first cancel can be refused mid-fill
            except Exception as e:                         # noqa: BLE001
                print(f"  ⚠️ re-cancel rest {tk}: {type(e).__name__}: {e}")
            r["cancel_at"] = time.time(); changed = True
    if changed:
        _rest_save(d)


# ---- shadow tracking of manual exits (operator, 2026-10-16) ---------------
# "Do I take profits too fast?" The bot's own trigger paths say holding pays
# on average, but those are FLOW-TRIGGER entries; the operator's are chart
# entries. So once a manual position is closed (in full or in part), the bot
# keeps recording that contract's bid/ask once a minute until 15:55 -- what
# holding would have been worth -- in SHADOW_LOG. check_manual_shadow.py
# turns it into "exit vs held +15 / +30 / +60 min / to the close".
# The contract stays subscribed while it is shadowed (bot_runner rebalance
# keeps shadow_oids() with the held set). Observation only: nothing here
# places, changes or blocks an order.
SHADOW_WATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live",
                            "manual_shadow_watch.json")
SHADOW_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "manual_shadow.jsonl")
SHADOW_END_MOD = 15 * 60 + 55


def _shadow_start(pos):
    try:
        today = _et_today()
        w = {k: v for k, v in (_read(SHADOW_WATCH) or {}).items() if v.get("date") == today}
        oid = pos.get("option_id")
        if oid and oid not in w:
            w[oid] = dict(date=today, tk=pos.get("ticker"), trade_id=pos.get("trade_id"),
                          entry=pos.get("entry"), started=int(time.time()), last_mod=None)
            _write_atomic(SHADOW_WATCH, w)
    except Exception as e:                      # noqa: BLE001 -- never break an exit
        print(f"  ⚠️ shadow start failed: {type(e).__name__}: {e}")


def shadow_oids():
    """Contracts being shadowed today -- bot_runner keeps them subscribed."""
    today = _et_today()
    return {k for k, v in (_read(SHADOW_WATCH) or {}).items() if v.get("date") == today}


def _shadow_tick(eng, now_mod=None):
    w = _read(SHADOW_WATCH)
    if not w:
        return
    today = _et_today()
    m = _now_mod() if now_mod is None else now_mod
    changed, rows = False, []
    for oid, sh in list(w.items()):
        if sh.get("date") != today or m > min(SHADOW_END_MOD, _eod_mod()):
            w.pop(oid)                          # done for the day: release the subscription
            changed = True
            continue
        if sh.get("last_mod") == m:
            continue
        b, a, age = _quote(eng, oid)
        if b is None and a is None:
            continue
        rows.append(dict(date=today, ts=int(time.time()), mod=m, oid=oid, tk=sh.get("tk"),
                         trade_id=sh.get("trade_id"), bid=b, ask=a,
                         age=round(age, 1) if age is not None else None))
        sh["last_mod"] = m
        changed = True
    if rows:
        try:
            with open(SHADOW_LOG, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
        except OSError as e:
            print(f"  ⚠️ shadow log write failed: {type(e).__name__}: {e}")
    if changed:
        try:
            _write_atomic(SHADOW_WATCH, w)
        except OSError:
            pass


_EXIT_KEYS = ("exit_coid", "exit_at", "exit_px", "exit_mode", "exit_reason",
              "exit_qty", "exit_booked", "replacing", "cancel_at", "blind")
# per-CLOSE counters that must outlive each re-price (popped when the close ends or a new one starts)
_CHASE_KEYS = ("chase_n", "bk_resend")    # bk_resend: only to clear holds saved before 11-26


def _base_reason(reason):
    """'viewer close CHASE 2' / '... RE-SENT' / '... ESCALATED' -> 'viewer close'."""
    import re
    return re.sub(r"( (ESCALATED|RE-SENT|CHASE \d+))+$", "", str(reason or "EXIT")).strip() or "EXIT"


def _book_exit(eng, tk, pos, fq, fpx, st):
    """Book the exit fills since the last read: one ledger close row for the
    increment, the hold shrunk by it. `fq` is the order's CUMULATIVE filled
    quantity."""
    booked = int(round(float(pos.get("exit_booked") or 0)))
    inc = int(round(float(fq))) - booked
    if inc <= 0:
        return
    _cash_stale()
    fill = fpx or float(pos.get("exit_px") or 0)
    entry = float(pos.get("entry") or 0)
    held_before = int(pos.get("qty") or 0)
    inc = min(inc, held_before) if held_before else inc
    left = max(0, held_before - inc)
    roe = ((fill - entry) / entry * 100) if entry > 0 else None
    _event(True, f"{tk} exit FILLED {inc}x @ {fill:.2f}"
                 + (f" ({roe:+.0f}% on {entry:.2f})" if roe is not None else "")
                 + (f" — {left} still held" if left else ""))
    held_s = int(time.time()) - int(pos.get("filled_at") or pos.get("opened") or 0)
    _log_manual("close", pos, _context(eng, tk), qty=inc,
                exit=round(fill, 2), exit_limit=pos.get("exit_px"),
                exit_mode=pos.get("exit_mode"), exit_reason=pos.get("exit_reason"),
                roe_pct=round(roe, 2) if roe is not None else None,
                pnl=(round((fill - entry) * inc * 100, 2) if entry > 0 else None),
                held_s=held_s if held_s > 0 else None,
                partial=(st != "FILLED"), remaining=left)
    pos["qty"] = left
    pos["exit_booked"] = booked + inc
    if left:
        _consume_ladder(pos, inc)               # sold contracts come off the nearest tier
        if pos.get("be_after_tp") and str(pos.get("exit_reason") or "").startswith("UNDERLYING TP"):
            _sl_to_entry(eng, tk, pos)
    save_positions(eng)
    _shadow_start(pos)                          # keep watching what holding would have paid


def _check_exits(eng):
    """Follow up in-flight manual exits. Pops ONLY on a confirmed fill.

    Manual holds have no bracket loop behind them -- this is the entire
    follow-up machinery, so it has to do the three things _manage_exit_order
    does for the bot: confirm, re-arm on a cancel, and escalate on a stall.
    """
    for tk, pos in list((getattr(eng, "manual_holds", None) or {}).items()):
        coid = pos.get("exit_coid")
        if not coid:
            # a rejected exit waiting to be re-sent (see flatten)
            r = pos.get("exit_retry")
            if r and time.time() - float(r.get("at") or 0) >= EXIT_RETRY_S:
                flatten(eng, tk, r.get("reason") or "EXIT", r.get("mode") or EXIT_911,
                        qty=r.get("qty"))
            continue
        if not _poll_due(pos, "last_exit_poll"):
            continue
        st, fq, fpx, readable = _status(eng, coid)
        if not readable:
            # 🚨 BLIND IS NOT "STILL WORKING". This is the 2026-09-23 failure:
            # a 429 returned status=None, the old code fell through to "keep
            # waiting", and it warned every 20s about an order for a position
            # that had already been closed by a broker-side bracket. After a
            # few blind checks, stop guessing and ask the ACCOUNT instead.
            pos["blind"] = int(pos.get("blind") or 0) + 1
            pos["exit_at"] = time.time()        # do not time out while blind
            if pos["blind"] >= BLIND_BEFORE_VERIFY:
                gone = _position_gone(eng, pos["option_id"])
                if gone is True:
                    _event(True, f"{tk} position no longer exists at the "
                                 f"broker (closed by hand or by your own "
                                 f"bracket) — releasing the stale hold")
                    load_positions(eng).pop(tk, None)
                    save_positions(eng)
                    continue
                if pos["blind"] == BLIND_BEFORE_VERIFY and gone is False:
                    # 🚨 STILL HELD, EXIT UNREADABLE -> ASSUME NO EXIT IS
                    # WORKING AND SEND ONE. This used to warn once and poll
                    # the same unreadable coid forever (2026-09-28: 4 minutes
                    # of "Order not present" on an order that was never
                    # accepted). Re-sending is safe: if the old SELL does
                    # exist, the broker refuses a second one for the same
                    # quantity, and the retry cap turns that into an alert.
                    _event(False, f"{tk} exit status unreadable "
                                  f"{pos['blind']}x and the position still "
                                  f"shows — re-sending the close at 911")
                    pos.pop("exit_coid", None)
                    pos.pop("blind", None)
                    pos.pop("replacing", None)
                    save_positions(eng)
                    flatten(eng, tk, f"{pos.get('exit_reason', 'EXIT')} RESENT", EXIT_911)
                    continue
                if pos["blind"] == BLIND_BEFORE_VERIFY:
                    _event(False, f"{tk} exit status unreadable "
                                  f"{pos['blind']}x and the position could "
                                  f"not be checked — state UNKNOWN, CHECK THE BROKER")
            save_positions(eng)
            continue
        pos.pop("blind", None)
        # 🚨 FILLS ARE BOOKED AS THEY ARRIVE (2026-10-14, with scale-outs).
        # Before this, a PARTIAL fill was treated as the whole exit: the hold
        # was popped and any contracts the broker had NOT sold dropped out of
        # tracking -- no TP/SL, no 15:55 sweep. Now every status read books the
        # increment since the last one (one ledger row each) and shrinks the
        # hold; the hold goes only when nothing is left.
        want = int(pos.get("exit_qty") or pos.get("qty") or 0)
        if st == "FILLED" and not fq:
            fq = float(want)                    # broker omitted the count
        if fq > float(pos.get("exit_booked") or 0):
            _book_exit(eng, tk, pos, fq, fpx, st)
        if st == "FILLED" or (want and fq >= want):
            intent = pos.get("swap")
            left = int(pos.get("qty") or 0)
            if left <= 0:
                load_positions(eng).pop(tk, None)
                save_positions(eng)
                if intent:
                    # the hold is gone, so the ticker is free: the swap's entry leg
                    _swap_enter(eng, tk, intent)
            else:
                for k in _EXIT_KEYS + ("swap",) + _CHASE_KEYS:
                    pos.pop(k, None)
                save_positions(eng)
                if intent:
                    _event(False, f"{tk} swap: only part of the position closed — "
                                  f"re-entry NOT sent; {left} still held")
            continue
        if st in ("CANCELLED", "FAILED") and pos.get("replacing"):
            # our own escalation cancel is CONFIRMED -- only now is the
            # contract free to sell again (see EXIT_REPLACE_WAIT_S). Re-send
            # only what this exit still owes: the requested size less what
            # already filled (the hold has been shrunk by those fills).
            mode = pos.pop("replacing")
            rest = max(0, want - int(round(float(pos.get("exit_booked") or 0))))
            reason = pos.get("exit_reason", "EXIT")
            for k in _EXIT_KEYS:
                pos.pop(k, None)
            save_positions(eng)
            if rest > 0 and int(pos.get("qty") or 0) > 0:
                flatten(eng, tk, f"{_base_reason(reason)} CHASE {int(pos.get('chase_n') or 1)}", mode,
                        qty=min(rest, int(pos["qty"])))
            continue
        if st in ("CANCELLED", "FAILED"):
            # AN EXIT WE DID NOT CANCEL ENDED UNFILLED -- a cancel in the Webull
            # app (the user, 2026-11-26: the 11-24/25 stalls were cancelled by
            # hand) or a broker kill. The hold is restored and NOT re-sent: a
            # cancel made on purpose must not be fought. From 11-24 to 11-26 it
            # was re-sold at the live bid up to 3 times (BROKER_RESEND_MAX).
            for k in _EXIT_KEYS + _CHASE_KEYS:
                pos.pop(k, None)
            held = int(pos.get("qty") or 0)
            save_positions(eng)
            _event(False, f"{tk} exit {st} (cancelled in the Webull app, or by the broker) — hold RESTORED, "
                          f"{held} still open, NOT re-sent: close it again if you meant to")
            continue
        if pos.get("replacing"):
            # cancel sent, not yet confirmed: never place over it. Nudge the
            # cancel again if the broker is slow to acknowledge it.
            if time.time() - float(pos.get("cancel_at") or 0) > EXIT_REPLACE_WAIT_S:
                try:
                    eng.webull.cancel_option_order(coid)
                except Exception as e:              # noqa: BLE001
                    print(f"  ⚠️ re-cancel exit {tk}: {type(e).__name__}: {e}")
                pos["cancel_at"] = time.time()
                save_positions(eng)
                _event(False, f"{tk} exit cancel not yet confirmed — cancel re-sent")
            continue
        if time.time() - float(pos.get("exit_at") or 0) > EXIT_CHASE_S:
            n = int(pos.get("chase_n") or 0) + 1
            # Before a third round: is the position even there? On 2026-09-23 a
            # 911 could never fill because the user's own bracket had already
            # closed the position, and the loop warned six times about nothing.
            if n >= 3 and _position_gone(eng, pos["option_id"]) is True:
                _event(True, f"{tk} exit could not fill because the position is already "
                             f"GONE at the broker — releasing the stale hold")
                load_positions(eng).pop(tk, None)
                save_positions(eng)
                continue
            # 🚨 CANCEL REGARDLESS OF DRY_RUN. This used to be `if not DRY_RUN`,
            # so for a REAL hold under a paper bot the stalled order was never
            # cancelled here -- only by flatten's cancel_resting a moment
            # before the new SELL, which is the race described above. A real
            # position's exit is real (see flatten). Then WAIT: the re-price
            # goes out from the CANCELLED branch once the cancel is confirmed.
            try:
                eng.webull.cancel_option_order(coid)
            except Exception as e:                  # noqa: BLE001
                print(f"  ⚠️ cancel exit {tk}: {type(e).__name__}: {e}")
            pos["replacing"] = EXIT_911 if pos.get("exit_mode") == EXIT_911 else EXIT_CHASE
            pos["chase_n"] = n
            pos["cancel_at"] = time.time()
            save_positions(eng)
            _event(False, f"{tk} exit unfilled {EXIT_CHASE_S:.0f}s at {float(pos.get('exit_px') or 0):.2f} — "
                          f"cancelling; re-selling at the live bid once the cancel is confirmed (round {n})"
                          + (" — CHECK THE BROKER" if n >= CHASE_WARN_ROUNDS else ""))


def bid_chase(eng, tk):
    """BID CHASE, the viewer's X + B (user, 2026-11-24: "my exit got stale fast"). Sell at the bid NOW:
      an exit working     -> cancel it this instant and re-sell at the live bid once the cancel is confirmed
                             (the same cancel -> confirmed -> place as a stall, without waiting EXIT_CHASE_S)
      a re-price in flight-> nothing to add; it is already on its way
      no exit working     -> a fresh marketable close (exactly the Close button)
      an entry pending    -> flatten cancels the entry, as Close does
    One replace round trip is ~3s (the broker's cancel confirmation); by hand in the app it is a cancel, a new
    order and a price to type."""
    pos = load_positions(eng).get(tk)
    if not pos:
        return False, f"no manual hold on {tk} to chase"
    if pos.get("replacing"):
        return True, f"{tk} exit is already being re-priced — it goes out at the live bid once the cancel is confirmed"
    coid = pos.get("exit_coid")
    if coid and not pos.get("pending"):
        try:
            eng.webull.cancel_option_order(coid)
        except Exception as e:                      # noqa: BLE001
            return False, f"{tk} bid chase: cancel FAILED ({type(e).__name__}) — the old exit is still working"
        n = int(pos.get("chase_n") or 0) + 1
        pos["replacing"] = EXIT_911 if pos.get("exit_mode") == EXIT_911 else EXIT_CHASE
        pos["chase_n"] = n
        pos["cancel_at"] = time.time()
        pos["last_exit_poll"] = 0                   # check the cancel on the very next pass
        save_positions(eng)
        _event(False, f"{tk} BID CHASE — cancelling the exit at {float(pos.get('exit_px') or 0):.2f}; "
                      f"re-selling at the live bid once the cancel is confirmed (round {n})")
        return True, f"{tk} bid chase: cancelling, re-selling at the live bid"
    if not coid:
        for k in _CHASE_KEYS:
            pos.pop(k, None)
    ok = flatten(eng, tk, "viewer bid chase", EXIT_MARKETABLE)
    return ok, (f"{tk} bid chase: close sent at the bid" if ok else f"{tk} bid chase FAILED — position still open")


def panic(eng, reason="911"):
    """Emergency flatten: EVERY manual hold, and every bot position if it is REAL.

    A paper position stays with the bot (operator, 2026-11-05): there is nothing
    at the broker to flatten, and a 911 exit would land in the measured record.

    Manual holds go out at the 911 price (bid - max($0.10, 20%) since
    2026-11-24; half the bid before, which Webull cancelled 17 times in 26) and
    are chased by _check_exits like any exit. Bot positions go through
    bot_runner._fire_exit instead -- that path keeps the ledger, the allocator
    release and active_snipes consistent, and hands the order to
    _manage_exit_order, which cancels and re-prices if it stalls.

    A position already mid-exit is LEFT ALONE. Firing a second SELL on top of
    an in-flight one is how you end up short a contract you never owned.
    """
    done, skipped = [], []
    for tk in list((getattr(eng, "manual_holds", None) or {})):
        if flatten(eng, tk, reason, EXIT_911):
            done.append(f"manual {tk}")
        else:
            skipped.append(f"manual {tk} (send failed)")
    # extras cannot be sold while their ticker's slot is busy; poll() promotes
    # and sells each in turn (see manual_panic_oids there)
    ex = extra_oids(eng)
    if ex:
        eng.manual_panic_oids = set(ex)
        done.append(f"{len(ex)} more manual contract(s) queued, sold one at a "
                    f"time as each slot frees")

    from config import DRY_RUN
    for tk, snipe in ([] if DRY_RUN else list((getattr(eng, "active_snipes", None) or {}).items())):
        if snipe.get("exiting"):
            skipped.append(f"bot {tk} (exit already in flight)")
            continue
        bid, ask, _age = _quote(eng, snipe.get("option_id"))
        if not bid or not ask:
            skipped.append(f"bot {tk} (no live quote — CHECK IT MANUALLY)")
            continue
        try:
            eng._fire_exit(tk, snipe, float(bid), float(ask), False,
                           f"{reason} FLATTEN")
            done.append(f"bot {tk}")
        except Exception as e:                  # noqa: BLE001 -- deliberate
            skipped.append(f"bot {tk} ({type(e).__name__}: {e})")

    _event(not skipped,
           f"🚨 911 FLATTEN — closed: {', '.join(done) or 'nothing open'}"
           + (f" | NOT CLOSED: {', '.join(skipped)}" if skipped else ""))
    return dict(closed=done, skipped=skipped)


def poll(eng, now_mod=None):
    """Called once per bot_runner loop pass. Never raises."""
    try:
        load_positions(eng)
        # ENTRIES, THEN EXITS, THEN THE EOD SWEEP. A pending entry that just
        # filled must become a hold BEFORE the sweep looks at what is held, or
        # a position filled at 15:54:59 is invisible to the 15:55 flatten and
        # sits over the weekend. Confirming exits before the sweep likewise
        # stops it re-firing on something already sold.
        _check_entries(eng)
        try:
            _check_rest(eng)                    # the rest of partly filled entries (late fills)
        except Exception as e:                  # noqa: BLE001 -- deliberate
            print(f"  ⚠️ rest check: {type(e).__name__}: {e}")
        _check_exits(eng)
        try:
            _pull_activities(eng)               # the account's cash ledger (transfers, app trades), every 5 min
        except Exception as e:                  # noqa: BLE001 -- deliberate
            print(f"  ⚠️ activities: {type(e).__name__}: {e}")
        try:
            _check_hard_stop(eng)               # before triggers, so a staged entry cannot fire past the day limit
        except Exception as e:                  # noqa: BLE001 -- deliberate
            print(f"  ⚠️ hard stop check: {type(e).__name__}: {e}")
        _check_levels(eng)
        _check_triggers(eng, now_mod)
        _shadow_tick(eng, now_mod)
        # a freed ticker slot takes its next contract BEFORE the sweep looks
        _promote_extras(eng)
        # 911 reaches extras one at a time: each is promoted once the contract
        # ahead of it has sold, then goes out at the 911 price like the rest
        pend = getattr(eng, "manual_panic_oids", None)
        if pend:
            for tk, pos in list((getattr(eng, "manual_holds", None) or {}).items()):
                if (pos.get("option_id") in pend and not _exit_cooling(pos)
                        and not pos.get("exit_retry") and flatten(eng, tk, "911", EXIT_911)):
                    pend.discard(pos["option_id"])   # a failed send retries next pass
        # EOD FLATTEN -- it must run even if a request is malformed, and even
        # after entries have closed for the day. It goes out MARKETABLE and
        # `_check_exits` escalates to 911 pricing if it has not filled in 20s,
        # so the good price is tried first without risking the position.
        # 🚨 ONLY ON A TRADING DAY. The loop runs all weekend; on Sun 2026-11-01
        # the sweep fired at 15:55, Webull refused the orders (non-trading
        # hours), and the retry's failed position read released a real hold.
        # 🚨 AND ONLY WHILE A SELL CAN FILL. There was no upper bound, so a restart
        # at 18:02 on 2026-11-05 adopted a position and swept it until midnight.
        # Rejected rounds wait out the retry and the cooldown instead of re-firing
        # every pass. Past the window it stays open and is said once.
        if (now_mod is not None and now_mod >= _eod_mod()
                and _is_trading_day_et()):
            if now_mod >= _sweep_end_mod():
                _eod_missed(eng)
            else:
                _eod_rotate(eng)
                for tk, pos in list((getattr(eng, "manual_holds", {}) or {}).items()):
                    if _overnight(pos):
                        continue        # marked from the viewer, for today only
                    if pos.get("exit_retry") or _exit_cooling(pos):
                        continue
                    flatten(eng, tk, f"EOD {_hhmm(_eod_mod())}", EXIT_MARKETABLE)
        if not os.path.isdir(DIR):
            return
        for fn in sorted(os.listdir(DIR)):
            if not fn.endswith(".json") or fn.endswith(".result.json"):
                continue
            p = os.path.join(DIR, fn)
            req = _read(p)
            if req is None:
                try:
                    os.unlink(p)
                except OSError:
                    pass
                continue
            stale = _stale_entry(req, p)
            if stale is not None:
                _result(p, False, f"{str(req.get('ticker', '')).upper()} {req.get('action') or 'buy'} "
                                  f"NOT sent: it waited {stale:.0f}s while the bot was busy. Check the "
                                  f"price and send it again")
                continue
            _execute(eng, req, p, now_mod)
    except Exception as e:                      # noqa: BLE001 -- deliberate
        try:
            print(f"  ⚠️ manual_orders.poll: {type(e).__name__}: {e}")
        except Exception:
            pass


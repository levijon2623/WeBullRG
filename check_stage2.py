"""
check_stage2.py -- PRE-REGISTRATION (locked 2026-11-28, before any outcome below is computed): direction persistence,
opening-range pokes and pre-market levels in the morning stages (user, 2026-11-28: "lock the pre-registration as
drafted, anyway we can tie in overnight levels though?").

CONTEXT. explore_stage2.py: the opening's excess movement fades on a CLOCK-TIME curve (realized vs the ATM 0DTE's flat
rate ~1.8x SPY at 09:30 -> 1.0 by ~11:15; QQQ / IWM later); no per-day "Shootout end" marks a regime boundary
(explore_shootout_redef: confirmation FAIL). So every anchor here is CLOCK TIME. Already tested elsewhere and not
re-asked: plain ORB breakouts (drift only), volume-profile levels, gamma magnets, the overnight-extreme REVISIT
(check_overnight, 11-25).

DATA. lake/silver/ext-1m: SPY / QQQ / IWM 1-minute candles, RTH ('r') and pre-market ('pr'), 2023-11 .. ; prior close =
the prior session's 15:59 RTH close. Dealer gamma = spot-exposures-1m gamma_per_one_percent_move_oi at 09:50 (sign).
SAMPLES. DISCOVERY = odd calendar months, run first, may be read freely; HOLDOUT = even calendar months, scored ONCE
after the discovery read, no change in between except documented deviations written into this header BEFORE the
holdout. Sessions: full trading days only (no half days), ticker needs >= 380 RTH minutes and a pre-market range.
Inference: day-block bootstrap 95% intervals (2,000); nulls must centre on 0 (checked and printed); Benjamini-Hochberg
across all primary tests below (H4a, H4b, H5a, H5b, H5c, H6 x 3 tickers = 18) at q 0.10 on the holdout.

H4  DIRECTION PERSISTENCE (per ticker)
  H4a  stage-2 drift: Spearman IC of r(10:00 -> 11:15) vs r(11:15 -> 15:59) > 0.
  H4b  Gao-Han-Li-Zhou (2018) "market intraday momentum": IC of r(prior close -> 10:00) vs r(15:30 -> 15:59) > 0.
  (r = log return of 1-minute closes at those minutes; 15:59 = the RTH close.)
  NULL: the same IC on random walks -- each session's own 1-minute RTH returns SHUFFLED in time (keeps the day's
  volatility and fat tails, removes order), 200 shuffles per session -> null IC distribution; must centre on 0.
  PASS: discovery IC > 0 AND holdout IC > 0 with the 95% interval above 0 AND BH q < 0.10.

H5  OPENING-RANGE POKES (per ticker). OR = the high / low of the 1-minute CLOSES 09:30 - 09:44.
  EVENT: the first 1-minute close strictly beyond the OR between 09:50 and 10:15 (one event per session at most; side
  = up / down). FAIL = a 1-minute close back inside the OR within the next 10 minutes.
  H5a  FAIL rate exceeds the random-walk null: for each event session, the session's 09:30 - 10:30 1-minute returns
       shuffled (200x) rebuild a path from the 09:30 close; the null FAIL rate = mean over shuffles of (event and fail) /
       (event), pooled. Statistic = actual FAIL rate - null FAIL rate > 0.
  H5b  FAIL rate in POSITIVE dealer gamma (sign at 09:50) minus FAIL rate in negative > 0.
  H5c  PRE-MARKET SWEEP (added for the overnight levels): pre-market range = high / low of the 1-minute CLOSES 04:00 -
       09:29 (closes, not highs / lows: the first pre-market prints are wild). An up-poke SWEEPS when its event close is
       above the pre-market high (down-poke: below the pre-market low). FAIL rate of sweeping pokes minus non-sweeping
       pokes > 0.
  Secondary (descriptive, not in BH): OR = 09:30 - 09:59 with the event window 10:05 - 10:30; fails within 5 / 20 min.
  PASS (each): discovery > 0 AND holdout > 0 with the 95% interval above 0 AND BH q < 0.10.

H6  PRE-MARKET LEVELS IN STAGE 2 (per ticker). Levels = the pre-market high and low (closes, as H5c).
  At 10:00 note which side of each level the price is on. EVENT = the first 1-minute close on the OTHER side of a level
  between 10:00 and 11:15 (each level at most once per session). REJECT = a close back on the original side within 10
  minutes. Statistic = REJECT rate minus the random-walk null's (same shuffle construction, 10:00 - 11:30 returns,
  same levels, same rules), pooled over both levels > 0.
  PASS: discovery > 0 AND holdout > 0 with the 95% interval above 0 AND BH q < 0.10.

What a PASS would mean: a measurable tendency, display / forward-paper only -- no live rule changes from this file.
ES overnight (futures-overnight-1m) is NOT used: ~4 months only; a futures version can be registered when it has a year.

    python check_stage2.py --discovery      (odd months; may be read and discussed)
    python check_stage2.py --holdout        (even months; ONCE)
"""
raise SystemExit("pre-registration text only (locked 2026-11-28); the scoring code is written next, to this text")

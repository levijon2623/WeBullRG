"""
check_index_flow_screen.py -- INDEX 0DTE FLOW AT THRU BREACHES: an IC screen beyond everything already tested (user,
2026-11-28: "Are we able to perform the same screen, with everything already tested as controls, with the SPXW?" ->
"Yes on both [SPXW for all three tickers; NDX / RUT for QQQ / IWM] ... Write and lock").
PRE-REGISTERED 2026-11-28, committed before any input below was computed for any event.

QUESTION. THRUSTRIKE's screen (check_breach_ic, 28 inputs -> breach_model_frozen.json) used each ticker's OWN 0DTE
chain; index 0DTE flow (SPXW / NDXP / RUTW) was never an input. explore_sp_alignment (11-28, descriptive) found SPX 0DTE
flow tracks SPY's price more closely than SPY's 0DTE flow (same side 90% vs 86% of minutes) and breaks with price less
often. Does index 0DTE flow at a confirmed breach say anything about how it turns out, on its own and BEYOND the frozen
score and all 28 inputs already screened? A screen only: a pass earns a frozen forward read, never a deployment.

EVENTS (unchanged, nothing re-detected): _breach_cache/events -- confirmed $1-strike breaches, SPY / QQQ / IWM,
t_in 09:45-15:30 (seconds after ET midnight), side +1 up / -1 down, with the 28 inputs already stored.
  TARGET Y (as registered in check_breach_ic): +1 next strike before falling back through K by $0.10, -1 the reverse,
  0 neither in 15 min.
  SAMPLE every session in the event cache that also has the index family's 0DTE in lake/silver/option-contracts-1m:
  2024-08-20 .. 2026-11-13 (552 cached sessions; days without the option lake drop out). HALVES = the first / second
  half of the sessions in date order.
  STATUS: these sessions were check_breach_ic's discovery + holdout + fresh and the futures screen's sample; their
  outcomes and the 28 inputs are known. No index-flow input has ever been computed on them -- the index side is clean.
  Nothing already frozen is refit.

INPUTS (minute bars only when CLOSED: minute m usable iff (m + 1) x 60 <= t_in; the last closed minute mk =
floor(t_in / 60) - 1; "signed" = x side, so + means "with the breach"; 0DTE = expiry == the session date)
  delta flow D(m)   = sum over the family's 0DTE contracts of (ask_volume - bid_volume) x delta_close x 100
  premium flow P(m) = sum over 0DTE calls of (ask_volume - bid_volume) x price x 100 minus the same over puts
                      (price = the bar's vwap, its close when vwap is missing)
  MARKET-WIDE (SPXW, every event):
    x_sd5     signed sum of SPXW D over the last 5 closed minutes
    x_sd15    the same over 15 minutes
    x_sprem15 signed sum of SPXW P over the last 15 closed minutes
    x_agree5  +1 if x_sd5 > 0 and the stored f_delta5 > 0 (both with the breach), -1 if both < 0, else 0
  STRIKE-EQUIVALENT (SPY events only):
    x_sk5     signed sum over the last 5 closed minutes of SPXW (ask - bid volume) x delta x 100 at K* (call and put),
              K* = K x (SPXW underlying_close / SPY close at minute mk), rounded to the nearest 5
  OWN INDEX (QQQ -> NDXP, IWM -> RUTW; QQQ + IWM events only -- SPY's own index is SPXW, covered above):
    i_sd5, i_sd15, i_sprem15, i_agree5   the same definitions on the own-index family (i_agree5 with f_delta5)
  9 tests: x_sd5, x_sd15, x_sprem15, x_agree5 (all events); x_sk5 (SPY); i_sd5, i_sd15, i_sprem15, i_agree5 (QQQ+IWM).
  An input that cannot be computed for an event (no 0DTE bars in the window) leaves that event out of that test.

STATISTICS (pooled across the tickers in each test)
  S1 IC       Spearman(input, Y). p from a day-block bootstrap (2,000 resamples of sessions, two-sided).
  S2 BEYOND   partial Spearman(input, Y | CONTROLS), CONTROLS = the frozen breach score (check_breach_forward.score)
              AND all 28 stored inputs: ranks of input, Y and each control (missing control values at the median
              rank), input and Y each residualised on the controls by least squares, correlation of the residuals.
              Ranks are taken once on the test's sample; the bootstrap resamples sessions. 95% CI reported.
  S3 HALVES   the S1 sign in each half.
  Also reported, not scored: Spearman(input, frozen score), the within-day IC (input and Y minus their session means),
  Y by input quintile.
MACHINERY (before the verdict; a failure stops the run):
  M1 a planted input (Y + noise, IC ~0.10) must reach IC >= 0.05 with bootstrap p < 0.01 on all events;
  M2 the same planted input shuffled across ALL events must give |IC| < 0.03 (the 11-19 lesson: never within session);
  M3 knowability: the latest minute any input reads satisfies (m + 1) x 60 <= t_in for every event;
  M4 delta signs: in every family, the median delta_close of 0DTE calls > 0 and of puts < 0 on >= 99% of sessions;
  M5 the controls work: a planted input equal to the frozen score + small noise must give |partial| < 0.03.
PASS (per test): S1 BH q < 0.10 across the 9 AND S2 95% CI excludes 0 with the same sign as S1 AND the same sign in
  both halves. Power: ~27,000 events over ~550 day-blocks -- an IC near 0.03 is detectable; a miss means "not there".
WHAT A PASS BUYS: the passing input(s) frozen (definition, sign) for a forward read on new sessions (lake refreshes after
  2026-11-13) at 60 and 125 sessions. Nothing on the viewer or the bot.

Usage:  python check_index_flow_screen.py --build   (inputs per event -> _idxscreen_cache/inputs.json; no target read)
        python check_index_flow_screen.py --score   (once: writes _idxscreen_cache/RESULT.txt, refuses to run again)
"""
raise SystemExit("pre-registration text only (locked 2026-11-28); the code is written next, to this text")

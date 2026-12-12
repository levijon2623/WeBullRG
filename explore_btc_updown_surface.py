"""
explore_btc_updown_surface.py -- the BTC Up/Down contract as a DIGITAL option: probability vs how far BTC is past the start price
vs time left (user, 2026-12-11: "a 5MTE ATM call -- does it have measurable intrinsic value, as it goes further ITM: BTC distance
past the target vs probability vs time left"). ODD months, same windows + Coinbase minutes as explore_btc_updown_vol.py.
LOCAL ONLY (Polymarket).

At each interior minute mark: distance = ln(S_T / S0) in bp (S0 = open of the window's first minute, S_T = close of the minute
ending at T); sigma = prior-hour 1-min close-to-close vol; z = distance / (sigma sqrt(seconds left)); market p = Up price.
T1 median market probability of Up by distance (bp) x minutes left.
T2 the same by z (distance in units of remaining volatility) vs the model Phi(z) and vs how often Up actually won.
T3 TIME VALUE of the in-the-money side (1 - its price) by distance x minutes left.

RESULT (2026-12-11, odd months; 5m 2,985 / 15m 14,787 minute marks; _btc_updown_surface_odd.txt):
  T1 e.g. 5m +6..+12 bp: 77c with 4 min left -> 99c with 1 min left; +2..+6 bp 66 -> 89c; -2..+2 bp ~50c at every time.
  T2 the market sits on Phi(z) (z = distance / remaining vol) through the body; in the tails it keeps a few cents the normal
     model would not (5m z<-2 market 3.0c vs model 0.6c vs actual 2.1c; z>+2 96.8 / 99.5 / 100.0 n 162; 15m 2.0/0.5/2.3 and
     98.3/99.5/99.1) -- fat tails / TWAP. Lead (not tested): buying the deep-ITM side late on 5m earned ~+0.9..+3.2c/share
     on these marks (15m ~-0.3..+0.8c); a loss costs ~97c -> needs the even months before anything.
  T3 time value of the in-the-money side collapses into the end, faster the deeper ITM (5m 6-12 bp: 25c -> 17 -> 9 -> 2c).

    python -X utf8 explore_btc_updown_surface.py
"""
import numpy as np, pandas as pd, polars as pl
from scipy.special import ndtr
import explore_btc_updown_vol as V


def rows(kind, L, btc):
    M, P = V.load(kind)
    close = btc.set_index("t")["close"]; opn = btc.set_index("t")["open"]
    out = []
    for slug, g in P.items():
        st = M[slug]["start"]
        if st not in opn.index:
            continue
        S0 = opn.loc[st]
        h = close.loc[st - 3600: st - 60]
        if len(h) < 45:
            continue
        sig = np.diff(np.log(h.to_numpy())).std() / np.sqrt(60)
        up = float(M[slug]["winner"] == "Up")
        for j in range(1, L // 60):
            T = j * 60; key = st + T - 60
            if key not in close.index or not g[T] == g[T]:
                continue
            x = np.log(close.loc[key] / S0); tau = L - T
            out.append(dict(left=tau // 60, bp=x * 1e4, z=x / (sig * np.sqrt(tau)), p=g[T], won=up))
    return pd.DataFrame(out)


def main():
    pd.set_option("display.width", 220)
    btc = pl.read_parquet(f"{V.C}/coinbase_btc_1m_odd.parquet").to_pandas()
    for kind, L in (("5m", 300), ("15m", 900)):
        D = rows(kind, L, btc)
        print(f"\n{'=' * 100}\n{kind}: {len(D):,} minute marks")
        bins = [-1e9, -30, -20, -12, -6, -2, 2, 6, 12, 20, 30, 1e9]
        labs = ["<-30", "-30..-20", "-20..-12", "-12..-6", "-6..-2", "-2..+2", "+2..+6", "+6..+12", "+12..+20", "+20..+30", ">+30"]
        D["dist"] = pd.cut(D.bp, bins, labels=labs)
        lefts = sorted(D.left.unique(), reverse=True)
        if kind == "15m":
            lefts = [l for l in lefts if l in (14, 10, 7, 4, 2, 1)]
        t1 = D[D.left.isin(lefts)].pivot_table(index="dist", columns="left", values="p", aggfunc="median", observed=True)[lefts]
        print("\n-- T1 median market probability of UP (cents) by BTC distance past the start (bp) x minutes left")
        print((t1 * 100).round(0).to_string())
        zb = [-1e9, -2, -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5, 2, 1e9]
        zl = ["<-2", "-2..-1.5", "-1.5..-1", "-1..-.5", "-.5..-.25", "-.25..+.25", "+.25..+.5", "+.5..+1", "+1..+1.5", "+1.5..+2", ">+2"]
        D["zb"] = pd.cut(D.z, zb, labels=zl)
        t2 = D.groupby("zb", observed=True).agg(n=("p", "size"), market=("p", "mean"), won=("won", "mean"), model=("z", lambda s: ndtr(s).mean()))
        print("\n-- T2 by z = distance / (BTC vol x sqrt(time left)): market vs model Phi(z) vs actual win rate (cents)")
        print((t2[["market", "model", "won"]] * 100).round(1).join(t2.n).to_string())
        D["itm_price"] = np.where(D.bp > 0, D.p, 1 - D.p)
        D["absd"] = pd.cut(D.bp.abs(), [2, 6, 12, 20, 30, 1e9], labels=["2-6", "6-12", "12-20", "20-30", ">30"])
        t3 = D[D.left.isin(lefts)].pivot_table(index="absd", columns="left", values="itm_price", aggfunc="median", observed=True)[lefts]
        print("\n-- T3 TIME VALUE of the in-the-money side = 100 - its price (cents), by |distance| (bp) x minutes left")
        print((100 - t3 * 100).round(0).to_string())


if __name__ == "__main__":
    main()

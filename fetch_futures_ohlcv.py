"""
fetch_futures_ohlcv.py -- ES / NQ / RTY 1-minute OHLCV, full Globex day, 2019-01-01 .. 2026-11-28, from Databento
(user, 2026-11-28: "Yes, proceed with all 3" -- quoted $30.22 = ES 10.19 + NQ 10.19 + RTY 9.84) for the session-structure
study (Asia / London / NY claims). Continuous front contract by VOLUME (ES.v.0 etc.: rolls when the next contract
trades more).

    lake/bronze/databento-ohlcv/{PROD}.dbn.zst          the purchased file, untouched
    lake/silver/futures-ohlcv-1m/{PROD}.parquet         ts_et (America/New_York), open/high/low/close, volume,
                                                        instrument_id (changes at each roll), symbol
    python fetch_futures_ohlcv.py            (re-running reuses the bronze files -- never buys twice)
"""
from __future__ import annotations

import os

import polars as pl
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(ROOT, ".env"))
BRONZE = os.path.join(ROOT, "lake", "bronze", "databento-ohlcv")
SILVER = os.path.join(ROOT, "lake", "silver", "futures-ohlcv-1m")
START, END = "2019-01-01", "2026-11-28"


def main():
    import databento as db
    os.makedirs(BRONZE, exist_ok=True)
    os.makedirs(SILVER, exist_ok=True)
    c = db.Historical(os.environ["DB_KEY"])
    for prod in ("ES", "NQ", "RTY"):
        raw = os.path.join(BRONZE, f"{prod}.dbn.zst")
        if not os.path.exists(raw):
            c.timeseries.get_range(dataset="GLBX.MDP3", symbols=[f"{prod}.v.0"], stype_in="continuous",
                                   schema="ohlcv-1m", start=START, end=END, path=raw)
        store = db.DBNStore.from_file(raw)
        df = store.to_df(map_symbols=True).reset_index()
        x = pl.from_pandas(df)
        tcol = "ts_event" if "ts_event" in x.columns else x.columns[0]
        x = (x.with_columns(ts_et=pl.col(tcol).dt.convert_time_zone("America/New_York"))
             .select("ts_et", "open", "high", "low", "close", "volume", "instrument_id", "symbol").sort("ts_et"))
        x.write_parquet(os.path.join(SILVER, f"{prod}.parquet"))
        print(f"{prod}: {x.height:,} minutes {x['ts_et'].min()} .. {x['ts_et'].max()}, "
              f"{x['instrument_id'].n_unique()} contracts, raw {os.path.getsize(raw) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

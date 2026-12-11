"""fetch_btc_1m.py -- Coinbase BTC-USD 1-minute candles around every collected BTC Up/Down window (start - 65 min .. end + 1 min)
for explore_btc_updown_vol.py (user 2026-12-11). Public endpoint, generic client name; cached + resumable.
    python -X utf8 fetch_btc_1m.py [--months odd]"""
import datetime as dt, json, os, sys, time
import requests, polars as pl
C = "_btc_updown_cache"; OUT = os.path.join(C, "coinbase_btc_1m_{m}.parquet")
H = {"User-Agent": "research-client/1.0", "Accept": "application/json"}
def main():
    months = sys.argv[sys.argv.index("--months") + 1] if "--months" in sys.argv else "odd"
    wins = []
    for kind in ("5m", "15m"):
        p = f"{C}/{kind}_{months}_markets.jsonl"
        if os.path.exists(p):
            wins += [(json.loads(l)["start"], json.loads(l).get("end")) for l in open(p) if json.loads(l).get("status") == "ok"]
    out = OUT.format(m=months)
    have = set(pl.read_parquet(out)["t"].to_list()) if os.path.exists(out) else set()
    rows, s = [], requests.Session(); s.headers.update(H)
    todo = [(a, b) for a, b in sorted(set(wins)) if a not in have and (a - 3900) not in have]
    print(f"{len(todo)} windows to fetch", flush=True)
    for i, (a, b) in enumerate(todo, 1):
        lo, hi = a - 65 * 60, b + 60
        iso = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()
        for k in range(4):
            try:
                r = s.get("https://api.exchange.coinbase.com/products/BTC-USD/candles", params={"granularity": 60, "start": iso(lo), "end": iso(hi)}, timeout=20)
                if r.status_code == 200:
                    rows += [(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])) for x in r.json()]
                    break
                time.sleep(1 + 2 * k)
            except requests.RequestException:
                time.sleep(1 + 2 * k)
        time.sleep(0.25)
        if i % 200 == 0 or i == len(todo):
            df = pl.DataFrame(rows, schema=["t", "low", "high", "open", "close", "volume"], orient="row")
            if os.path.exists(out):
                df = pl.concat([pl.read_parquet(out), df])
            df.unique("t").sort("t").write_parquet(out + ".tmp"); os.replace(out + ".tmp", out); rows = []
            print(f"  {i}/{len(todo)}", flush=True)
main()

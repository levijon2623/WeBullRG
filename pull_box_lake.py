"""
pull_box_lake.py -- copy the box's websocket collections into the PC lake (user, 2026-12-11). Idempotent: only FINISHED
day folders (date < today ET) missing here are copied; nothing on the box is changed or deleted.

    lake/bronze/uw-ws-spx-tape/date=D/   SPX / SPXW prints (uw_ws_shadow.py, from 2026-12-11)
    lake/bronze/uw-ws-greeks/date=D/     gex / strike_expiry / periscope (uw_ws_greeks.py, from 2026-11-23)
    lake/bronze/hl-btc-1m/date=D/        Hyperliquid BTC perp 1-min candles, UTC dates (hl_btc_1m.py, from 2026-12-08)

Runs from Windows Task Scheduler ("Cleanbot pull box lake", daily) or by hand:
    python pull_box_lake.py [--dry]
Log: lake/_pull_box_lake.log (git-ignored lake/).
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
BOX = os.environ.get("CLEANBOT_BOX") or open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_box.txt")).read().strip()   # user@host, kept out of the public repo
BOX_ROOT = "/root/bot_engine/Cleanbot"
KEY = os.path.join(os.path.expanduser("~"), ".ssh", "cleanbot_ed25519")
SETS = ("lake/bronze/uw-ws-spx-tape", "lake/bronze/uw-ws-greeks", "lake/bronze/hl-btc-1m")
SSH_OPTS = ["-i", KEY, "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=20"]
LOG = os.path.join(ROOT, "lake", "_pull_box_lake.log")


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def remote_dates(rel):
    r = subprocess.run(["ssh", *SSH_OPTS, BOX, f"ls -1 {BOX_ROOT}/{rel} 2>/dev/null"], capture_output=True, text=True,
                       timeout=120)
    return sorted(x[5:] for x in r.stdout.split() if x.startswith("date="))


def main():
    dry = "--dry" in sys.argv
    today = dt.datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    total = 0
    for rel in SETS:
        local = os.path.join(ROOT, *rel.split("/"))
        os.makedirs(local, exist_ok=True)
        have = {x[5:] for x in os.listdir(local) if x.startswith("date=")}
        try:
            todo = [d for d in remote_dates(rel) if d < today and d not in have]
        except (subprocess.SubprocessError, OSError) as e:
            log(f"{rel}: listing failed ({type(e).__name__})")
            continue
        for d in todo:
            if dry:
                log(f"{rel}: would copy date={d}")
                continue
            tmp = os.path.join(local, f".tmp-date={d}")
            r = subprocess.run(["scp", "-r", "-q", *SSH_OPTS, f"{BOX}:{BOX_ROOT}/{rel}/date={d}", tmp],
                               capture_output=True, text=True, timeout=3600)
            if r.returncode != 0 or not os.path.isdir(tmp):
                log(f"{rel}: date={d} copy FAILED ({r.stderr.strip()[:120]})")
                continue
            os.replace(tmp, os.path.join(local, f"date={d}"))
            total += 1
            log(f"{rel}: copied date={d}")
    log(f"done, {total} day folder(s) copied")


if __name__ == "__main__":
    main()

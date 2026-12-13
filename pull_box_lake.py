"""
pull_box_lake.py -- copy the box's collections into the PC lake (user, 2026-12-11). Idempotent: only FINISHED day folders
(date < today ET) missing here are copied. After a copy is VERIFIED (same file count and bytes on both sides) a ".pulled"
marker is written into the box folder -- prune_box_lake.py (box, daily) deletes only MARKED folders older than 30 days
(user, 2026-12-12), so nothing the PC lacks is ever removed.

    lake/bronze/uw-ws-spx-tape/date=D/   SPX / SPXW prints (uw_ws_shadow.py, from 2026-12-11)
    lake/bronze/uw-ws-greeks/date=D/     gex / strike_expiry / periscope (uw_ws_greeks.py, from 2026-11-23)
    lake/bronze/hl-btc-1m/date=D/        Hyperliquid BTC perp 1-min candles, UTC dates (hl_btc_1m.py, from 2026-12-08)
    lake/bronze/poly-btc5m/date=D/       Polymarket BTC 5m trades of the forward paper log (poly_btc_forward.py, from 2026-12-12)
    live/ws_shadow/D/                    the websocket shadow logs (uw_ws_shadow.py; ~38 MB/day, the biggest grower)

Runs from Windows Task Scheduler ("Cleanbot pull box lake", daily) or by hand:
    python pull_box_lake.py [--dry]
Log: lake/_pull_box_lake.log (git-ignored lake/).
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
BOX = os.environ.get("CLEANBOT_BOX") or open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_box.txt")).read().strip()   # user@host, kept out of the public repo
BOX_ROOT = "/root/bot_engine/Cleanbot"
KEY = os.path.join(os.path.expanduser("~"), ".ssh", "cleanbot_ed25519")
# (relative dir, day-folder prefix). Day folders are "<prefix>YYYY-MM-DD".
SETS = (("lake/bronze/uw-ws-spx-tape", "date="), ("lake/bronze/uw-ws-greeks", "date="), ("lake/bronze/hl-btc-1m", "date="),
        ("lake/bronze/poly-btc5m", "date="), ("live/ws_shadow", ""))
SSH_OPTS = ["-i", KEY, "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=20"]
LOG = os.path.join(ROOT, "lake", "_pull_box_lake.log")
MARK = ".pulled"          # written INTO the box folder after a verified copy; prune_box_lake.py deletes only marked folders


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def ssh(cmd, timeout=120):
    return subprocess.run(["ssh", *SSH_OPTS, BOX, cmd], capture_output=True, text=True, timeout=timeout)


def remote_days(rel, pre):
    """{day: marked?} for the box's day folders."""
    r = ssh(f"cd {BOX_ROOT}/{rel} 2>/dev/null && for d in {pre}20*; do [ -d \"$d\" ] && echo \"$d $([ -f \"$d/{MARK}\" ] && echo 1 || echo 0)\"; done")
    out = {}
    for line in r.stdout.split("\n"):
        parts = line.split()
        if len(parts) == 2 and parts[0].startswith(pre):
            out[parts[0][len(pre):]] = parts[1] == "1"
    return out


def local_files(path):
    n, size = 0, 0
    for root, _d, fs in os.walk(path):
        for f in fs:
            if f != MARK:
                n += 1; size += os.path.getsize(os.path.join(root, f))
    return n, size


def remote_files(rel, pre, d):
    r = ssh(f"cd {BOX_ROOT}/{rel}/{pre}{d} && find . -type f ! -name {MARK} -printf '%s\\n' | awk '{{n++; s+=$1}} END {{print n+0, s+0}}'")
    try:
        n, size = (int(x) for x in r.stdout.split())
        return n, size
    except ValueError:
        return None


def main():
    dry = "--dry" in sys.argv
    today = dt.datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    total, marked = 0, 0
    for rel, pre in SETS:
        local = os.path.join(ROOT, *rel.split("/"))
        os.makedirs(local, exist_ok=True)
        have = {x[len(pre):] for x in os.listdir(local) if x.startswith(pre) and x[len(pre):len(pre) + 2] == "20"}
        try:
            box = remote_days(rel, pre)
        except (subprocess.SubprocessError, OSError) as e:
            log(f"{rel}: listing failed ({type(e).__name__})")
            continue
        for d in sorted(x for x in box if x < today):
            if d not in have:
                if dry:
                    log(f"{rel}: would copy {pre}{d}"); continue
                tmp = os.path.join(local, f".tmp-{pre}{d}")
                if os.path.exists(tmp):                 # a stale temp from an interrupted run: scp would nest INTO it (12-12)
                    shutil.rmtree(tmp)
                r = subprocess.run(["scp", "-r", "-q", *SSH_OPTS, f"{BOX}:{BOX_ROOT}/{rel}/{pre}{d}", tmp],
                                   capture_output=True, text=True, timeout=3600)
                if r.returncode != 0 or not os.path.isdir(tmp):
                    log(f"{rel}: {pre}{d} copy FAILED ({r.stderr.strip()[:120]})"); continue
                os.replace(tmp, os.path.join(local, f"{pre}{d}"))
                have.add(d); total += 1
                log(f"{rel}: copied {pre}{d}")
            if not box[d] and not dry:
                # VERIFY before marking: same file count and total size here as on the box
                rf = remote_files(rel, pre, d)
                lf = local_files(os.path.join(local, f"{pre}{d}"))
                if rf and rf[0] == lf[0] and rf[1] == lf[1]:
                    ssh(f"touch {BOX_ROOT}/{rel}/{pre}{d}/{MARK}")
                    marked += 1
                else:
                    log(f"{rel}: {pre}{d} NOT marked (box {rf}, PC {lf})")
    log(f"done, {total} day folder(s) copied, {marked} newly marked as safely pulled")


if __name__ == "__main__":
    main()

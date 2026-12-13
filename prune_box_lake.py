"""
prune_box_lake.py -- box disk hygiene (user, 2026-12-12): delete day folders OLDER THAN 30 DAYS from the datasets the PC pulls,
but ONLY folders carrying the ".pulled" marker that pull_box_lake.py writes after a verified copy (same file count and bytes).
Unmarked folders are never touched. Oneshot, cleanbot-prune.timer (daily 03:30 ET). Logs what it removed and the space freed.

    python prune_box_lake.py [--dry]
"""
import datetime as dt
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SETS = (("lake/bronze/uw-ws-spx-tape", "date="), ("lake/bronze/uw-ws-greeks", "date="), ("lake/bronze/hl-btc-1m", "date="),
        ("lake/bronze/poly-btc5m", "date="), ("live/ws_shadow", ""))
KEEP_DAYS = 30
MARK = ".pulled"


def size(p):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _d, fs in os.walk(p) for f in fs)


def main():
    dry = "--dry" in sys.argv
    cutoff = (dt.date.today() - dt.timedelta(days=KEEP_DAYS)).isoformat()
    freed, n, skipped = 0, 0, 0
    for rel, pre in SETS:
        base = os.path.join(ROOT, rel)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if not name.startswith(pre) or name[len(pre):len(pre) + 2] != "20":
                continue
            d = name[len(pre):len(pre) + 10]
            path = os.path.join(base, name)
            if d >= cutoff or not os.path.isdir(path):
                continue
            if not os.path.exists(os.path.join(path, MARK)):
                skipped += 1
                continue
            s = size(path)
            if not dry:
                shutil.rmtree(path)
            freed += s; n += 1
            print(f"{'would remove' if dry else 'removed'} {rel}/{name} ({s / 1e6:.1f} MB)")
    print(f"prune: {n} folder(s) {'would be ' if dry else ''}removed, {freed / 1e6:.1f} MB; {skipped} old folder(s) kept (not yet pulled)")


if __name__ == "__main__":
    main()

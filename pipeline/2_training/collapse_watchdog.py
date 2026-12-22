#!/usr/bin/env python
"""Detect an all-background collapse in a running nnU-Net training and report it.

Arm C (Tsallis q=0.7) held validation pseudo-Dice at exactly 0.0 for 157 epochs
before it was noticed, burning roughly 2.5 GPU-hours on a model that was dead from
epoch 0 and, having zero gradient, could never recover. This watchdog reads the
training log from outside the training process, so it cannot perturb numerics,
determinism or timing in any way.

Detection rule
--------------
Collapse is declared when the most recent `--patience` validation pseudo-Dice values
are all exactly 0.0 (15 by decision of the study lead), once at least `--grace` epochs
have elapsed. The rule is keyed on the TRAILING run rather than on "every epoch since
grace": an arm that trains normally and then saturates late would never trip the
latter, and late collapse is the dangerous case, because nnU-Net's automatic final
validation uses the final weights rather than the best checkpoint.

Exact zero is the right test: a collapsed model emits foreground probability 0.0000
everywhere, which is an absorbing state with no gradient, whereas a merely poor model
produces small nonzero values.

By default the watchdog only reports. `--kill` additionally terminates the matching
`nnUNetv2_train` process; it is opt-in because stopping a training run is not
reversible.
"""
import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import time

PSEUDO = re.compile(r"Pseudo dice \[([^\]]*)\]")
# nnU-Net prints the per-class list as e.g. "[np.float32(0.3487)]". A bare number regex
# over that text also matches the "32" in "float32" and averages it into the value,
# which silently turns a pseudo-Dice of 0.0 into 16.0 and disables the whole detector.
# Capture the numpy scalars explicitly, falling back to bare numbers only if absent.
FLOAT32 = re.compile(r"np\.float\d*\(([-+0-9.eE]+)\)")
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def newest_log(folder: str):
    logs = sorted(glob.glob(os.path.join(folder, "training_log_*.txt")), key=os.path.getmtime)
    return logs[-1] if logs else None


def pseudo_dice_series(path: str):
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            m = PSEUDO.search(line)
            if m:
                body = m.group(1)
                vals = [float(v) for v in FLOAT32.findall(body)]
                if not vals:
                    vals = [float(v) for v in NUM.findall(body)]
                if vals:
                    out.append(sum(vals) / len(vals))
    return out


def find_pids(trainer: str):
    try:
        res = subprocess.run(["pgrep", "-af", "nnUNetv2_train"], capture_output=True, text=True)
    except FileNotFoundError:
        return []
    pids = []
    for line in res.stdout.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and f" {trainer} " in f" {parts[1]} ":
            pids.append(int(parts[0]))
    return pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, help="fold directory holding training_log_*.txt")
    ap.add_argument("--trainer", default=None, help="trainer name, required with --kill")
    ap.add_argument("--grace", type=int, default=15, help="minimum epochs before the rule can fire")
    ap.add_argument("--patience", type=int, default=15, help="consecutive zero epochs to declare collapse")
    ap.add_argument("--poll", type=int, default=120, help="seconds between checks")
    ap.add_argument("--max-wait", type=int, default=0, help="stop watching after N seconds (0 = forever)")
    ap.add_argument("--kill", action="store_true", help="terminate the training process on collapse")
    args = ap.parse_args()

    if args.kill and not args.trainer:
        sys.exit("--kill requires --trainer so the right process is targeted")

    t0 = time.time()
    while True:
        log = newest_log(args.folder)
        if log:
            series = pseudo_dice_series(log)
            n = len(series)
            tail = series[-args.patience:] if n >= args.patience else []
            if n >= args.grace and len(tail) == args.patience and all(v == 0.0 for v in tail):
                print(
                    f"COLLAPSE: the last {args.patience} epochs are all pseudo-Dice exactly "
                    f"0.0 (epochs {n - args.patience}-{n - 1} of {n}; "
                    f"log {os.path.basename(log)})",
                    flush=True,
                )
                if args.kill:
                    pids = find_pids(args.trainer)
                    for pid in pids:
                        os.kill(pid, signal.SIGTERM)
                    print(f"sent SIGTERM to {pids or 'no matching process'}", flush=True)
                return 2
            last = series[-1] if series else None
            print(f"[watchdog] {n} epochs, last pseudo-Dice {last}", flush=True)
        else:
            print(f"[watchdog] no log yet in {args.folder}", flush=True)

        if args.max_wait and (time.time() - t0) > args.max_wait:
            print("[watchdog] max-wait reached, no collapse detected", flush=True)
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())

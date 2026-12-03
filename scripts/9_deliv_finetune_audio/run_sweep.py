#!/usr/bin/env python3
"""Deliverable sweep for the audio HF-publication model.

Block A — Backbone × train-input shoot-off, baseline recipe (9 cells):
    {wav2vec2-base, xls-r-300m, w2v-bert-2.0}
      × {ROG, PSMATCHED, ROG_PSM}
      @ e10 / lr1e-5 / s42
  This first pass tells us which backbone+data combo deserves the LR/epoch
  tuning in Block B. Nothing after Block A should be queued until these 9
  results have been eyeballed.

Later blocks are added to this file once Block A results are in — Block B
(LR×epoch grid on the Block-A winner), Block C (2s-min duration ablation),
Block D (seed robustness on the champion). They live here commented out
until Ivan confirms the next knob-set.

Usage (from repo root, on remote):
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --dry-run
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --gpu 0
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --blocks A
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --pause-after 3
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --from-step 4

Outputs land under runs_9/sweep_<stamp>/; combined log at sweep.log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ENGINE = HERE / "finetune.py"
RUNS_DIR = ROOT / "runs_9"

STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

BACKBONES = [
    ("facebook/wav2vec2-base",        "w2v2base"),
    ("facebook/wav2vec2-xls-r-300m",  "xlsr300m"),
    ("facebook/w2v-bert-2.0",         "w2vbert2"),
]
TRAIN_INPUTS = ["ROG", "PSMATCHED", "ROG_PSM"]

BASELINE_SEED = 42
BASELINE_LR = 1e-5
BASELINE_EPOCHS = 10


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data); s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()


@contextmanager
def tee_to(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("a")
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_out, f)
    sys.stderr = Tee(orig_err, f)
    try:
        yield
    finally:
        sys.stdout = orig_out; sys.stderr = orig_err
        f.close()


def _fmt_lr(lr):
    return f"{lr:g}".replace("e-0", "e-").replace("e+0", "e+")


def block_A():
    cells = []
    for backbone, short in BACKBONES:
        for ti in TRAIN_INPUTS:
            tag = (f"A_{short}_{ti}_e{BASELINE_EPOCHS}_"
                   f"lr{_fmt_lr(BASELINE_LR)}_s{BASELINE_SEED}")
            cells.append({
                "block": "A", "tag": tag,
                "args": [
                    "--backbone", backbone,
                    "--train-input", ti,
                    "--epochs", str(BASELINE_EPOCHS),
                    "--lr", str(BASELINE_LR),
                    "--seed", str(BASELINE_SEED),
                    "--run-tag", tag,
                ],
            })
    return cells


# Future blocks — populated after Block A results land.
# def block_B(): ...   # LR × epoch grid on winner
# def block_C(): ...   # min-duration=2.0 ablation
# def block_D(): ...   # seed robustness on champion


BLOCKS = {
    "A": block_A,
    # "B": block_B,
    # "C": block_C,
    # "D": block_D,
}


def build_cell_list(wanted_blocks):
    cells = []
    for b in wanted_blocks:
        if b not in BLOCKS:
            raise SystemExit(f"unknown block {b!r}; known: {sorted(BLOCKS)}")
        cells.extend(BLOCKS[b]())
    return cells


def run_cell(cell, out_dir, gpu):
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [sys.executable, str(ENGINE), "--out", str(out_dir), *cell["args"]]
    print(f"\n$ CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES','')} {' '.join(cmd)}")
    rc = subprocess.run(cmd, env=env).returncode
    print(f"  -> exit {rc}")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default=None,
                    help="Value for CUDA_VISIBLE_DEVICES (e.g. 0). Default: inherit env.")
    ap.add_argument("--blocks", nargs="*", default=None,
                    help=f"Blocks to run. Default: all available ({sorted(BLOCKS)}).")
    ap.add_argument("--from-step", type=int, default=1,
                    help="1-based index into the assembled cell list; skip cells before this.")
    ap.add_argument("--steps", type=int, default=None,
                    help="Max number of cells to run this invocation (truncates after --from-step).")
    ap.add_argument("--pause-after", type=int, default=None,
                    help="Natural block-boundary: stop after N cells, exit 0 so cron/tmux "
                         "wraps cleanly. Resume with --from-step <N+1>.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the plan and exit.")
    ap.add_argument("--out", default=None,
                    help="Override sweep output dir (default: runs_9/sweep_<stamp>).")
    args = ap.parse_args()

    wanted_blocks = args.blocks if args.blocks else sorted(BLOCKS)
    all_cells = build_cell_list(wanted_blocks)

    start = max(1, args.from_step) - 1
    end = len(all_cells)
    if args.steps is not None:
        end = min(end, start + args.steps)
    if args.pause_after is not None:
        end = min(end, start + args.pause_after)
    cells = all_cells[start:end]

    out_dir = Path(args.out) if args.out else (RUNS_DIR / f"sweep_{STAMP}")

    if args.dry_run:
        print(f"[dry-run] sweep root     : {out_dir}")
        print(f"[dry-run] blocks         : {wanted_blocks}")
        print(f"[dry-run] cells in plan  : {len(all_cells)}")
        print(f"[dry-run] window         : from_step={args.from_step}  "
              f"steps={args.steps}  pause_after={args.pause_after}")
        print(f"[dry-run] will run       : {len(cells)} cells "
              f"(indices {start+1}..{end} of {len(all_cells)})")
        for i, c in enumerate(cells, start+1):
            print(f"  - [{i:2d}/{len(all_cells)}] block {c['block']}  {c['tag']}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "sweep.log"

    with tee_to(log_path):
        t0 = dt.datetime.now()
        print(f"Audio deliverable sweep — start {t0.isoformat()}")
        print(f"  engine       : {ENGINE.relative_to(ROOT)}")
        print(f"  root         : {out_dir}")
        print(f"  log          : {log_path}")
        print(f"  blocks       : {wanted_blocks}")
        print(f"  from_step    : {args.from_step}")
        print(f"  running      : {len(cells)} cells  (indices {start+1}..{end} "
              f"of {len(all_cells)} total)")
        if args.pause_after:
            print(f"  pause_after  : {args.pause_after}  "
                  f"(resume with --from-step {end+1})")
        print()

        failed = []
        for i, c in enumerate(cells, start+1):
            print("=" * 72)
            print(f"[{i:2d}/{len(all_cells)}] block {c['block']} · {c['tag']}")
            print("=" * 72)
            rc = run_cell(c, out_dir, args.gpu)
            if rc != 0:
                failed.append(c["tag"])
                print(f"  WARN: cell {c['tag']} returned {rc} — continuing.")

        t1 = dt.datetime.now()
        print()
        print(f"Window done. wall = {t1 - t0}  ({len(cells)} cells)")
        if end < len(all_cells):
            print(f"Resume next window with --from-step {end+1}")
        if failed:
            print(f"Failed cells ({len(failed)}):")
            for t in failed:
                print(f"  - {t}")
            return 1
        print("All cells OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

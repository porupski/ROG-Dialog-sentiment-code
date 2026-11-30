#!/usr/bin/env python3
"""Overnight deliverable sweep for the HF-publication model.

Runs the four-step task list from published_models/PLAN.md:

  Step 1 — ParlaSent 0-shot                (1 cell)
  Step 2a — XLM-R-L × {GOLD, ASR, GA}       (3 cells)  baseline recipe e4/lr8e-6/s42
  Step 2b — ParlaSent × {GOLD, ASR, GA}     (3 cells)  baseline recipe e4/lr8e-6/s42
  Step 3 — Epoch × LR grid on XLM-R-L + GA  (9 cells)  {4,6,8} × {4e-6, 8e-6, 1.6e-5}

Total: 16 cells. No models are persisted — every run's _hf/ checkpoint dir is
deleted after predict (default behaviour of finetune.py). The final published
checkpoint is trained *separately* after Ivan picks the champion, with
--keep-model.

Usage (from repo root, on remote):
  python3 scripts/8_deliv_finetune_text/run_sweep.py
  python3 scripts/8_deliv_finetune_text/run_sweep.py --gpu 3
  python3 scripts/8_deliv_finetune_text/run_sweep.py --steps 1 2a       # subset
  python3 scripts/8_deliv_finetune_text/run_sweep.py --dry-run           # print plan only

Outputs land under runs_8/sweep_<stamp>/; combined log at
runs_8/sweep_<stamp>/sweep.log.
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
RUNS_DIR = ROOT / "runs_8"

STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

BACKBONE_XLMRL = "FacebookAI/xlm-roberta-large"
BACKBONE_PARLASENT = "classla/xlm-r-parlasent"

BASELINE_SEED = 42
BASELINE_LR = 8e-6
BASELINE_EPOCHS = 4

EPOCHS_GRID = [4, 6, 8]
LR_GRID = [4e-6, 8e-6, 1.6e-5]

TRAIN_INPUTS = ["GOLD", "ASR", "GA"]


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
    # Pretty LR tag: "8e-6" not "8e-06", "1.6e-5" not "1.6e-05".
    return f"{lr:g}".replace("e-0", "e-").replace("e+0", "e+")


def build_cell_list():
    cells = []

    # Step 1 — ParlaSent 0-shot (no training).
    cells.append({
        "step": "1",
        "tag": "01_zshot_parlasent",
        "args": [
            "--backbone", BACKBONE_PARLASENT,
            "--eval-only",
            "--run-tag", "01_zshot_parlasent",
        ],
    })

    # Step 2a — XLM-R-L × 3 training inputs at baseline recipe.
    for ti in TRAIN_INPUTS:
        tag = f"02a_xlmrl_{ti}_e{BASELINE_EPOCHS}_lr{_fmt_lr(BASELINE_LR)}_s{BASELINE_SEED}"
        cells.append({
            "step": "2a",
            "tag": tag,
            "args": [
                "--backbone", BACKBONE_XLMRL,
                "--train-input", ti,
                "--epochs", str(BASELINE_EPOCHS),
                "--lr", str(BASELINE_LR),
                "--seed", str(BASELINE_SEED),
                "--run-tag", tag,
            ],
        })

    # Step 2b — ParlaSent × 3 training inputs at baseline recipe (backbone shoot-off).
    for ti in TRAIN_INPUTS:
        tag = f"02b_parlasent_{ti}_e{BASELINE_EPOCHS}_lr{_fmt_lr(BASELINE_LR)}_s{BASELINE_SEED}"
        cells.append({
            "step": "2b",
            "tag": tag,
            "args": [
                "--backbone", BACKBONE_PARLASENT,
                "--train-input", ti,
                "--epochs", str(BASELINE_EPOCHS),
                "--lr", str(BASELINE_LR),
                "--seed", str(BASELINE_SEED),
                "--run-tag", tag,
            ],
        })

    # Step 3 — Epoch × LR grid on XLM-R-L + GA.
    for ep in EPOCHS_GRID:
        for lr in LR_GRID:
            tag = f"03_xlmrl_GA_e{ep}_lr{_fmt_lr(lr)}_s{BASELINE_SEED}"
            cells.append({
                "step": "3",
                "tag": tag,
                "args": [
                    "--backbone", BACKBONE_XLMRL,
                    "--train-input", "GA",
                    "--epochs", str(ep),
                    "--lr", str(lr),
                    "--seed", str(BASELINE_SEED),
                    "--run-tag", tag,
                ],
            })

    return cells


def run_cell(cell, out_dir, gpu, extra_env):
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.update(extra_env)
    cmd = [sys.executable, str(ENGINE), "--out", str(out_dir), *cell["args"]]
    print(f"\n$ CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES','')} {' '.join(cmd)}")
    rc = subprocess.run(cmd, env=env).returncode
    print(f"  -> exit {rc}")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default=None,
                    help="Value for CUDA_VISIBLE_DEVICES (e.g. 3). Default: inherit env.")
    ap.add_argument("--steps", nargs="*", default=None,
                    choices=["1", "2a", "2b", "3"],
                    help="Which steps to run. Default: all four.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the cell list and exit without running anything.")
    ap.add_argument("--out", default=None,
                    help="Override sweep output dir (default: runs_8/sweep_<stamp>).")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (RUNS_DIR / f"sweep_{STAMP}")
    log_path = out_dir / "sweep.log"
    cells = build_cell_list()

    wanted = set(args.steps) if args.steps else {"1", "2a", "2b", "3"}
    cells = [c for c in cells if c["step"] in wanted]

    if args.dry_run:
        print(f"[dry-run] sweep root: {out_dir}")
        print(f"[dry-run] steps requested: {sorted(wanted)}")
        print(f"[dry-run] {len(cells)} cells:")
        for c in cells:
            print(f"  - [{c['step']}] {c['tag']}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    with tee_to(log_path):
        t0 = dt.datetime.now()
        print(f"Deliverable sweep — start {t0.isoformat()}")
        print(f"  engine : {ENGINE.relative_to(ROOT)}")
        print(f"  root   : {out_dir}")
        print(f"  log    : {log_path}")
        print(f"  steps  : {sorted(wanted)}")
        print(f"  cells  : {len(cells)}")
        print()

        failed = []
        for i, c in enumerate(cells, 1):
            print("=" * 72)
            print(f"[{i:2d}/{len(cells)}] step {c['step']} · {c['tag']}")
            print("=" * 72)
            rc = run_cell(c, out_dir, args.gpu, extra_env={})
            if rc != 0:
                failed.append(c["tag"])
                print(f"  WARN: cell {c['tag']} returned {rc} — continuing.")

        t1 = dt.datetime.now()
        print()
        print(f"All done. wall = {t1 - t0}")
        if failed:
            print(f"Failed cells ({len(failed)}):")
            for t in failed:
                print(f"  - {t}")
            return 1
        print("All cells OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

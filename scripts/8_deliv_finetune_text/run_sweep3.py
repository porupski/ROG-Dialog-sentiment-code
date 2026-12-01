#!/usr/bin/env python3
"""Third and final sweep — context-window ablation at the fixed champion recipe.

Rationale (from sweep 2, `runs_8/sweep_20261201_133407/_report/summary.md`):
  - Backbone: `classla/xlm-r-parlasent` (step 2b >> XLM-R-L on every eval set).
  - Train input: GOLD  (step 4 champion 0.467 F1_3 on ROG-asr-full vs
                        step 5 best 0.460 on ASR training).
  - Recipe: epochs=4, lr=8e-6, seed=42  (step 4 champion cell).

All three locked. The only remaining question is whether feeding the model
rendered multi-turn context — same recipe, same training rows, just richer
`text` field — moves the headline numbers. `scripts/1_data_prep/prep_rog_context.py`
(or the copy at `data_prep/prep_rog_context.py`) already produced the three
JSONLs on the remote.

Scope:
  Step 6 — ParlaSent × GOLD_CTXW{10, 20, 30} · recipe fixed at e4/lr8e-6/s42,
           max_length=320 (W=30 needs it; shorter W are padded cheaply).

Total: 3 cells. The non-context W=0 baseline already lives in sweep 2's
step-4 champion cell — don't re-run, cite from there.

After this sweep + `analyze_sweep.py`, the final follow-up pattern is
unchanged from sweep 2:

  # noise bar on whichever W wins (or W=0 if context doesn't lift)
  for s in 1337 2024:
    python3 scripts/8_deliv_finetune_text/finetune.py \\
        --backbone classla/xlm-r-parlasent --train-input <TI> \\
        --epochs 4 --lr 8e-6 --seed $s --max-length <ML> \\
        --run-tag noisebar_s${s} --out runs_8/sweep_<stamp>

  # publishable checkpoint (one, saved)
  python3 scripts/8_deliv_finetune_text/finetune.py \\
      --backbone classla/xlm-r-parlasent --train-input <TI> \\
      --epochs 4 --lr 8e-6 --seed 42 --max-length <ML> --keep-model \\
      --run-tag final --out runs_8/final

Usage:
  python3 scripts/8_deliv_finetune_text/run_sweep3.py --gpu 3
  python3 scripts/8_deliv_finetune_text/run_sweep3.py --dry-run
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

BACKBONE = "classla/xlm-r-parlasent"
EPOCHS = 4
LR = 8e-6
SEED = 42
MAX_LENGTH = 320   # covers W=30; W=10/20 just pad to the same cap.

CONTEXT_WS = [10, 20, 30]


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


def build_cell_list():
    cells = []
    for W in CONTEXT_WS:
        tag = f"06_parlasent_GOLD_ctxw{W}_e{EPOCHS}_lr8e-6_s{SEED}"
        cells.append({
            "step": "6",
            "tag": tag,
            "args": [
                "--backbone", BACKBONE,
                "--train-input", f"GOLD_CTXW{W}",
                "--epochs", str(EPOCHS),
                "--lr", str(LR),
                "--seed", str(SEED),
                "--max-length", str(MAX_LENGTH),
                "--run-tag", tag,
            ],
        })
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
                    help="Value for CUDA_VISIBLE_DEVICES (e.g. 3). Default: inherit env.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the cell list and exit without running anything.")
    ap.add_argument("--out", default=None,
                    help="Override sweep output dir (default: runs_8/sweep_<stamp>).")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (RUNS_DIR / f"sweep_{STAMP}")
    log_path = out_dir / "sweep.log"
    cells = build_cell_list()

    if args.dry_run:
        print(f"[dry-run] sweep root: {out_dir}")
        print(f"[dry-run] {len(cells)} cells:")
        for c in cells:
            print(f"  - [{c['step']}] {c['tag']}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with tee_to(log_path):
        t0 = dt.datetime.now()
        print(f"Deliverable sweep #3 (context window) — start {t0.isoformat()}")
        print(f"  engine : {ENGINE.relative_to(ROOT)}")
        print(f"  root   : {out_dir}")
        print(f"  log    : {log_path}")
        print(f"  recipe : {BACKBONE} · GOLD_CTXW{{10,20,30}} · "
              f"e{EPOCHS} · lr{LR:g} · s{SEED} · max_length={MAX_LENGTH}")
        print(f"  cells  : {len(cells)}")
        print()

        failed = []
        for i, c in enumerate(cells, 1):
            print("=" * 72)
            print(f"[{i:2d}/{len(cells)}] step {c['step']} · {c['tag']}")
            print("=" * 72)
            rc = run_cell(c, out_dir, args.gpu)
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
        print()
        print("Next: `python3 scripts/8_deliv_finetune_text/analyze_sweep.py "
              f"{out_dir.relative_to(ROOT)}` → compare to sweep-2 step-4 "
              "champion (W=0) → pick W → noise bar + --keep-model "
              "(see docstring at top of this file).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

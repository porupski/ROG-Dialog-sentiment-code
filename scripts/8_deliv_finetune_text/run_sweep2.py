#!/usr/bin/env python3
"""Second (and intended final) sweep for the HF-publication model.

Rationale, from the first sweep (`runs/from_remote/8_runs/_report/summary.md`):
  - XLM-R-L is dominated by `classla/xlm-r-parlasent` on every eval set at
    baseline recipe (step 2b vs step 3 champion). Drop XLM-R-L.
  - For ParlaSent backbone, GOLD training beat GA on the ASR deployment anchor
    (0.467 vs 0.445). Sweep both GOLD and ASR training on ParlaSent; use GA's
    step-2b result as reference without re-sweeping it.
  - XLM-R-L step-3 grid champion sat at the (e8, lr4e-6) corner, so the
    ParlaSent grids get a tiny {e10} × {4e-6, 8e-6} extension on top of the
    3×3 core — cheap insurance against the champion again landing at the edge.

Scope:
  Step 4 — ParlaSent × GOLD · {e4, e6, e8} × {lr4e-6, lr8e-6, lr1.6e-5}  (9)
                             + {e10}      × {lr4e-6, lr8e-6}              (2)
  Step 5 — ParlaSent × ASR  · same shape                                  (11)

Total: 22 cells. No models saved (--keep-model off everywhere). The noise bar
on the final champion and the publishable `--keep-model` run happen as
deliberate follow-ups after this sweep + `analyze_sweep.py`:

  # after inspecting runs_8/sweep_<stamp>/_report/summary.md and picking the champion:
  for s in 1337 2024:
    python3 scripts/8_deliv_finetune_text/finetune.py \\
        --backbone classla/xlm-r-parlasent --train-input <TI> \\
        --epochs <E> --lr <LR> --seed $s \\
        --run-tag noisebar_s${s} --out runs_8/sweep_<stamp>
  # publishable (one model, saved):
  python3 scripts/8_deliv_finetune_text/finetune.py \\
      --backbone classla/xlm-r-parlasent --train-input <TI> \\
      --epochs <E> --lr <LR> --seed 42 --keep-model \\
      --run-tag final_<name> --out runs_8/final

Usage (from repo root, on remote):
  python3 scripts/8_deliv_finetune_text/run_sweep2.py --gpu 3
  python3 scripts/8_deliv_finetune_text/run_sweep2.py --dry-run
  python3 scripts/8_deliv_finetune_text/run_sweep2.py --steps 4            # subset

Outputs land under runs_8/sweep_<stamp>/, same pattern as run_sweep.py — the
new stamp keeps this sweep isolated from the first one's directory.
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
SEED = 42

CORE_EPOCHS = [4, 6, 8]
CORE_LRS    = [4e-6, 8e-6, 1.6e-5]
EXT_EPOCHS  = [10]
EXT_LRS     = [4e-6, 8e-6]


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
    # Pretty LR: "8e-6" not "8e-06", "1.6e-5" not "1.6e-05".
    return f"{lr:g}".replace("e-0", "e-").replace("e+0", "e+")


def _grid_cells(step: str, tag_prefix: str, train_input: str):
    """`step` is the single-char filter id ("4"/"5"). `tag_prefix` is the
    zero-padded prefix used in the cell's run_tag ("04"/"05")."""
    cells = []
    for ep in CORE_EPOCHS:
        for lr in CORE_LRS:
            tag = f"{tag_prefix}_parlasent_{train_input}_e{ep}_lr{_fmt_lr(lr)}_s{SEED}"
            cells.append({"step": step, "tag": tag, "ep": ep, "lr": lr,
                          "train_input": train_input})
    for ep in EXT_EPOCHS:
        for lr in EXT_LRS:
            tag = f"{tag_prefix}_parlasent_{train_input}_e{ep}_lr{_fmt_lr(lr)}_s{SEED}"
            cells.append({"step": step, "tag": tag, "ep": ep, "lr": lr,
                          "train_input": train_input})
    return cells


def build_cell_list():
    cells = []
    # Step 4 — ParlaSent × GOLD.
    cells.extend(_grid_cells("4", "04", "GOLD"))
    # Step 5 — ParlaSent × ASR.
    cells.extend(_grid_cells("5", "05", "ASR"))
    # Materialize engine args for each cell.
    out = []
    for c in cells:
        out.append({
            "step": c["step"],
            "tag":  c["tag"],
            "args": [
                "--backbone", BACKBONE,
                "--train-input", c["train_input"],
                "--epochs", str(c["ep"]),
                "--lr",     str(c["lr"]),
                "--seed",   str(SEED),
                "--run-tag", c["tag"],
            ],
        })
    return out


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
    ap.add_argument("--steps", nargs="*", default=None, choices=["4", "5"],
                    help="Which steps to run. Default: both.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the cell list and exit without running anything.")
    ap.add_argument("--out", default=None,
                    help="Override sweep output dir (default: runs_8/sweep_<stamp>).")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (RUNS_DIR / f"sweep_{STAMP}")
    log_path = out_dir / "sweep.log"
    cells = build_cell_list()

    wanted = set(args.steps) if args.steps else {"4", "5"}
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
        print(f"Deliverable sweep #2 (ParlaSent grids) — start {t0.isoformat()}")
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
              f"{out_dir.relative_to(ROOT)}` → inspect _report/summary.md "
              "→ pick champion → run 2× noise-bar seeds + 1× --keep-model "
              "publishable (see docstring at top of this file).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

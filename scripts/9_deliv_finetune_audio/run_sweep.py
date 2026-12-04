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
SHORT = {bb: short for bb, short in BACKBONES}

# Per-backbone recipe overrides. Keyed on backbone slug; merged onto each cell
# after its explicit args, so an in-cell override still wins. Used to fix the
# w2v-bert OOM on long (>~8s) parlaspeech utterances while keeping effective
# batch size at 32 (= batch_size * grad_accum) so numbers stay comparable.
BACKBONE_PROFILES = {
    "facebook/w2v-bert-2.0": {"batch_size": 4, "grad_accum": 8},
}

TRAIN_INPUTS = ["ROG", "PSMATCHED", "ROG_PSM"]

BASELINE_SEED = 42
BASELINE_LR = 1e-5
BASELINE_EPOCHS = 10

# Block B — diagnostic on the Block-A finding that only wav2vec2-base +
# ROG_PSM showed signal, and nothing cracked rho on rog_dia_v2. Pushes to
# 20 epochs and sweeps LR on the two wav2vec2-family backbones, plus the
# w2v-bert rerun that OOMed in Block A.
BLOCK_B_EPOCHS = 20
BLOCK_B_LR_GRID = [3e-5, 5e-5, 1e-4]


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
    # Force scientific so 1e-4 doesn't render as "0.0001"; strip the leading
    # zero in the exponent so "1e-05" becomes "1e-5".
    s = f"{lr:.0e}" if lr < 1e-3 or lr >= 1 else f"{lr:g}"
    # For values like 3e-5 or 1.6e-5 that fit {:g}, re-render with {:.0e} if
    # exponent form; otherwise keep {:g}. Normalize exponent padding.
    s = f"{lr:.1e}" if lr < 1 else f"{lr:g}"
    # Trim trailing ".0" in mantissa and leading zero in exponent.
    s = s.replace("e-0", "e-").replace("e+0", "e+")
    s = s.replace(".0e", "e")  # 3.0e-5 -> 3e-5
    return s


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


def block_B():
    """Diagnostic after Block A:
      - B1 (2 cells): rerun w2v-bert PSMATCHED and ROG_PSM — OOM fix comes
        from the backbone profile (batch=4, grad_accum=8). Same e10/lr1e-5
        recipe as Block A so the numbers slot into the Block-A table.
      - B2 (3 cells): xls-r-300m × ROG_PSM × LR grid @ 20 epochs.
      - B3 (3 cells): wav2vec2-base × ROG_PSM × LR grid @ 20 epochs.
    ROG_PSM only because it was the only train-input with any PS-eval signal
    in Block A. The 2s duration filter is intentionally not applied — ROG's
    longer utterances are the clean ones and stay in."""
    cells = []

    # B1 — w2v-bert reruns at the Block-A recipe.
    for ti in ("PSMATCHED", "ROG_PSM"):
        tag = (f"B1_w2vbert2_{ti}_e{BASELINE_EPOCHS}_"
               f"lr{_fmt_lr(BASELINE_LR)}_s{BASELINE_SEED}")
        cells.append({
            "block": "B", "tag": tag,
            "args": [
                "--backbone", "facebook/w2v-bert-2.0",
                "--train-input", ti,
                "--epochs", str(BASELINE_EPOCHS),
                "--lr", str(BASELINE_LR),
                "--seed", str(BASELINE_SEED),
                "--run-tag", tag,
            ],
        })

    # B2 — xls-r-300m LR sweep, 20 epochs, ROG_PSM.
    for lr in BLOCK_B_LR_GRID:
        tag = (f"B2_xlsr300m_ROG_PSM_e{BLOCK_B_EPOCHS}_"
               f"lr{_fmt_lr(lr)}_s{BASELINE_SEED}")
        cells.append({
            "block": "B", "tag": tag,
            "args": [
                "--backbone", "facebook/wav2vec2-xls-r-300m",
                "--train-input", "ROG_PSM",
                "--epochs", str(BLOCK_B_EPOCHS),
                "--lr", str(lr),
                "--seed", str(BASELINE_SEED),
                "--run-tag", tag,
            ],
        })

    # B3 — wav2vec2-base LR sweep, 20 epochs, ROG_PSM.
    for lr in BLOCK_B_LR_GRID:
        tag = (f"B3_w2v2base_ROG_PSM_e{BLOCK_B_EPOCHS}_"
               f"lr{_fmt_lr(lr)}_s{BASELINE_SEED}")
        cells.append({
            "block": "B", "tag": tag,
            "args": [
                "--backbone", "facebook/wav2vec2-base",
                "--train-input", "ROG_PSM",
                "--epochs", str(BLOCK_B_EPOCHS),
                "--lr", str(lr),
                "--seed", str(BASELINE_SEED),
                "--run-tag", tag,
            ],
        })

    return cells


# Future blocks — populated after Block B results land.
# def block_C(): ...   # LR × epoch grid on winner / duration ablation
# def block_D(): ...   # seed robustness on champion


BLOCKS = {
    "A": block_A,
    "B": block_B,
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


_PROFILE_FLAG = {
    "batch_size": "--batch-size",
    "grad_accum": "--grad-accum",
    "max_duration_s": "--max-duration",
    "min_duration_s": "--min-duration",
}


def _apply_profile(cell_args):
    """Append per-backbone profile flags to cell_args when the cell hasn't
    already set them. Keeps batch×grad_accum effective size constant across
    backbones so Block A/B numbers stay comparable."""
    try:
        bb_idx = cell_args.index("--backbone")
        backbone = cell_args[bb_idx + 1]
    except (ValueError, IndexError):
        return cell_args
    profile = BACKBONE_PROFILES.get(backbone)
    if not profile:
        return cell_args
    out = list(cell_args)
    for key, flag in _PROFILE_FLAG.items():
        if flag in out:
            continue
        if key in profile:
            out.extend([flag, str(profile[key])])
    return out


def run_cell(cell, out_dir, gpu):
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cell_args = _apply_profile(cell["args"])
    cmd = [sys.executable, str(ENGINE), "--out", str(out_dir), *cell_args]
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

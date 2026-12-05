#!/usr/bin/env python3
"""Deliverable sweep for the audio HF-publication model.

Only the active block lives in `BLOCKS`. Retired blocks stay in this file
as commented-out `def block_X(): ...` definitions, with a `# RETIRED
YYYY-MM-DD` header and a one-line outcome, so the full arc of what was
tried is readable from this file alone.

Active block: C — emotion-primed backbones × CCC loss × freeze-CNN recipe.

Usage (from repo root, on remote):
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --dry-run
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --gpu 3
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --pause-after 3
  python3 scripts/9_deliv_finetune_audio/run_sweep.py --from-step 4

Outputs land under runs_9/sweep_<stamp>/; combined log at sweep.log.

RUN LOG (append-only):

  Block A — queued 2026-12-04, 9 cells (3 backbones {wav2vec2-base,
    xls-r-300m, w2v-bert-2.0} × 3 train-inputs {ROG, PSMATCHED, ROG_PSM}
    @ e10 / lr1e-5 / s42). Output: runs_9/sweep_20261204_005647/. Outcome:
    only wav2vec2-base + ROG_PSM showed signal (ρ=0.32 on parlaspeech_matched);
    all ρ on rog_dia_v2 ≈ 0; w2v-bert PSMATCHED + ROG_PSM OOMed.

  Block B — queued 2026-12-04, 8 cells (w2v-bert rerun at BS=4×8 for OOM
    fix + LR grid {3e-5, 5e-5, 1e-4} × {xls-r-300m, wav2vec2-base} ×
    ROG_PSM @ 20 epochs). Output: runs_9/sweep_20261204_101830/. Outcome:
    xls-r-300m moved off the flat line (B2 lr3e-5 peaks at ρ=0.087 on ROG,
    ρ=0.14 on PS) but no cell beats Block A's wav2vec2-base + ROG_PSM on
    PS eval. wav2vec2-base at longer epochs got *worse*, suggesting the
    wav2vec2 family's inductive bias is the ceiling, not the LR.

  Block C — queued 2026-12-05, 12 cells, ~16 h budget. Two sub-plans:
    C1-3 (AB rewind, 3 cells): the AB-top backbones re-run with the Wagner
      et al. 2022 dimensional-SER recipe (CCC loss, freeze CNN frontend,
      lr=1e-4, e10), to isolate whether the ceiling in AB was loss+recipe
      or the backbone itself: {wav2vec2-base, xls-r-300m, w2v-bert-2.0} ×
      ROG_PSM.
    C4-8 (new emotion-primed backbones, 5 cells): same Wagner recipe:
      1. audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (VAD-regr
         on MSP-Podcast — the direct-valence candidate)
      2. superb/hubert-large-superb-er (IEMOCAP emotion-primed)
      3. microsoft/wavlm-large (strongest paralinguistic SSL per ParaLBench)
      4. superb/wav2vec2-base-superb-er (small emotion-primed control)
      5. classla/wav2vecbert2-filledPause (Slovenian wav2vec2-bert, encoder
         saw hours of ROG audio via disfluency task — domain adaptation
         experiment; frame head is discarded, encoder transferred)
    C9  (loss ablation, 1 cell): audeering + MSE instead of CCC — isolates
      whether CCC is the fix vs. just the freeze-CNN + lr=1e-4 recipe.
    C10-12 (deeper on top picks, 3 cells): audeering, hubert-L, wavlm-L ×
      e20 — see if 20 epochs lifts them past 10.
    All cells: ROG_PSM, seed 42. Sweep dir TBD.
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

# Per-backbone recipe overrides. Keyed on backbone slug; merged onto each
# cell after its explicit args, so an in-cell override still wins. Used to
# fit wav2vec2-bert-family models (which balloon memory on long utterances
# via their 2-D log-Mel pipeline) into a 24 GB GPU while keeping effective
# batch size at 32 (= batch_size × grad_accum) so numbers stay comparable.
BACKBONE_PROFILES = {
    "facebook/w2v-bert-2.0":              {"batch_size": 4, "grad_accum": 8},
    "classla/wav2vecbert2-filledPause":   {"batch_size": 4, "grad_accum": 8},
}

BASELINE_SEED = 42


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


# ─────────────────────────────────────────────────────────────────────────
# RETIRED 2026-12-04 — Block A (shoot-off, 9 cells, 3 backbones × 3 train)
# Outcome: wav2vec2-base + ROG_PSM only signal (ρ=0.32 on PS); ρ≈0 on ROG.
# Preserved for reproducibility.
#
# BLOCK_A_BACKBONES = [
#     ("facebook/wav2vec2-base",        "w2v2base"),
#     ("facebook/wav2vec2-xls-r-300m",  "xlsr300m"),
#     ("facebook/w2v-bert-2.0",         "w2vbert2"),
# ]
# BLOCK_A_TRAIN_INPUTS = ["ROG", "PSMATCHED", "ROG_PSM"]
# BLOCK_A_LR = 1e-5
# BLOCK_A_EPOCHS = 10
#
# def block_A():
#     cells = []
#     for backbone, short in BLOCK_A_BACKBONES:
#         for ti in BLOCK_A_TRAIN_INPUTS:
#             tag = (f"A_{short}_{ti}_e{BLOCK_A_EPOCHS}_"
#                    f"lr{_fmt_lr(BLOCK_A_LR)}_s{BASELINE_SEED}")
#             cells.append({
#                 "block": "A", "tag": tag,
#                 "args": [
#                     "--backbone", backbone,
#                     "--train-input", ti,
#                     "--epochs", str(BLOCK_A_EPOCHS),
#                     "--lr", str(BLOCK_A_LR),
#                     "--seed", str(BASELINE_SEED),
#                     "--run-tag", tag,
#                 ],
#             })
#     return cells
#
# ─────────────────────────────────────────────────────────────────────────
# RETIRED 2026-12-05 — Block B (w2v-bert rerun + LR grid, 8 cells)
# Outcome: xls-r-300m peaked at ρ=0.087 on ROG @ lr3e-5; wav2vec2-base at
# higher LR got worse. wav2vec2 family's ceiling, not an LR issue — pivot
# to emotion-primed backbones in Block C.
# Preserved for reproducibility.
#
# BLOCK_B_EPOCHS = 20
# BLOCK_B_LR_GRID = [3e-5, 5e-5, 1e-4]
#
# def block_B():
#     cells = []
#     # B1 — w2v-bert reruns at Block-A recipe (profile fixes OOM).
#     for ti in ("PSMATCHED", "ROG_PSM"):
#         tag = (f"B1_w2vbert2_{ti}_e{BLOCK_A_EPOCHS}_"
#                f"lr{_fmt_lr(BLOCK_A_LR)}_s{BASELINE_SEED}")
#         cells.append({
#             "block": "B", "tag": tag,
#             "args": [
#                 "--backbone", "facebook/w2v-bert-2.0",
#                 "--train-input", ti,
#                 "--epochs", str(BLOCK_A_EPOCHS),
#                 "--lr", str(BLOCK_A_LR),
#                 "--seed", str(BASELINE_SEED),
#                 "--run-tag", tag,
#             ],
#         })
#     # B2 — xls-r-300m × LR grid × 20 epochs on ROG_PSM.
#     for lr in BLOCK_B_LR_GRID:
#         tag = (f"B2_xlsr300m_ROG_PSM_e{BLOCK_B_EPOCHS}_"
#                f"lr{_fmt_lr(lr)}_s{BASELINE_SEED}")
#         cells.append({
#             "block": "B", "tag": tag,
#             "args": [
#                 "--backbone", "facebook/wav2vec2-xls-r-300m",
#                 "--train-input", "ROG_PSM",
#                 "--epochs", str(BLOCK_B_EPOCHS),
#                 "--lr", str(lr),
#                 "--seed", str(BASELINE_SEED),
#                 "--run-tag", tag,
#             ],
#         })
#     # B3 — wav2vec2-base × LR grid × 20 epochs on ROG_PSM.
#     for lr in BLOCK_B_LR_GRID:
#         tag = (f"B3_w2v2base_ROG_PSM_e{BLOCK_B_EPOCHS}_"
#                f"lr{_fmt_lr(lr)}_s{BASELINE_SEED}")
#         cells.append({
#             "block": "B", "tag": tag,
#             "args": [
#                 "--backbone", "facebook/wav2vec2-base",
#                 "--train-input", "ROG_PSM",
#                 "--epochs", str(BLOCK_B_EPOCHS),
#                 "--lr", str(lr),
#                 "--seed", str(BASELINE_SEED),
#                 "--run-tag", tag,
#             ],
#         })
#     return cells
#
# ─────────────────────────────────────────────────────────────────────────

# Block C — Wagner et al. 2022 dimensional-SER recipe (CCC loss + freeze
# CNN frontend + lr=1e-4). Rationale: Blocks A/B showed wav2vec2 family
# can't find Slovenian parliamentary sentiment with MSE loss + standard
# fine-tune (peak ρ=0.087 on ROG, mean-collapse in most cells). Edison
# lit sweep (misc/edison_lit_agent_response_05dec2026.md) names CCC loss
# as the standard fix for the collapse pattern. Block C has three tiers:
#
#   C1-3  AB-top backbones rewound with Wagner recipe (cheap, fast diag)
#   C4-8  New emotion-primed backbones at the Wagner recipe (main plan)
#   C9    MSE control on the expected winner (loss contribution isolated)
#   C10-12 Longer (e20) on the three most-promising emotion-primed picks
#
# 12 cells, estimated ~15–16 h wall.
BLOCK_C_LR = 1e-4
BLOCK_C_SEED = BASELINE_SEED

# C1-3 — AB rewinds at the Wagner recipe.
BLOCK_C_AB_REWINDS = [
    ("facebook/wav2vec2-base",        "w2v2base"),
    ("facebook/wav2vec2-xls-r-300m",  "xlsr300m"),
    ("facebook/w2v-bert-2.0",         "w2vbert2"),
]

# C4-8 — New emotion/paralinguistic-primed backbones.
BLOCK_C_NEW_BACKBONES = [
    ("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "audVAD"),
    ("superb/hubert-large-superb-er",                         "hubertLer"),
    ("microsoft/wavlm-large",                                 "wavlmL"),
    ("superb/wav2vec2-base-superb-er",                        "w2v2ber"),
    ("classla/wav2vecbert2-filledPause",                      "wbfpSL"),
]

# C10-12 — Deeper (20-epoch) runs on the three expected top picks from C4-8.
BLOCK_C_DEEPER_BACKBONES = [
    ("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "audVAD"),
    ("superb/hubert-large-superb-er",                         "hubertLer"),
    ("microsoft/wavlm-large",                                 "wavlmL"),
]


def _wagner_cell(backbone, short, tier, epochs, loss="ccc"):
    loss_tag = loss  # "ccc" or "mse"
    tag = (f"{tier}_{short}_ROG_PSM_e{epochs}_"
           f"lr{_fmt_lr(BLOCK_C_LR)}_{loss_tag}_freezefe_s{BLOCK_C_SEED}")
    return {
        "block": "C", "tag": tag,
        "args": [
            "--backbone", backbone,
            "--train-input", "ROG_PSM",
            "--epochs", str(epochs),
            "--lr", str(BLOCK_C_LR),
            "--seed", str(BLOCK_C_SEED),
            "--loss", loss,
            "--freeze-feature-extractor",
            "--run-tag", tag,
        ],
    }


def block_C():
    cells = []
    # C1-3 — AB rewinds at Wagner recipe (fast; small models first).
    for bb, short in BLOCK_C_AB_REWINDS:
        cells.append(_wagner_cell(bb, short, "C1", epochs=10))
    # C4-8 — New emotion-primed backbones.
    for bb, short in BLOCK_C_NEW_BACKBONES:
        cells.append(_wagner_cell(bb, short, "C2", epochs=10))
    # C9 — MSE control on audeering (loss ablation, isolates CCC contribution).
    cells.append(_wagner_cell(
        "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
        "audVAD", "C3", epochs=10, loss="mse",
    ))
    # C10-12 — Deeper (e20) on the three expected top picks.
    for bb, short in BLOCK_C_DEEPER_BACKBONES:
        cells.append(_wagner_cell(bb, short, "C4", epochs=20))
    return cells


BLOCKS = {
    "C": block_C,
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

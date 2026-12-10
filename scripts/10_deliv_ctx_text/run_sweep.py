#!/usr/bin/env python3
"""Deliverable sweep for the SEP-context variant of xlm-r-rogsent-si.

Only the active block lives in `BLOCKS`. Retired blocks stay in this file
as commented-out `def block_X(): ...` definitions, with a `# RETIRED
YYYY-MM-DD` header and a one-line outcome, so the full arc of what was tried
is readable from this file alone.

Active block: G — final W-ceiling push + W=80 noise bar + PSM-CTX pilot.
Two parts, run in order via --parts (default: all):
  G1 = W-ceiling push — W=100 (max_length 384) + W=120 (max_length 512) at e4 s42
  G2 = W=80 noise bar — seeds 1337, 2024 at e4 (max_length 320)

Every cell in Block G soft-swaps `parlaspeech_matched` to its
`_ctxw{W}_sep` sibling if the PSM CTX JSONL exists; otherwise eval stays on
bare PSM and the cell logs the fallback. Build the PSM CTX files first with
`prep_psm_context_sep.py --W {80,100,120}` to activate the swap.

Usage (from repo root, on remote):
  python3 scripts/10_deliv_ctx_text/run_sweep.py --dry-run
  python3 scripts/10_deliv_ctx_text/run_sweep.py --gpu 4
  python3 scripts/10_deliv_ctx_text/run_sweep.py --parts G1 --gpu 4
  python3 scripts/10_deliv_ctx_text/run_sweep.py --parts G2 --gpu 4

G1 needs ROG CTX for W=100, W=120 (gold + asr). G2 needs W=80 (gold + asr,
already built from Block F1). Pre-flight prints the prep commands for the
missing ones. PSM CTX is checked SEPARATELY — if missing, the sweep runs
but logs that PSM eval stays bare.

Outputs land under runs_10/sweep_<stamp>/; combined log at sweep.log.

RUN LOG (append-only):

  Pre-blocks (2026-12-08) — first flat sweep, 3 cells
    (ctxw{10,20,30}_sep at e4/lr8e-6/s42). Output:
    runs_10/sweep_20261208_130317/. Outcome: F1_3 dropped on every ROG
    eval set, same shape as the earlier [SPK*] W>0 sweep. Looked like a
    null result — but turned out to be a train/test input mismatch bug:
    training read the _sep JSONLs, eval read the bare JSONLs. The model
    was trained on `A: tgt</s>prev</s>next…` strings and tested on bare
    utterances. Sweep invalidated; hypothesis could not be falsified.

  Pre-blocks (2026-12-09) — second flat sweep, 3 cells, BUG FIXED.
    Added CTX_EVAL_OVERRIDES to finetune.py so training on
    GOLD_CTXW{W}_SEP auto-swaps the three ROG eval sources to their
    _ctxw{W}_sep siblings. Output: runs_10/sweep_20261209_145801/.
    Outcome: HYPOTHESIS CONFIRMED on every ROG column, decisively.
    F1_3 vs the W=0 baseline (s42):
      ROG-gold-full +0.105..+0.145  (W=30 best at 0.632 vs 0.487)
      ROG-gold-2s   +0.051..+0.086  (W=30 best at 0.677 vs 0.591)
      ROG-asr-full  +0.077..+0.080  (W=30 best at 0.547 vs 0.467)
    ρ on ROG-gold-full nearly doubles: 0.255 -> 0.489..0.491. Monotonic
    lift W=10 -> W=30 on most columns suggests we haven't hit the W
    ceiling. W=30 is the tentative champion (best on 4/5 F1_3 columns).
    ParlaSent and PSM *bare* F1_3 drop -0.04..-0.12 — model is
    specialized on the CTX input format; not a regression for
    deployment on CTX-rendered dialog.

  Block E — queued 2026-12-09, 6 cells, 1h52m wall. Output:
    runs_10/sweep_20261209_163112/.
    E1 noise bar (W=30 e4 × seeds 1337, 2024) SUCCEEDED. Three-seed mean
    (incl. s42 from 2026-12-09): ROG-gold-full F1_3 = 0.602 ± 0.033,
    ROG-asr-full F1_3 = 0.514 ± 0.029. Both well above W=0 baseline
    (0.487 / 0.467). s2024 was the weak seed (0.557 / 0.477) — real
    seed sensitivity; 5-seed noise bar justified (F2 below).
    E2 epoch probe (W=30, e8+e10, s42) SUCCEEDED. e4 is converged:
    e8 and e10 trail e4 by 0.01 on F1_3 and lose 0.01-0.03 on ρ (best-
    epoch restore likely picks ~e3-4). e4 stays the recipe.
    E3 W-ceiling (W=40, W=50) FAILED exit 2 — engine had no
    GOLD_CTXW40_SEP / GOLD_CTXW50_SEP in TRAIN_INPUTS (added here via
    SUPPORTED_CTX_WS). Migrated to Block F1 with W=80 added.

  Block F — queued 2026-12-09, 9 cells. Output:
    runs_10/sweep_20261209_201256/.
    F1 W-ceiling (W={40, 50, 80}): monotonic improvement on ROG-asr-full
      F1_3 continues — 0.547 (W=30) -> 0.550 -> 0.559 -> 0.577. W=80 is
      the current deployment-anchor champion; W ceiling NOT saturated.
      ROG-gold-full F1_3 plateaus around W=50 (0.641).
    F2 5-seed completion (s7, s99 at W=30 e4): combined with s42/1337/2024
      gives a full 5-seed noise bar — ROG-gold-full F1_3 = 0.599 ± 0.032,
      ROG-asr-full F1_3 = 0.519 ± 0.028. ρ is rock-stable across seeds
      (σ ≈ 0.01) — F1_3 variance is about threshold placement, ranking
      quality is tight.
    F3 LR probe (lr ∈ {4e-6, 1.6e-5} at W=30 s42): all three LRs within
      0.003 F1_3 of each other. 8e-6 stays.
    F4 Short-window (W={3, 5} s42): W=3 worse than W=30 by 0.06 F1_3 on
      gold-full; W=5 matches W=30 on asr-full but loses 0.04 on ρ. Longer
      context is genuinely better, not noise-averaging.

  Block G — queued 2026-12-09, 4 cells, ~4-5 h total on a single H100.
    G1 W-ceiling push: W={100 @ max_length=384, 120 @ max_length=512} e4
      lr8e-6 s42. Tests whether F1 W=80's lead continues or saturates.
      max_length bumped so the tokenizer doesn't truncate the longer
      windows (W=100 ~ 300 tokens, W=120 ~ 430 tokens).
    G2 W=80 noise bar: W=80 e4 lr8e-6 × seeds {1337, 2024}. Combined
      with F1 s42 gives a 3-seed noise bar for the deployment-anchor
      candidate. If W=80 holds across seeds AND G1 doesn't beat it,
      W=80 becomes the publishable champion.
    Side benefit: Block G is the first run that can actually use the
    PSM-CTX soft swap. If the user builds parlaspeech_v4_si_matched_
    to_rog_ctxw{80,100,120}_sep.jsonl first, the eval column for
    parlaspeech_matched also gets CTX-rendered input — otherwise it
    falls back to bare with a log note.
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
RUNS_DIR = ROOT / "runs_10"

STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

BACKBONE = "classla/xlm-r-parlasent"
LR = 8e-6
BASELINE_SEED = 42
MAX_LENGTH = 320   # covers W<=50 (word accumulator; ~160 tokens for Slovenian)


# ─── RETIRED 2026-12-09 ─────────────────────────────────────────────────────
# Block E — champion-W selection + variance + W-ceiling probe.
#   E1 (noise bar W=30 seeds 1337/2024) OK; E2 (epoch probe e8/e10) OK;
#   E3 (W-ceiling 40/50) FAILED exit 2 due to engine registration gap.
#   See RUN LOG header for the per-part outcome; the W=40/50 cells live
#   on in Block F1.
#
# BLOCK_E1_CHAMPION_W = 30
# BLOCK_E1_EPOCHS     = 4
# BLOCK_E1_SEEDS      = [1337, 2024]
# BLOCK_E2_CHAMPION_W = 30
# BLOCK_E2_SEED       = BASELINE_SEED
# BLOCK_E2_EPOCHS     = [8, 10]
# BLOCK_E3_WS         = [40, 50]
# BLOCK_E3_EPOCHS     = 4
# BLOCK_E3_SEED       = BASELINE_SEED
#
# def block_E1_noisebar():
#     return [_ctx_cell(BLOCK_E1_CHAMPION_W, BLOCK_E1_EPOCHS, s, "E1")
#             for s in BLOCK_E1_SEEDS]
#
# def block_E2_epochprobe():
#     return [_ctx_cell(BLOCK_E2_CHAMPION_W, e, BLOCK_E2_SEED, "E2")
#             for e in BLOCK_E2_EPOCHS]
#
# def block_E3_wceiling():
#     return [_ctx_cell(W, BLOCK_E3_EPOCHS, BLOCK_E3_SEED, "E3")
#             for W in BLOCK_E3_WS]
#
# def block_E(parts):
#     cells = []
#     if "E1" in parts: cells.extend(block_E1_noisebar())
#     if "E2" in parts: cells.extend(block_E2_epochprobe())
#     if "E3" in parts: cells.extend(block_E3_wceiling())
#     return cells
# ─────────────────────────────────────────────────────────────────────────────


# ─── RETIRED 2026-12-09 ─────────────────────────────────────────────────────
# Block F — W-ceiling continuation + 5-seed completion + LR probe +
#           short-window probe. See RUN LOG header for per-part outcomes.
#
# BLOCK_F1_WS           = [40, 50, 80]
# BLOCK_F1_EPOCHS       = 4
# BLOCK_F1_SEED         = BASELINE_SEED
# BLOCK_F2_CHAMPION_W   = 30
# BLOCK_F2_EPOCHS       = 4
# BLOCK_F2_SEEDS_EXTRA  = [7, 99]
# BLOCK_F3_CHAMPION_W   = 30
# BLOCK_F3_EPOCHS       = 4
# BLOCK_F3_SEED         = BASELINE_SEED
# BLOCK_F3_LRS          = [4e-6, 1.6e-5]
# BLOCK_F4_WS           = [3, 5]
# BLOCK_F4_EPOCHS       = 4
# BLOCK_F4_SEED         = BASELINE_SEED
#
# def block_F1_wceiling():
#     return [_ctx_cell(W, BLOCK_F1_EPOCHS, BLOCK_F1_SEED, "F1")
#             for W in BLOCK_F1_WS]
#
# def block_F2_5seed():
#     return [_ctx_cell(BLOCK_F2_CHAMPION_W, BLOCK_F2_EPOCHS, s, "F2")
#             for s in BLOCK_F2_SEEDS_EXTRA]
#
# def block_F3_lrprobe():
#     return [_ctx_cell(BLOCK_F3_CHAMPION_W, BLOCK_F3_EPOCHS,
#                       BLOCK_F3_SEED, "F3", lr=lr)
#             for lr in BLOCK_F3_LRS]
#
# def block_F4_shortw():
#     return [_ctx_cell(W, BLOCK_F4_EPOCHS, BLOCK_F4_SEED, "F4")
#             for W in BLOCK_F4_WS]
#
# def block_F(parts):
#     cells = []
#     if "F1" in parts: cells.extend(block_F1_wceiling())
#     if "F2" in parts: cells.extend(block_F2_5seed())
#     if "F3" in parts: cells.extend(block_F3_lrprobe())
#     if "F4" in parts: cells.extend(block_F4_shortw())
#     return cells
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Block G — final W-ceiling push + W=80 noise bar.
# ─────────────────────────────────────────────────────────────────────────────

# G1: push W beyond Block F's 80. Each cell gets its own max_length so the
# tokenizer doesn't quietly truncate the longer windows.
#   W=100: word accumulator up to ~110-130 words/side = ~200-260 words total
#          + target ≈ 300-400 tokens Slovenian. max_length=384 fits comfortably.
#   W=120: up to ~130-150 words/side ≈ 350-450 tokens. max_length=512 needed.
BLOCK_G1_W_MAXLEN   = [(100, 384), (120, 512)]
BLOCK_G1_EPOCHS     = 4
BLOCK_G1_SEED       = BASELINE_SEED

# G2: W=80 noise bar. F1 gave us the s42 cell; this adds the other 2 seeds
# of the 3-seed noise bar (we're not aiming for a full 5-seed on W=80, just
# enough variance to defend the W=80 candidate against seed luck).
# max_length matches F1's W=80 cell (320) for apples-to-apples.
BLOCK_G2_CHAMPION_W = 80
BLOCK_G2_EPOCHS     = 4
BLOCK_G2_SEEDS      = [1337, 2024]
BLOCK_G2_MAXLEN     = MAX_LENGTH   # 320


def _ctx_cell(W, epochs, seed, part, lr=LR, max_length=MAX_LENGTH):
    lr_tag = f"{lr:g}".replace("e-0", "e-")
    tag = f"{part}_parlasent_GOLD_ctxw{W}_sep_e{epochs}_lr{lr_tag}_s{seed}"
    return {
        "block": "G", "part": part, "tag": tag,
        "args": [
            "--backbone", BACKBONE,
            "--train-input", f"GOLD_CTXW{W}_SEP",
            "--epochs", str(epochs),
            "--lr", str(lr),
            "--seed", str(seed),
            "--max-length", str(max_length),
            "--run-tag", tag,
        ],
    }


def block_G1_wpush():
    return [_ctx_cell(W, BLOCK_G1_EPOCHS, BLOCK_G1_SEED, "G1", max_length=ml)
            for W, ml in BLOCK_G1_W_MAXLEN]


def block_G2_w80noise():
    return [_ctx_cell(BLOCK_G2_CHAMPION_W, BLOCK_G2_EPOCHS, s, "G2",
                      max_length=BLOCK_G2_MAXLEN)
            for s in BLOCK_G2_SEEDS]


def block_G(parts):
    """Compose Block G from the requested parts (ordered G1 -> G2)."""
    cells = []
    if "G1" in parts: cells.extend(block_G1_wpush())
    if "G2" in parts: cells.extend(block_G2_w80noise())
    return cells


BLOCKS = {
    "G": block_G,
}
ALL_PARTS = ["G1", "G2"]


# ─────────────────────────────────────────────────────────────────────────────
# Data presence — every W that gets trained needs BOTH gold and ASR _sep
# JSONLs (gold for training + ROG-gold eval override; ASR for the
# ROG-asr-full eval override).
# ─────────────────────────────────────────────────────────────────────────────

def _required_ws(parts):
    ws = set()
    if "G1" in parts: ws.update(W for W, _ in BLOCK_G1_W_MAXLEN)
    if "G2" in parts: ws.add(BLOCK_G2_CHAMPION_W)
    return sorted(ws)


def _optional_psm_ws(parts):
    """Ws for which the PSM CTX JSONL would be used IF built. Checked
    separately — missing PSM CTX is a soft fallback, not a blocker."""
    return _required_ws(parts)


def _check_data_present(parts):
    missing = []
    for W in _required_ws(parts):
        gold = ROOT / "data" / f"rog_dialog_v2_instance_ctxw{W}_sep.jsonl"
        asr  = ROOT / "data" / f"rog_dialog_v2_instance_ASR_ctxw{W}_sep.jsonl"
        for p in (gold, asr):
            if not p.exists():
                missing.append((W, p.relative_to(ROOT)))
    return missing


# ─────────────────────────────────────────────────────────────────────────────
# Runner plumbing
# ─────────────────────────────────────────────────────────────────────────────

class Tee:
    def __init__(self, *streams): self.streams = streams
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
                    help="Value for CUDA_VISIBLE_DEVICES (e.g. 4). Default: inherit env.")
    ap.add_argument("--parts", nargs="*", default=ALL_PARTS, choices=ALL_PARTS,
                    help=f"Subset of the active block to run. Default: all ({ALL_PARTS}).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the cell list and exit without running anything.")
    ap.add_argument("--out", default=None,
                    help="Override sweep output dir (default: runs_10/sweep_<stamp>).")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (RUNS_DIR / f"sweep_{STAMP}")
    log_path = out_dir / "sweep.log"
    cells = BLOCKS["G"](args.parts)

    missing = _check_data_present(args.parts)
    if missing:
        print("Missing REQUIRED SEP-context JSONLs (ROG gold + ASR):")
        for W, p in missing:
            print(f"  - W={W}  {p}")
        print("Build them with:")
        for W in sorted({w for w, _ in missing}):
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W {W}")
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W {W} --corpus asr")
        if not args.dry_run:
            return 2

    # PSM CTX is OPTIONAL — missing files trigger soft fallback at eval time,
    # but we surface the gap here so the user can choose to build them first
    # and get CTX PSM numbers in this sweep.
    psm_missing = []
    for W in _optional_psm_ws(args.parts):
        p = ROOT / "data" / f"parlaspeech_v4_si_matched_to_rog_ctxw{W}_sep.jsonl"
        if not p.exists():
            psm_missing.append((W, p.relative_to(ROOT)))
    if psm_missing:
        print("Optional PSM-CTX JSONLs not built (soft fallback will trigger):")
        for W, p in psm_missing:
            print(f"  - W={W}  {p}")
        print("Build them with (needs the PS-full parent corpus):")
        for W in sorted({w for w, _ in psm_missing}):
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_psm_context_sep.py --W {W}")

    if args.dry_run:
        print(f"[dry-run] sweep root: {out_dir}")
        print(f"[dry-run] parts: {args.parts}")
        print(f"[dry-run] {len(cells)} cells:")
        for c in cells:
            print(f"  - [{c['part']}] {c['tag']}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with tee_to(log_path):
        t0 = dt.datetime.now()
        print(f"Block G sweep — start {t0.isoformat()}")
        print(f"  engine : {ENGINE.relative_to(ROOT)}")
        print(f"  root   : {out_dir}")
        print(f"  log    : {log_path}")
        print(f"  parts  : {args.parts}")
        print(f"  cells  : {len(cells)}")
        print()

        failed = []
        for i, c in enumerate(cells, 1):
            print("=" * 72)
            print(f"[{i:2d}/{len(cells)}] block {c['block']}/{c['part']} · {c['tag']}")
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

        # Auto-run analyze_sweep.py on this sweep's output so the user never
        # has to kick it off manually. Best-effort — if it fails or finds no
        # analyzable cells, the sweep itself still counts as finished. Runs
        # inside tee_to so the analyzer's output lands in sweep.log too.
        analyzer = HERE / "analyze_sweep.py"
        if analyzer.exists():
            print()
            print(f"Running analyze_sweep.py on {out_dir.relative_to(ROOT)} ...")
            try:
                rc = subprocess.run([sys.executable, str(analyzer), str(out_dir)],
                                    check=False).returncode
                if rc != 0:
                    print(f"  [warn] analyze_sweep.py exited {rc} — "
                          f"re-run manually: python3 {analyzer.relative_to(ROOT)} "
                          f"{out_dir.relative_to(ROOT)}")
                else:
                    print(f"  report at {(out_dir / '_report' / 'summary.md').relative_to(ROOT)}")
            except Exception as e:
                print(f"  [warn] auto-analyze failed: {e!r}")

        if failed:
            return 1
        print("All cells OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

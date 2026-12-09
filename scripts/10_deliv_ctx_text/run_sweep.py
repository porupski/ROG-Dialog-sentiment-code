#!/usr/bin/env python3
"""Deliverable sweep for the SEP-context variant of xlm-r-rogsent-si.

Only the active block lives in `BLOCKS`. Retired blocks stay in this file
as commented-out `def block_X(): ...` definitions, with a `# RETIRED
YYYY-MM-DD` header and a one-line outcome, so the full arc of what was tried
is readable from this file alone.

Active block: E — champion-W selection + variance + W-ceiling probe. Three
parts, run in order via --parts (default: all three):
  E1 = noise bar on W=30 (seeds 1337, 2024 at e4)
  E2 = epoch probe on W=30 (e8, e10 at seed 42)
  E3 = W-ceiling probe (W=40, W=50 at e4 seed 42)

Usage (from repo root, on remote):
  python3 scripts/10_deliv_ctx_text/run_sweep.py --dry-run
  python3 scripts/10_deliv_ctx_text/run_sweep.py --gpu 4
  python3 scripts/10_deliv_ctx_text/run_sweep.py --parts E1 --gpu 4
  python3 scripts/10_deliv_ctx_text/run_sweep.py --parts E1 E2 --gpu 4

E3 needs the W=40 and W=50 SEP JSONLs built first (both gold and asr); the
pre-flight check prints the four prep commands if any are missing.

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

  Block E — queued 2026-12-09, 6 cells, ~5-6 h total on a single H100.
    E1 (2 cells, ~1.5 h): noise bar — W=30 e4 lr8e-6 × seeds {1337, 2024}.
      Confirms the W=30 win across seeds, defends it against a seed-42 fluke.
    E2 (2 cells, ~2.5 h): epoch probe — W=30 lr8e-6 s42 × epochs {8, 10}.
      Tests whether e4 is leaving lift on the table now that the input
      format is new (max_length 320, model has to re-learn the structure).
    E3 (2 cells, ~1.5 h): W-ceiling — W={40, 50} e4 lr8e-6 s42.
      Monotonic W=10->30 trend might extend; W=40/50 tests whether we're
      still gaining or if W=30 was the knee. Uses the same max_length=320.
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


# ─────────────────────────────────────────────────────────────────────────────
# Block E — champion-W selection + variance + W-ceiling probe.
# ─────────────────────────────────────────────────────────────────────────────

# E1: noise bar for the champion W (W=30) at the base recipe.
BLOCK_E1_CHAMPION_W = 30
BLOCK_E1_EPOCHS     = 4
BLOCK_E1_SEEDS      = [1337, 2024]

# E2: epoch probe on the champion W at the base seed.
BLOCK_E2_CHAMPION_W = 30
BLOCK_E2_SEED       = BASELINE_SEED
BLOCK_E2_EPOCHS     = [8, 10]

# E3: W-ceiling probe. Monotonic W=10->30 in the 2026-12-09 sweep suggests
# more context may still help. Re-use the base recipe and seed so these are
# comparable to the 2026-12-09 cells.
BLOCK_E3_WS         = [40, 50]
BLOCK_E3_EPOCHS     = 4
BLOCK_E3_SEED       = BASELINE_SEED


def _ctx_cell(W, epochs, seed, part):
    tag = f"{part}_parlasent_GOLD_ctxw{W}_sep_e{epochs}_lr8e-6_s{seed}"
    return {
        "block": "E", "part": part, "tag": tag,
        "args": [
            "--backbone", BACKBONE,
            "--train-input", f"GOLD_CTXW{W}_SEP",
            "--epochs", str(epochs),
            "--lr", str(LR),
            "--seed", str(seed),
            "--max-length", str(MAX_LENGTH),
            "--run-tag", tag,
        ],
    }


def block_E1_noisebar():
    return [_ctx_cell(BLOCK_E1_CHAMPION_W, BLOCK_E1_EPOCHS, s, "E1")
            for s in BLOCK_E1_SEEDS]


def block_E2_epochprobe():
    return [_ctx_cell(BLOCK_E2_CHAMPION_W, e, BLOCK_E2_SEED, "E2")
            for e in BLOCK_E2_EPOCHS]


def block_E3_wceiling():
    return [_ctx_cell(W, BLOCK_E3_EPOCHS, BLOCK_E3_SEED, "E3")
            for W in BLOCK_E3_WS]


def block_E(parts):
    """Compose Block E from the requested parts (ordered E1 -> E2 -> E3)."""
    cells = []
    if "E1" in parts: cells.extend(block_E1_noisebar())
    if "E2" in parts: cells.extend(block_E2_epochprobe())
    if "E3" in parts: cells.extend(block_E3_wceiling())
    return cells


BLOCKS = {
    "E": block_E,
}
ALL_PARTS = ["E1", "E2", "E3"]


# ─────────────────────────────────────────────────────────────────────────────
# Data presence — every W that gets trained needs BOTH gold and ASR _sep
# JSONLs (gold for training + ROG-gold eval override; ASR for the
# ROG-asr-full eval override).
# ─────────────────────────────────────────────────────────────────────────────

def _required_ws(parts):
    ws = set()
    if "E1" in parts: ws.add(BLOCK_E1_CHAMPION_W)
    if "E2" in parts: ws.add(BLOCK_E2_CHAMPION_W)
    if "E3" in parts: ws.update(BLOCK_E3_WS)
    return sorted(ws)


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
                    help=f"Subset of block E to run. Default: all ({ALL_PARTS}).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the cell list and exit without running anything.")
    ap.add_argument("--out", default=None,
                    help="Override sweep output dir (default: runs_10/sweep_<stamp>).")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (RUNS_DIR / f"sweep_{STAMP}")
    log_path = out_dir / "sweep.log"
    cells = BLOCKS["E"](args.parts)

    missing = _check_data_present(args.parts)
    if missing:
        print("Missing SEP-context JSONLs for the requested parts:")
        for W, p in missing:
            print(f"  - W={W}  {p}")
        print("Build them with:")
        for W in sorted({w for w, _ in missing}):
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W {W}")
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W {W} --corpus asr")
        if not args.dry_run:
            return 2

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
        print(f"Block E sweep — start {t0.isoformat()}")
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
            return 1
        print("All cells OK.")
        print()
        print("Next: `python3 scripts/10_deliv_ctx_text/analyze_sweep.py "
              f"{out_dir.relative_to(ROOT)}` — report Δ vs the 2026-12-09 "
              "s42 reference cell (runs_10/sweep_20261209_145801/"
              "07_parlasent_GOLD_ctxw30_sep_e4_lr8e-6_s42/).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

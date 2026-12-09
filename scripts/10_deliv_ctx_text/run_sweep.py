#!/usr/bin/env python3
"""SEP-context sweep — retry the 8_deliv ctx ablation with </s>-separated turns.

Context: sweep 3 under scripts/8_deliv_finetune_text/ fine-tuned the champion
recipe on gold ROG with context windows rendered as

    [SPK1] prev. [SPK2] prev. [SPK1] target [TARGET] [SPK2] next.

Those `[SPK*]` / `[TARGET]` literal strings tokenize into 3-4 unseen subword
IDs each, and the resulting cells lost F1_3 vs W=0 on every eval set — but
Spearman on ParlaSent rose monotonically. The context signal was reaching the
model; the decision boundary was being distorted by the junk markers.

This sweep retries the same three Ws using XLM-R's native sep_token (</s>) as
the turn separator and a single ASCII speaker prefix on the target line
(A:/B:/...). Everything else is held fixed:

  - backbone : classla/xlm-r-parlasent
  - recipe   : e4 / lr=8e-6 / seed=42
  - max_len  : 320 (same as sweep 3)
  - eval     : the five fixed eval sets

Cells (all step 7):
  07_parlasent_GOLD_ctxw10_sep_e4_lr8e-6_s42
  07_parlasent_GOLD_ctxw20_sep_e4_lr8e-6_s42
  07_parlasent_GOLD_ctxw30_sep_e4_lr8e-6_s42

Prerequisite data (run once, before this sweep). Both gold AND ASR SEP corpora
are required: each W cell evaluates on rog_dia_full_ctxw{W}_sep (gold),
rog_dia_2s_ctxw{W}_sep (gold, filtered to 2–20 s), AND
rog_dia_full_asr_ctxw{W}_sep (ASR) via the CTX_EVAL_OVERRIDES table in
finetune.py. ParlaSent-test and ParlaSpeech-matched stay bare at eval time
(no SEP corpus built for them).

  # Gold
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 10
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 20
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 30

  # ASR
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 10 --corpus asr
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 20 --corpus asr
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 30 --corpus asr

Hypothesis-confirmation rule (from the handover):
  - F1_3 on ROG-asr-full stops decreasing with W (ideally lifts).
  - ρ on ParlaSent lift (currently 0.668 -> 0.735 at W=20) survives.
  If both, pick the winning W, noise-bar across seeds, then train the
  publishable checkpoint with --keep-model and publish alongside
  xlm-r-rogsent-si as xlm-r-rogsent-si-ctx.

Usage:
  python3 scripts/10_deliv_ctx_text/run_sweep.py --gpu 4
  python3 scripts/10_deliv_ctx_text/run_sweep.py --dry-run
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
EPOCHS = 4
LR = 8e-6
SEED = 42
MAX_LENGTH = 320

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
        tag = f"07_parlasent_GOLD_ctxw{W}_sep_e{EPOCHS}_lr8e-6_s{SEED}"
        cells.append({
            "step": "7",
            "tag": tag,
            "args": [
                "--backbone", BACKBONE,
                "--train-input", f"GOLD_CTXW{W}_SEP",
                "--epochs", str(EPOCHS),
                "--lr", str(LR),
                "--seed", str(SEED),
                "--max-length", str(MAX_LENGTH),
                "--run-tag", tag,
            ],
        })
    return cells


def _check_data_present():
    missing = []
    for W in CONTEXT_WS:
        gold = ROOT / "data" / f"rog_dialog_v2_instance_ctxw{W}_sep.jsonl"
        asr  = ROOT / "data" / f"rog_dialog_v2_instance_ASR_ctxw{W}_sep.jsonl"
        for p in (gold, asr):
            if not p.exists():
                missing.append(p.relative_to(ROOT))
    return missing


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
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the cell list and exit without running anything.")
    ap.add_argument("--out", default=None,
                    help="Override sweep output dir (default: runs_10/sweep_<stamp>).")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else (RUNS_DIR / f"sweep_{STAMP}")
    log_path = out_dir / "sweep.log"
    cells = build_cell_list()

    missing = _check_data_present()
    if missing:
        print("Missing SEP-context JSONLs:")
        for p in missing:
            print(f"  - {p}")
        print("Build them with:")
        for W in CONTEXT_WS:
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W {W}")
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W {W} --corpus asr")
        if not args.dry_run:
            return 2

    if args.dry_run:
        print(f"[dry-run] sweep root: {out_dir}")
        print(f"[dry-run] {len(cells)} cells:")
        for c in cells:
            print(f"  - [{c['step']}] {c['tag']}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    with tee_to(log_path):
        t0 = dt.datetime.now()
        print(f"SEP-context sweep — start {t0.isoformat()}")
        print(f"  engine : {ENGINE.relative_to(ROOT)}")
        print(f"  root   : {out_dir}")
        print(f"  log    : {log_path}")
        print(f"  recipe : {BACKBONE} · GOLD_CTXW{{10,20,30}}_SEP · "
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
        print("Next: `python3 scripts/10_deliv_ctx_text/analyze_sweep.py "
              f"{out_dir.relative_to(ROOT)}` — compares the three SEP cells "
              "to the W=0 baseline (runs_8/sweep_20261201_133407/"
              "04_parlasent_GOLD_e4_lr8e-6_s42/) and the [SPK*] W>0 cells "
              "(same sweep, 06_*).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

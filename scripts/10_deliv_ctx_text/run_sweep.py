#!/usr/bin/env python3
"""Deliverable sweep for the PREV-ONLY (causal) context variant of xlm-r-rogsent-ctx-si.

Only the active block lives in `BLOCKS`. Retired blocks stay in this file
as commented-out `def block_X(): ...` definitions, with a `# RETIRED
YYYY-MM-DD` header and a one-line outcome, so the full arc of what was tried
is readable from this file alone.

Active block: I — noise bar for the two causal-CTX finalists (W=40 and
W=100), chosen from Block H1's single-seed sweep. One part:
  I1 = noise bar prev-only — W ∈ {40, 100} × seeds {1337, 2024, 7, 99}
       at e4 lr8e-6 max_length 320. Combined with the s42 cells from
       runs_11/sweep_20261210_161931/ gives a 5-seed noise bar per W
       for the publishable champion pick.

Pre-flight (--dry-run flags missing JSONLs; non-dry fails if ROG prev-only
JSONLs are absent, logs a soft fallback for PSM). Build inputs with:

  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W <N>
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W <N> --corpus asr
  python3 scripts/10_deliv_ctx_text/data_prep/prep_psm_context_prev_sep.py --W <N>  # optional

Usage (from repo root, on remote):
  python3 scripts/10_deliv_ctx_text/run_sweep.py --dry-run
  python3 scripts/10_deliv_ctx_text/run_sweep.py --gpu 4
  python3 scripts/10_deliv_ctx_text/run_sweep.py --gpu 4 --runs-dir runs_11
  python3 scripts/10_deliv_ctx_text/run_sweep.py --gpu 4 --parts H1

Outputs land under <runs-dir>/sweep_<stamp>/ (default runs_11/); combined
log at sweep.log; analyze_sweep.py runs automatically at the end.

RUN LOG (append-only):

  Pre-blocks (2026-12-08) — first flat sweep, 3 cells (SYMMETRIC _sep).
    See runs_10/ archive for full history of blocks E/F/G and the
    symmetric W-ceiling results. Symmetric renderer kept intact but no
    longer the shipped deliverable — look-ahead through next-side turns
    is not available at deployment time. Symmetric W=80 F1_3 lift on
    ROG-asr-full = +0.110 over bare, but that's a CEILING, not a
    product. See runs_10/sweep_20261210_115516/ for the full 3-seed
    symmetric noise bar.

  Block H — queued 2026-12-10, ran as runs_11/sweep_20261210_161931/.
    H1 W-sweep prev-only ({10, 20, 30, 40, 50, 80, 100} @ e4 s42 lr8e-6
      max_length=320) COMPLETE. Champion-by-trend: W=100 (best on
      ROG-gold-full 0.603, ROG-gold-2s 0.658, ROG-asr-full 0.539, PSM
      0.602, and ρ on ROG-asr-full 0.392). Runner-up: W=40 (ROG-asr-full
      0.532, ROG-gold-full 0.588 — within 0.007/0.015 of W=100 on both,
      i.e. inside Block F's seed-σ ≈ 0.028). Prev-only retains ~65-80%
      of the symmetric W=80 lift across ROG columns (symmetric: 0.631 /
      0.681 / 0.577; prev-only: 0.603 / 0.658 / 0.539).

  Block I — queued 2026-12-10. Noise bar for the two finalists.
    I1 W={40, 100} × seeds {1337, 2024, 7, 99} (e4 lr8e-6 max_length=320).
      8 cells, ~6h on one H100. Combined with the W=40 and W=100 s42
      cells from Block H1 gives a 5-seed noise bar per W. Champion is
      whichever W has the higher mean F1_3 on ROG-asr-full (primary dev
      metric) once the σ is accounted for — W=40 preferred on ties
      (smaller context budget, more compact deployment).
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
DEFAULT_RUNS_DIR = ROOT / "runs_11"   # prev-only CTX lives here; runs_10/ stays as symmetric archive

STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

BACKBONE = "classla/xlm-r-parlasent"
LR = 8e-6
BASELINE_SEED = 42
MAX_LENGTH = 320   # prev-only W<=100 fits comfortably in 320 tokens


# ─── RETIRED 2026-12-09 ─────────────────────────────────────────────────────
# Block E — champion-W selection + variance + W-ceiling probe (SYMMETRIC).
#   E1 (noise bar W=30 seeds 1337/2024) OK; E2 (epoch probe e8/e10) OK;
#   E3 (W-ceiling 40/50) FAILED exit 2 due to engine registration gap.
#   See runs_10/ sweeps and this file's git history for the per-part outcome;
#   the W=40/50 cells live on in Block F1.
#
# BLOCK_E1_CHAMPION_W = 30
# BLOCK_E1_EPOCHS     = 4
# BLOCK_E1_SEEDS      = [1337, 2024]
# BLOCK_E2_CHAMPION_W = 30
# BLOCK_E2_SEED       = BASELINE_SEED
# BLOCK_E2_EPOCHS     = [8, 10]
# BLOCK_E3_WS         = [40, 50]
# ─────────────────────────────────────────────────────────────────────────────


# ─── RETIRED 2026-12-09 ─────────────────────────────────────────────────────
# Block F — W-ceiling continuation + 5-seed completion + LR probe +
#           short-window probe. See runs_10/sweep_20261209_201256/ for data.
#
# BLOCK_F1_WS           = [40, 50, 80]
# BLOCK_F2_SEEDS_EXTRA  = [7, 99]
# BLOCK_F3_LRS          = [4e-6, 1.6e-5]
# BLOCK_F4_WS           = [3, 5]
# ─────────────────────────────────────────────────────────────────────────────


# ─── RETIRED 2026-12-10 ─────────────────────────────────────────────────────
# Block G — final SYMMETRIC W-ceiling push + W=80 noise bar.
#   G1 W-ceiling push (W=100 @ max_length=384, W=120 @ max_length=512, e4 s42):
#     ROG-asr-full F1_3: W=80 0.577 -> W=100 0.571 -> W=120 0.528. W=80 held
#     as the symmetric champion.
#   G2 W=80 noise bar (seeds 1337, 2024): 3-seed mean 0.558 ± 0.015 on
#     ROG-asr-full, 0.628 ± 0.008 on ROG-gold-full. Seed-sensitive at F1_3,
#     stable at ρ.
#   Superseded 2026-12-10 by the causal methodology fix: the symmetric runs
#   include look-ahead turns that would not be available at deployment time.
#   The symmetric numbers are now treated as a CEILING, not a deliverable.
#   Block H below rebuilds the sweep with prev-only (causal) context.
#
# BLOCK_G1_W_MAXLEN   = [(100, 384), (120, 512)]
# BLOCK_G1_EPOCHS     = 4
# BLOCK_G1_SEED       = BASELINE_SEED
# BLOCK_G2_CHAMPION_W = 80
# BLOCK_G2_EPOCHS     = 4
# BLOCK_G2_SEEDS      = [1337, 2024]
# BLOCK_G2_MAXLEN     = MAX_LENGTH
# ─────────────────────────────────────────────────────────────────────────────


# ─── RETIRED 2026-12-10 ─────────────────────────────────────────────────────
# Block H — single-seed causal (prev-only) W-sweep. Picked the two finalists
# for Block I's noise bar. Output: runs_11/sweep_20261210_161931/.
#
# BLOCK_H1_WS     = [10, 20, 30, 40, 50, 80, 100]
# BLOCK_H1_EPOCHS = 4
# BLOCK_H1_SEED   = BASELINE_SEED
# BLOCK_H1_MAXLEN = MAX_LENGTH
#
# def block_H1_wsweep_prev():
#     return [_ctx_prev_cell(W, BLOCK_H1_EPOCHS, BLOCK_H1_SEED, "H1",
#                            max_length=BLOCK_H1_MAXLEN)
#             for W in BLOCK_H1_WS]
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Block I — noise bar for the two prev-only finalists (W=40 and W=100).
# Combined with the W=40 and W=100 s42 cells from Block H1 (which stay under
# runs_11/sweep_20261210_161931/) gives a 5-seed noise bar per W.
# ─────────────────────────────────────────────────────────────────────────────

BLOCK_I1_WS         = [40, 100]
BLOCK_I1_EPOCHS     = 4
BLOCK_I1_SEEDS      = [1337, 2024, 7, 99]   # s42 already covered by Block H1
BLOCK_I1_MAXLEN     = MAX_LENGTH


def _ctx_prev_cell(W, epochs, seed, part, lr=LR, max_length=MAX_LENGTH):
    """Generic prev-only cell builder — shared by every block in this file."""
    lr_tag = f"{lr:g}".replace("e-0", "e-")
    tag = f"{part}_parlasent_GOLD_ctxw{W}_prev_sep_e{epochs}_lr{lr_tag}_s{seed}"
    return {
        "block": part[0], "part": part, "tag": tag,
        "args": [
            "--backbone", BACKBONE,
            "--train-input", f"GOLD_CTXW{W}_PREV_SEP",
            "--epochs", str(epochs),
            "--lr", str(lr),
            "--seed", str(seed),
            "--max-length", str(max_length),
            "--run-tag", tag,
        ],
    }


def block_I1_noisebar_prev():
    return [_ctx_prev_cell(W, BLOCK_I1_EPOCHS, seed, "I1",
                           max_length=BLOCK_I1_MAXLEN)
            for W in BLOCK_I1_WS
            for seed in BLOCK_I1_SEEDS]


def block_I(parts):
    cells = []
    if "I1" in parts: cells.extend(block_I1_noisebar_prev())
    return cells


BLOCKS = {
    "I": block_I,
}
ALL_PARTS = ["I1"]


# ─────────────────────────────────────────────────────────────────────────────
# Data presence — every W trained in Block H needs ROG gold + ASR prev-only
# JSONLs. PSM prev-only is OPTIONAL (soft fallback).
# ─────────────────────────────────────────────────────────────────────────────

def _required_ws(parts):
    ws = set()
    if "I1" in parts: ws.update(BLOCK_I1_WS)
    return sorted(ws)


def _optional_psm_ws(parts):
    """Ws for which the PSM prev-only JSONL would be used IF built."""
    return _required_ws(parts)


def _check_data_present(parts):
    missing = []
    for W in _required_ws(parts):
        gold = ROOT / "data" / f"rog_dialog_v2_instance_ctxw{W}_prev_sep.jsonl"
        asr  = ROOT / "data" / f"rog_dialog_v2_instance_ASR_ctxw{W}_prev_sep.jsonl"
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
    ap.add_argument("--runs-dir", default=None,
                    help="Override the sweep's runs root. Default: runs_11/. "
                         "The sweep subdir (sweep_<stamp>/) is appended automatically.")
    ap.add_argument("--out", default=None,
                    help="Override the full sweep output path. Takes precedence over --runs-dir.")
    args = ap.parse_args()

    if args.out:
        out_dir = Path(args.out)
    else:
        runs_dir = Path(args.runs_dir) if args.runs_dir else DEFAULT_RUNS_DIR
        if not runs_dir.is_absolute():
            runs_dir = (ROOT / runs_dir).resolve()
        out_dir = runs_dir / f"sweep_{STAMP}"
    log_path = out_dir / "sweep.log"
    cells = BLOCKS["I"](args.parts)

    missing = _check_data_present(args.parts)
    if missing:
        print("Missing REQUIRED prev-only SEP-context JSONLs (ROG gold + ASR):")
        for W, p in missing:
            print(f"  - W={W}  {p}")
        print("Build them with:")
        for W in sorted({w for w, _ in missing}):
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W {W}")
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W {W} --corpus asr")
        if not args.dry_run:
            return 2

    # PSM prev-only is OPTIONAL — soft fallback to bare if missing.
    psm_missing = []
    for W in _optional_psm_ws(args.parts):
        p = ROOT / "data" / f"parlaspeech_v4_si_matched_to_rog_ctxw{W}_prev_sep.jsonl"
        if not p.exists():
            psm_missing.append((W, p.relative_to(ROOT)))
    if psm_missing:
        print("Optional PSM prev-only JSONLs not built (soft fallback will trigger):")
        for W, p in psm_missing:
            print(f"  - W={W}  {p}")
        print("Build them with (needs the PS-full parent corpus):")
        for W in sorted({w for w, _ in psm_missing}):
            print(f"  python3 scripts/10_deliv_ctx_text/data_prep/prep_psm_context_prev_sep.py --W {W}")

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
        print(f"Block I sweep — start {t0.isoformat()}")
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
        # analyzable cells, the sweep itself still counts as finished.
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

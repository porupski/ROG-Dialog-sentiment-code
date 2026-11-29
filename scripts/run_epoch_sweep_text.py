#!/usr/bin/env python3
"""The last text-local run. Full epoch sweep across the five marathon mixtures.

Usage (from repo root, on remote):
    python3 scripts/run_epoch_sweep_text.py

Scope (xlm-r-parlasent backbone throughout):
  - epochs ∈ {4, 5, 6, 7, 8}
  - seeds ∈ {42, 1337, 2024}
  - mixtures ∈ {R_full, R_full_ctxw10, R_full_ctxw20, R_full_ctxw30, R_full_GA}
  → 5 × 3 × 5 = 75 cells

Why this: the marathon (e=15) showed R_full collapses at long training. The
champion claim (0.487/0.464) comes from a single-seed e=4 cell under the
ParlaSent-paper convention, not an empirical sweep. This sweep closes that gap:
noise bar at e=4, and whether the context + GA lift tracks across epochs.

Per-cell time ≈ 1.5 min × epochs + overhead. Rough total:
  Σe × (seeds × mixes) × (train_rate + overhead)
  ≈ (4+5+6+7+8) × 15 × (~2 min/ep + 3 min overhead)
  ≈ ~12–15 h. Fits a full day of GPU 3.

Outputs: one dir per cell under `runs/finetune_sweep_e<E>_<MIX>_s<SEED>_*`.
Combined log at `runs/epoch_sweep_text_<stamp>.log`.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "scripts" / "4_finetune_text" / "config.json"
RUNNER = ROOT / "scripts" / "4_finetune_text" / "run_matrix.py"
RUNS_DIR = ROOT / "runs"
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH = RUNS_DIR / f"epoch_sweep_text_{STAMP}.log"

GPU = "3"
BACKBONE = "classla/xlm-r-parlasent"
EPOCHS_LIST = [4, 5, 6, 7, 8]
SEEDS = [42, 1337, 2024]
MIXTURES = ["R_full", "R_full_ctxw10", "R_full_ctxw20", "R_full_ctxw30", "R_full_GA"]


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
def tee_to(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("a")
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_out, f)
    sys.stderr = Tee(orig_err, f)
    try:
        yield
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        f.close()


def _load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def _save_config(c: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(c, indent=2) + "\n")


def snapshot_config() -> dict:
    c = _load_config()
    return {
        "seed": c["shared"].get("seed"),
        "overrides": {m: dict(c["mixture_overrides"].get(m, {})) for m in MIXTURES},
    }


def patch_seed(seed: int) -> None:
    c = _load_config()
    c["shared"]["seed"] = seed
    _save_config(c)


def patch_epochs(mixtures: list[str], epochs: int) -> None:
    c = _load_config()
    mo = c.setdefault("mixture_overrides", {})
    for m in mixtures:
        mo.setdefault(m, {})["num_epochs"] = epochs
    _save_config(c)


def restore_config(prev: dict) -> None:
    c = _load_config()
    c["shared"]["seed"] = prev["seed"]
    for m, orig in prev["overrides"].items():
        if orig:
            c["mixture_overrides"][m] = orig
        else:
            c["mixture_overrides"].pop(m, None)
    _save_config(c)


def run_cell(mixtures: list[str], out_tag: str) -> tuple[int, Path]:
    out_dir = RUNS_DIR / f"{out_tag}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    cmd = [
        sys.executable, str(RUNNER),
        "--backbones", BACKBONE,
        "--mixtures", *mixtures,
        "--gpu", GPU,
        "--mode", "full",
        "--out", str(out_dir),
    ]
    print(f"\n$ {' '.join(cmd)}")
    rc = subprocess.run(cmd).returncode
    print(f"-> exit {rc}, out: {out_dir}")
    return rc, out_dir


def all_cells_ok(out_dir: Path) -> bool:
    summary_path = out_dir / "matrix_summary.json"
    if not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text())
    except Exception:
        return False
    cells = summary.get("cells", [])
    if not cells:
        return False
    return all(c.get("status") == "ok" for c in cells)


def main() -> int:
    if not CONFIG_PATH.exists() or not RUNNER.exists():
        sys.exit("error: run from <repo root>/ ; need scripts/4_finetune_text/{config.json,run_matrix.py}.")
    RUNS_DIR.mkdir(exist_ok=True)
    with tee_to(LOG_PATH):
        t0 = dt.datetime.now()
        n_cells = len(EPOCHS_LIST) * len(SEEDS) * len(MIXTURES)
        print(f"Epoch sweep — start {t0.isoformat()}  (log: {LOG_PATH})")
        print(f"  backbone: {BACKBONE}")
        print(f"  epochs:   {EPOCHS_LIST}")
        print(f"  seeds:    {SEEDS}")
        print(f"  mixtures: {MIXTURES}")
        print(f"  total:    {n_cells} cells")

        original = snapshot_config()
        try:
            cell_i = 0
            for ep in EPOCHS_LIST:
                patch_epochs(MIXTURES, ep)
                for seed in SEEDS:
                    patch_seed(seed)
                    print("\n" + "=" * 72)
                    print(f"EPOCH {ep} · seed {seed}  (batch of {len(MIXTURES)} mixtures)")
                    print("=" * 72)
                    rc, out = run_cell(
                        MIXTURES,
                        out_tag=f"finetune_sweep_e{ep}_s{seed}",
                    )
                    cell_i += len(MIXTURES)
                    print(f"[progress] {cell_i}/{n_cells} cells complete")
                    if rc != 0 or not all_cells_ok(out):
                        print(f"  WARN: batch had failures (rc={rc}, cells_ok={all_cells_ok(out)}) — continuing.")
        finally:
            restore_config(original)
            print("\n[config restored to pre-sweep values]")
        t1 = dt.datetime.now()
        print(f"\nAll done. Total wall: {(t1 - t0)}")
        print(f"Logs: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

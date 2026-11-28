#!/usr/bin/env python3
"""Marathon text-sentiment task list. Follows run_overnight_text.py's pattern
(atomic config patching, tee'd log, matrix-summary gating) but targets a ~8 h
GPU-3 slot instead of 3 h.

Usage (from repo root, on remote):
    python3 scripts/run_marathon_text.py

Scope (xlm-r-parlasent backbone throughout; 3 seeds {42, 1337, 2024}; e=15):

  BLOCK A — Champion noise bar at e=15
    R_full × 3 seeds × e=15 = 3 cells · ~75 min
    Extends the overnight {8, 15, 20} grid with a seed-3 bar at the longer
    epoch count. Tells us whether 0.487 gold / 0.464 ASR is a seed artefact.

  BLOCK B — Context-window sweep at e=15
    R_full_ctxw{10, 20, 30} × 3 seeds × e=15 = 9 cells · ~4.5 h
    The local-text analogue of the Flash W-sweep in Chapter 2. Does rendering
    multi-turn [SPK*] / [TARGET] context lift the local F1_3 the way it lifts
    Flash's?

  BLOCK C — Gold+ASR augmentation at e=15
    R_full_GA × 3 seeds × e=15 = 3 cells · ~2.5 h (train is ~2× R_full)
    Cheapest augmentation: each ROG utterance seen twice (gold + Chirp-3)
    with identical label. Does it lift the 0.464 ASR number toward 0.487 gold?

Total ≈ 8 h.

SloBERTa stays skipped (tokenizer bug, see overnight_text.py docstring).

Outputs: one directory per cell under `runs/finetune_marathon_*`. Combined log
at `runs/marathon_text_<stamp>.log`.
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
LOG_PATH = RUNS_DIR / f"marathon_text_{STAMP}.log"

GPU = "3"
BACKBONE = "classla/xlm-r-parlasent"
SEEDS = [42, 1337, 2024]
EPOCHS = 15

BLOCK_A_MIX = ["R_full"]
BLOCK_B_MIXES = ["R_full_ctxw10", "R_full_ctxw20", "R_full_ctxw30"]
BLOCK_C_MIX = ["R_full_GA"]

ALL_MIXES = BLOCK_A_MIX + BLOCK_B_MIXES + BLOCK_C_MIX


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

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
    """Snapshot the fields we're about to mutate so we can restore them."""
    c = _load_config()
    return {
        "seed": c["shared"].get("seed"),
        "overrides": {m: dict(c["mixture_overrides"].get(m, {})) for m in ALL_MIXES},
    }


def patch_seed(seed: int) -> None:
    c = _load_config()
    c["shared"]["seed"] = seed
    _save_config(c)


def patch_epochs(mixtures: list[str], epochs: int) -> None:
    """Set num_epochs in each mixture's override block (create if missing).
    Preserves any other override keys (e.g. max_length on ctxw mixtures)."""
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


def block(name: str, mixtures: list[str], short_tag: str) -> None:
    print("\n" + "=" * 72)
    print(f"BLOCK {name} — {short_tag} × 3 seeds × e={EPOCHS}")
    print(f"mixtures: {mixtures}")
    print("=" * 72)
    patch_epochs(mixtures, EPOCHS)
    for seed in SEEDS:
        print(f"\n--- block {name} · seed={seed} · mixtures={mixtures} ---")
        patch_seed(seed)
        rc, out = run_cell(mixtures,
                           out_tag=f"finetune_marathon_{short_tag}_s{seed}")
        if rc != 0 or not all_cells_ok(out):
            print(f"  WARN: cell failed (rc={rc}, cells_ok={all_cells_ok(out)}) — continuing.")


def main() -> int:
    if not CONFIG_PATH.exists() or not RUNNER.exists():
        sys.exit("error: this script expects to live under <repo>/scripts/ and "
                 "see scripts/4_finetune_text/{config.json,run_matrix.py}.")
    RUNS_DIR.mkdir(exist_ok=True)
    with tee_to(LOG_PATH):
        t0 = dt.datetime.now()
        print(f"Marathon text task list — start {t0.isoformat()}  (log: {LOG_PATH})")
        original = snapshot_config()
        try:
            block("A", BLOCK_A_MIX, short_tag="rfull")
            block("B", BLOCK_B_MIXES, short_tag="ctxw")
            block("C", BLOCK_C_MIX, short_tag="ga")
        finally:
            restore_config(original)
            print("\n[config restored to pre-marathon values]")
        t1 = dt.datetime.now()
        print(f"\nAll done. Total wall: {(t1 - t0)}")
        print(f"Logs: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Walk a project root, classify every run leaf, emit a discovery CSV.

Run once per machine. Example:

    python scripts/collector_01_discover.py \\
        --root . --host local -o collected/_discovered_local.csv

    # on remote (after scp'ing this file + collector_common.py over):
    python collector_01_discover.py \\
        --root /cache/ivanp/projects/ROG-Dialog-sentiment-code \\
        --host remote -o /tmp/_discovered_remote.csv

Then scp both CSVs back into collected/ and run collector_02_ingest.py.

A "run leaf" is either:
  * a dir with `summary.json` + at least one `predictions_*.jsonl`    (local finetune)
  * a dir with `predictions.jsonl` under a parent that has `batch_meta.json`
    (OpenRouter batch)

Shape codes:
  local_ft_final    — summary leaf with `model/` subdir (weights kept)
  local_ft_sweep    — summary leaf under `/sweep_<ts>/`
  local_ft_matrix   — summary leaf whose parent has `matrix_summary.json`
  local_ft_cell     — standalone summary leaf (fallback)
  or_text           — predictions.jsonl under a text batch_ envelope
  or_audio          — predictions.jsonl under a batch_AUDIO_ envelope

Nothing is ingested here; this is pure classification. Discovery CSV feeds
collector_02_ingest.py which does the per-shape adapter work.
"""
import argparse
import csv
import os
import sys
from collections import Counter

# Allow running from any CWD by making the sibling helper importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collector_common import parse_eval_from_fname, canon_eval  # noqa: E402

DEFAULT_SKIP = {
    ".git", "__pycache__", ".ipynb_checkpoints",
    ".mypy_cache", ".pytest_cache", "node_modules", ".venv", "venv",
    "model",               # HF weights dir — not a run leaf, and big
    "_hf", "huggingface",  # cache snapshots
    # non-runs that happen to contain predictions_*.jsonl for analysis purposes
    "published_models",
    "published_results",
    "pack_for_publish",
    "misc",
    "aux",
    "legacy",
    "ref_results",
}


def _ls(path):
    try:
        return set(os.listdir(path))
    except OSError:
        return set()


def classify(abs_path, filenames):
    """Return (shape, extras_dict) or (None, {}) if not a run leaf."""
    fs = set(filenames)

    # --- local finetune leaf ---
    pred_files = [f for f in fs if f.startswith("predictions_") and f.endswith(".jsonl")]
    if "summary.json" in fs and pred_files:
        parent = os.path.dirname(abs_path)
        parent_fs = _ls(parent)
        has_weights = os.path.isdir(os.path.join(abs_path, "model"))
        if has_weights:
            shape = "local_ft_final"
        elif "matrix_summary.json" in parent_fs:
            shape = "local_ft_matrix"
        elif "/sweep_" in abs_path.replace("\\", "/"):
            shape = "local_ft_sweep"
        else:
            shape = "local_ft_cell"
        canons = sorted({canon_eval(parse_eval_from_fname(f)[0]) for f in pred_files} - {None})
        return shape, {
            "eval_sources":  "|".join(canons),
            "n_pred_files":  len(pred_files),
            "has_weights":   int(has_weights),
        }

    # --- OR batch leaf ---
    if "predictions.jsonl" in fs:
        parent = os.path.dirname(abs_path)
        if "batch_meta.json" in _ls(parent):
            leaf = os.path.basename(abs_path)
            parent_name = os.path.basename(parent)
            is_audio = leaf.startswith("OR-audio-") or "AUDIO" in parent_name
            return ("or_audio" if is_audio else "or_text"), {
                "eval_sources":  "",   # deferred — filled in by ingest from batch_meta
                "n_pred_files":  1,
                "has_weights":   0,
            }

    return None, {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--host", required=True, help="label: local | remote | marathon | ...")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--skip", action="append", default=[], help="additional dir names to prune")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    skip = DEFAULT_SKIP | set(args.skip)

    rows = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith(".")]
        shape, extras = classify(dirpath, filenames)
        if not shape:
            continue
        try:
            mtime = os.lstat(dirpath).st_mtime
        except OSError:
            mtime = 0
        rows.append({
            "host":          args.host,
            "rel_path":      os.path.relpath(dirpath, root),
            "abs_path":      dirpath,
            "shape":         shape,
            "eval_sources":  extras["eval_sources"],
            "n_pred_files":  extras["n_pred_files"],
            "has_weights":   extras["has_weights"],
            "mtime":         int(mtime),
        })

    rows.sort(key=lambda r: r["rel_path"])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["host", "rel_path", "abs_path", "shape",
                                          "eval_sources", "n_pred_files", "has_weights", "mtime"])
        w.writeheader()
        w.writerows(rows)

    c = Counter(r["shape"] for r in rows)
    print(f"wrote {args.output}  ({len(rows)} leaves)", file=sys.stderr)
    for shape, n in sorted(c.items()):
        print(f"  {n:>5d}  {shape}", file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Merge two or more `collected/` trees into one canonical tree.

Use when `collector_02_ingest.py` has been run separately on different
machines (local + remote) and you want a single unified dataset.

Each `--input DIR` points at a self-contained `collected/` tree:

    DIR/models.jsonl
    DIR/results_<eval>.jsonl
    DIR/_aux/results_*.jsonl

The script does NOT recurse into subdirs beyond `_aux`, so if one input
dir happens to *contain* another input dir as a sibling folder, they
won't double-ingest.

Winner selection:
- For each duplicate `model_id`, pick the row whose `host` has highest
  priority (remote > marathon > local). Ties broken by most recent `ts_run`,
  then first-seen.
- Prediction rows from the losing-host collection are dropped.
- No re-parsing: this is pure JSONL filter + concat.

Usage:
    python scripts/collector_04_merge.py \\
        --input collected/collected_local \\
        --input collected/collected_remote \\
        --out   collected/collected_merged
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collector_common import EVAL_FILES  # noqa: E402

HOST_PRIORITY = {"remote": 3, "marathon": 2, "local": 1}


def _rows(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _rank(meta):
    host = (meta.get("host") or "").lower()
    return (HOST_PRIORITY.get(host, 0), meta.get("ts_run") or "")


def _write(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # 1. Gather models from every input; pick winner per model_id
    metas_by_id = defaultdict(list)   # mid -> [(input_idx, meta), ...]
    for idx, inp in enumerate(args.input):
        for m in _rows(os.path.join(inp, "models.jsonl")):
            mid = m.get("model_id")
            if mid:
                metas_by_id[mid].append((idx, m))

    winning = {}                       # mid -> (input_idx, meta)
    for mid, lst in metas_by_id.items():
        winning[mid] = max(lst, key=lambda t: _rank(t[1]))

    _write((m for _, m in winning.values()),
           os.path.join(args.out, "models.jsonl"))

    # 2. For each eval file: stream rows, keep only those whose model_id's
    #    winning input matches the current source. No in-memory dedup set —
    #    (model_id, instance_id) is unique within an ingest tree by
    #    construction, and host-priority filtering guarantees no cross-input
    #    dupes either. Keeps memory flat even on the 11M-row parlaspeech_si full.
    print("", file=sys.stderr)
    for canon, rel in EVAL_FILES.items():
        basename = os.path.basename(rel)
        subdir = "_aux" if os.path.basename(os.path.dirname(rel)) == "_aux" else ""
        out_path = os.path.join(args.out, subdir, basename)
        total = kept = 0
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fo:
            for idx, inp in enumerate(args.input):
                src = os.path.join(inp, subdir, basename) if subdir else os.path.join(inp, basename)
                for r in _rows(src):
                    total += 1
                    mid = r.get("model_id")
                    if not mid:
                        continue
                    if winning.get(mid, (None, None))[0] != idx:
                        continue
                    kept += 1
                    fo.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"  {kept:>9d} / {total:>9d}   {out_path}", file=sys.stderr)

    total_metas = sum(len(v) for v in metas_by_id.values())
    print(f"\n{len(winning)} unique models in merged tree  "
          f"(from {total_metas} metas across {len(args.input)} inputs, "
          f"{total_metas - len(winning)} dropped by host-priority)",
          file=sys.stderr)


if __name__ == "__main__":
    main()

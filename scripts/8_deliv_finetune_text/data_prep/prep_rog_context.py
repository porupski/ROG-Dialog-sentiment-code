#!/usr/bin/env python3
"""Pre-render context-windowed ROG training data for the final context sweep.

This is the 8_deliv copy of scripts/1_data_prep/prep_rog_context.py — same
output JSONL schema. Kept here so the published package is self-contained.

For each ROG row, build a window of W words per side (accumulator; identical to
the OR context runner at scripts/2_probe_text/03_run_openrouter_text_context.py),
collapse speakers to SPK1/SPK2/..., and REPLACE the row's `text` field with the
rendered multi-turn window. All other fields are preserved so the engine's
`_reader_rog_full` reader still works.

Window string example (W=20, target marker "eol"):

    [SPK1] prev utterance one
    [SPK2] prev utterance two
    [SPK1] target text  [TARGET]
    [SPK2] next utterance one

Output path: data/rog_dialog_v2_instance_ctxw{W}.jsonl

Usage:
  python3 scripts/8_deliv_finetune_text/data_prep/prep_rog_context.py --W 10
  python3 scripts/8_deliv_finetune_text/data_prep/prep_rog_context.py --W 20
  python3 scripts/8_deliv_finetune_text/data_prep/prep_rog_context.py --W 30

Depends on the context helpers in scripts/2_probe_text/03_run_openrouter_text_context.py
(imported dynamically because the filename starts with a digit).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent  # scripts/8_deliv_finetune_text/data_prep -> repo root
CORPUS = ROOT / "data" / "rog_dialog_v2_instance.jsonl"


def _load_ctx_module():
    """Import 03_run_openrouter_text_context as a module despite its leading digit."""
    src = ROOT / "scripts" / "2_probe_text" / "03_run_openrouter_text_context.py"
    if not src.exists():
        raise SystemExit(
            f"context helpers missing at {src} — this script depends on the OR "
            f"context runner's build_window/render_window/CorpusIndex."
        )
    spec = importlib.util.spec_from_file_location("ctx_runner", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--W", type=int, required=True,
                    help="per-side word threshold (10, 20, 30, ...). "
                         "W=0 reproduces the OR runner's legacy ±1-utterance window.")
    ap.add_argument("--target-marker", default="eol",
                    choices=["eol", "after_spk", "own_line"],
                    help="Where to place the [TARGET] token in the rendered window.")
    args = ap.parse_args()

    ctx = _load_ctx_module()

    if not CORPUS.exists():
        raise SystemExit(f"missing {CORPUS}")

    rows_in = []
    with open(CORPUS) as f:
        for line in f:
            r = json.loads(line)
            if (r.get("labels") or {}).get("sentiment") is None:
                continue
            rows_in.append(r)
    print(f"Loaded {len(rows_in)} ROG rows with sentiment")

    corpus = ctx.CorpusIndex(rows_in)

    out_path = ROOT / "data" / f"rog_dialog_v2_instance_ctxw{args.W}.jsonl"
    n_hit_prev = n_hit_next = 0
    n_no_prev = n_no_next = 0
    out_rows = []
    for r in rows_in:
        win = ctx.build_window(r, corpus, args.W)
        rendered = ctx.render_window(win, args.target_marker)
        if win["prev_hit_threshold"]:
            n_hit_prev += 1
        if win["next_hit_threshold"]:
            n_hit_next += 1
        if win["boundary_flag"] in ("no_prev", "no_both"):
            n_no_prev += 1
        if win["boundary_flag"] in ("no_next", "no_both"):
            n_no_next += 1
        out = dict(r)
        out["text_iso"] = r["text"]
        out["text"] = rendered
        out["context_words_target"] = args.W
        out["prev_word_count"] = win["prev_word_count"]
        out["next_word_count"] = win["next_word_count"]
        out_rows.append(out)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(out_rows)
    print(f"wrote {out_path.relative_to(ROOT)}  n={n}")
    print(f"  prev≥W: {n_hit_prev} ({100*n_hit_prev/n:.1f}%) · "
          f"next≥W: {n_hit_next} ({100*n_hit_next/n:.1f}%)")
    print(f"  no prev: {n_no_prev} ({100*n_no_prev/n:.1f}%) · "
          f"no next: {n_no_next} ({100*n_no_next/n:.1f}%)")


if __name__ == "__main__":
    main()

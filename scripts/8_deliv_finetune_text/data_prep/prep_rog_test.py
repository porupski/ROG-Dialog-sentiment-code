#!/usr/bin/env python3
"""Emit the ROG-Dialog v2 test subset in the flat probe-runner schema.

Adapted from scripts/1_data_prep/prep_rog_test_full.py — adds a `--filter` switch
so the same script emits both the unfiltered (`full`) and the 2–20 s duration-
filtered (`2s`) variants that the 8_deliv eval contract uses.

Source: data/rog_dialog_v2_instance.jsonl, filtered to split=='test' AND
labels.sentiment present.

  --filter full : no duration filter (natural-distribution eval set)
                  -> data/subset_rog_test_full.jsonl
  --filter 2s   : 2 ≤ duration ≤ 20 (mirrors the fine-tune train filter for apples-to-apples)
                  -> data/subset_rog_test_2s.jsonl
  --filter both : emit both files in one run (default).

Row shape (fields that OR probes / analyze tools read):
  instance_id, dataset, file_id, split, speaker, start_t, end_t, duration,
  audio_path, text, sentiment, sentiment_3, sentiment_6_ord, sentiment_3_ord
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent  # scripts/8_deliv_finetune_text/data_prep -> repo root
SRC = ROOT / "data" / "rog_dialog_v2_instance.jsonl"

LABELS_6 = [
    "predominantlyNegative",
    "mixedNegative",
    "neutralNegative",
    "neutralPositive",
    "mixedPositive",
    "predominantlyPositive",
]
SENT_6_TO_3 = {
    "predominantlyNegative": "negative", "mixedNegative": "negative",
    "neutralNegative": "neutral",        "neutralPositive": "neutral",
    "mixedPositive": "positive",         "predominantlyPositive": "positive",
}
SENT_6_ORD = {l: i for i, l in enumerate(LABELS_6)}
SENT_3_ORD = {"negative": 0, "neutral": 1, "positive": 2}


def _row(r):
    labs = r.get("labels") or {}
    s = labs.get("sentiment")
    if s is None or s not in SENT_6_ORD:
        return None
    s3 = SENT_6_TO_3[s]
    dur = r["end_t"] - r["start_t"]
    return {
        "instance_id":      r["instance_id"],
        "dataset":          r.get("dataset", "ROG-Dialog"),
        "file_id":          r["file_id"],
        "split":            r["split"],
        "speaker":          r["speaker"],
        "start_t":          r["start_t"],
        "end_t":            r["end_t"],
        "duration":         round(dur, 3),
        "audio_path":       r.get("audio_path"),
        "text":             r["text"],
        "sentiment":        s,
        "sentiment_3":      s3,
        "sentiment_6_ord":  SENT_6_ORD[s],
        "sentiment_3_ord":  SENT_3_ORD[s3],
    }


def emit(out_path: Path, duration_filter: tuple[float, float] | None):
    rows_out = []
    seen = set()
    for line in open(SRC):
        r = json.loads(line)
        if r.get("split") != "test":
            continue
        row = _row(r)
        if row is None:
            continue
        if duration_filter is not None:
            lo, hi = duration_filter
            if not (lo <= row["duration"] <= hi):
                continue
        if row["instance_id"] in seen:
            continue
        seen.add(row["instance_id"])
        rows_out.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    c6 = Counter(r["sentiment"] for r in rows_out)
    c3 = Counter(r["sentiment_3"] for r in rows_out)
    print(f"wrote {out_path.relative_to(ROOT)}  n={len(rows_out)}")
    print(f"  6-cls: {dict(c6)}")
    print(f"  3-cls: {dict(c3)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--filter", choices=["full", "2s", "both"], default="both",
                    help="Which variant(s) of the ROG test subset to emit.")
    ap.add_argument("--dur-min", type=float, default=2.0,
                    help="Lower bound for --filter 2s (inclusive).")
    ap.add_argument("--dur-max", type=float, default=20.0,
                    help="Upper bound for --filter 2s (inclusive).")
    args = ap.parse_args()

    if not SRC.exists():
        raise SystemExit(f"missing {SRC}")

    do_full = args.filter in ("full", "both")
    do_2s   = args.filter in ("2s", "both")

    if do_full:
        emit(ROOT / "data" / "subset_rog_test_full.jsonl", duration_filter=None)
    if do_2s:
        emit(ROOT / "data" / "subset_rog_test_2s.jsonl",
             duration_filter=(args.dur_min, args.dur_max))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the 5-panel confusion wall for the publishable seed-42 checkpoint.

Reads each per-eval-set `predictions_<src>.jsonl` from the seed-42 noise-bar
run directory, builds 3-class {neg, neu, pos} confusion matrices (row-
normalized recall), and renders one PNG + one JSON of raw counts.

Expected JSONL schema per row:
  gold_3cls / pred_3cls  (strings "negative" | "neutral" | "positive")
OR numeric gold_scalar / pred_scalar on the 0..5 ordinal, which we collapse
to 3-class via the usual bands (0,1 → neg; 2,3 → neu; 4,5 → pos).
Legacy field names `gold_sent3` / `pred_sent3` are also accepted.

Usage (on remote, from repo root):
  python3 published_models/xlm-r-rogsent-si/aux/plot_confusion_wall.py \
      --run-dir runs_8/final_20261202_114458/noisebar_s42_<stamp> \
      --out-dir published_models/xlm-r-rogsent-si/

Produces:
  published_models/xlm-r-rogsent-si/confusion_wall.png
  published_models/xlm-r-rogsent-si/confusion_wall.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

LABELS = ["negative", "neutral", "positive"]

EVAL_SETS = [
    ("rog_dia_full",      "ROG-gold-full"),
    ("rog_dia_2s",        "ROG-gold-2s"),
    ("rog_dia_full_asr",  "ROG-asr-full"),
    ("parlasent_sl",      "ParlaSent-test"),
    ("parlaspeech_matched",    "ParlaSpeech-matched"),
]


def to_3cls(v) -> str | None:
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("negative", "neg", "n"): return "negative"
        if s in ("neutral",  "neu", "o"): return "neutral"
        if s in ("positive", "pos", "p"): return "positive"
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
    if isinstance(v, (int, float)):
        x = max(0, min(5, round(float(v))))
        return ["negative", "negative", "neutral", "neutral",
                "positive", "positive"][x]
    return None


def confusion(preds: list[dict]) -> tuple[list[list[int]], int]:
    mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    kept = 0
    for r in preds:
        gold = (r.get("gold_3cls") or r.get("gold_sent3")
                or r.get("gold_label_3cls") or r.get("y_true") or r.get("gold")
                or r.get("gold_scalar"))
        pred = (r.get("pred_3cls") or r.get("pred_sent3")
                or r.get("pred_label_3cls") or r.get("y_pred") or r.get("y_hat")
                or r.get("pred") or r.get("pred_scalar"))
        g = to_3cls(gold); p = to_3cls(pred)
        if g is None or p is None:
            continue
        mat[LABELS.index(g)][LABELS.index(p)] += 1
        kept += 1
    return mat, kept


def row_normalize(mat: list[list[int]]) -> list[list[float]]:
    out = []
    for row in mat:
        s = sum(row)
        out.append([(c / s if s else 0.0) for c in row])
    return out


def plot_wall(mats: list[tuple[str, list[list[int]], int]], out_png: pathlib.Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.gridspec as gridspec
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available; skipping PNG, writing JSON only.")
        return

    if not mats:
        print("no evaluation sets found; skipping PNG.")
        return

    fig = plt.figure(figsize=(8.4, 5.8))
    gs = gridspec.GridSpec(2, 6, figure=fig)

    top_slots = [(0, slice(0, 2)), (0, slice(2, 4)), (0, slice(4, 6))]
    bot_slots = [(1, slice(1, 3)), (1, slice(3, 5))]

    axes = []
    for idx in range(len(mats)):
        if idx < 3:
            r_idx, c_slice = top_slots[idx]
        elif idx - 3 < len(bot_slots):
            r_idx, c_slice = bot_slots[idx - 3]
        else:
            break
        axes.append(fig.add_subplot(gs[r_idx, c_slice]))

    for ax, (title, mat, kept) in zip(axes, mats):
        rn = np.asarray(row_normalize(mat))
        ax.imshow(rn, vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(3))
        ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(3))
        ax.set_yticklabels(LABELS, fontsize=8)
        ax.set_title(f"{title}\nn={kept}", fontsize=9)
        for i in range(3):
            for j in range(3):
                txt = f"{rn[i, j]:.2f}\n({mat[i][j]})"
                color = "black" if 0.25 < rn[i, j] < 0.75 else "white"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=color)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("gold", fontsize=8)

    fig.suptitle("xlm-r-rogsent-si (seed 42) — row-normalized recall", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, type=pathlib.Path,
                    help="Path to the seed-42 noise-bar cell directory on remote.")
    ap.add_argument("--out-dir", required=True, type=pathlib.Path,
                    help="Where to write confusion_wall.png + .json.")
    args = ap.parse_args()

    if not args.run_dir.exists():
        sys.exit(f"missing: {args.run_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Layout A: one predictions_<src>.jsonl per eval set.
    # Layout B: one predictions.jsonl at the run root, each row carrying a
    #           "source" field naming its eval set.
    by_src: dict[str, list[dict]] = {k: [] for k, _ in EVAL_SETS}
    single = args.run_dir / "predictions.jsonl"
    if single.exists():
        for line in single.open():
            r = json.loads(line)
            src = r.get("source")
            if src in by_src:
                by_src[src].append(r)
        print(f"  layout B: split {sum(len(v) for v in by_src.values())} rows "
              f"from {single} by 'source'")
    else:
        for key, _ in EVAL_SETS:
            p = args.run_dir / f"predictions_{key}.jsonl"
            if not p.exists():
                print(f"  skip (no file): {p}")
                continue
            by_src[key] = [json.loads(l) for l in p.open()]

    results: list[tuple[str, list[list[int]], int]] = []
    raw: dict = {}
    for key, pretty in EVAL_SETS:
        rows = by_src.get(key, [])
        if not rows:
            continue
        mat, kept = confusion(rows)
        results.append((pretty, mat, kept))
        raw[key] = {"n": kept, "labels": LABELS, "matrix": mat}

    (args.out_dir / "confusion_wall.json").write_text(
        json.dumps(raw, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"wrote {args.out_dir / 'confusion_wall.json'}")
    plot_wall(results, args.out_dir / "confusion_wall.png")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Aggregate audio sweep results into a leaderboard + heatmap.

Walks every runs_9/<sweep_dir>/<cell>/summary.json, flattens the metrics
into one CSV row per (cell × eval_source), writes:

  <sweep_dir>/leaderboard.csv
  <sweep_dir>/leaderboard.md
  <sweep_dir>/heatmap_<metric>_<eval_source>.png  (one per metric × eval)

Usage:
  python3 scripts/9_deliv_finetune_audio/analyze_sweep.py runs_9/sweep_20261205_120000
  python3 scripts/9_deliv_finetune_audio/analyze_sweep.py runs_9/sweep_* --metric spearman
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

METRIC_CHOICES = ["spearman", "r2", "mae", "macro_f1_3cls", "macro_f1_6cls", "acc_3cls", "acc_6cls"]
DEFAULT_METRIC = "spearman"
DEFAULT_PIVOT_EVAL = "rog_dia_v2"


def _load_summaries(sweep_dir):
    out = []
    for p in sorted(sweep_dir.rglob("summary.json")):
        try:
            s = json.loads(p.read_text())
        except Exception as e:
            print(f"  [warn] could not read {p}: {e!r}")
            continue
        s["_summary_path"] = str(p.relative_to(sweep_dir))
        out.append(s)
    return out


def _rows_from_summary(s):
    cfg = s.get("config", {})
    bb = cfg.get("backbone", "")
    bb_short = bb.rsplit("/", 1)[-1]
    rows = []
    for eval_src, m in (s.get("metrics_by_test") or {}).items():
        row = {
            "run_tag":      s.get("run_tag", ""),
            "backbone":     bb_short,
            "train_input":  cfg.get("train_input", ""),
            "epochs":       cfg.get("num_epochs", ""),
            "lr":           cfg.get("learning_rate", ""),
            "seed":         cfg.get("seed", ""),
            "min_dur":      cfg.get("min_duration_s", ""),
            "max_dur":      cfg.get("max_duration_s", ""),
            "normalize":    cfg.get("normalize", ""),
            "freeze_enc":   cfg.get("freeze_encoder", ""),
            "freeze_upto":  cfg.get("freeze_layers_upto", ""),
            "eval_source":  eval_src,
            "n":            m.get("n", ""),
            "spearman":     m.get("spearman", ""),
            "r2":           m.get("r2", ""),
            "mae":          m.get("mae", ""),
            "acc_6cls":     m.get("acc_6cls", ""),
            "macro_f1_6cls": m.get("macro_f1_6cls", ""),
            "acc_3cls":     m.get("acc_3cls", ""),
            "macro_f1_3cls": m.get("macro_f1_3cls", ""),
            "train_sec":    s.get("train_sec", ""),
            "best_dev_value": s.get("best_dev_value", ""),
            "summary_path": s.get("_summary_path", ""),
        }
        rows.append(row)
    return rows


def _write_csv(rows, out_path):
    if not rows:
        print(f"  [skip] no rows → {out_path}")
        return
    cols = list(rows[0].keys())
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {out_path}  ({len(rows)} rows)")


def _write_markdown(rows, out_path, pivot_eval, metric):
    scored = [r for r in rows if r["eval_source"] == pivot_eval
              and isinstance(r[metric], (int, float))]
    scored.sort(key=lambda r: r[metric], reverse=(metric != "mae"))
    lines = [f"# Audio sweep leaderboard — sorted by **{metric}** on `{pivot_eval}`",
             "", f"Total cells: {len({r['run_tag'] for r in rows})}  ·  "
             f"metric: {metric}  ·  eval: {pivot_eval}", "",
             "| rank | run_tag | backbone | train_input | ρ | R² | MAE | F1_3 | F1_6 |",
             "|---:|---|---|---|---:|---:|---:|---:|---:|"]
    for i, r in enumerate(scored, 1):
        def fmt(k, p=3):
            v = r.get(k)
            return f"{v:.{p}f}" if isinstance(v, (int, float)) else str(v)
        lines.append(f"| {i} | `{r['run_tag']}` | {r['backbone']} | {r['train_input']} | "
                     f"{fmt('spearman')} | {fmt('r2')} | {fmt('mae')} | "
                     f"{fmt('macro_f1_3cls')} | {fmt('macro_f1_6cls')} |")

    # Also a per-eval mini-table so both evals are visible.
    evals = sorted({r["eval_source"] for r in rows})
    for ev in evals:
        if ev == pivot_eval:
            continue
        sub = [r for r in rows if r["eval_source"] == ev
               and isinstance(r[metric], (int, float))]
        sub.sort(key=lambda r: r[metric], reverse=(metric != "mae"))
        lines += ["", f"## Secondary — {metric} on `{ev}`", "",
                  "| rank | run_tag | backbone | train_input | ρ | R² | MAE | F1_3 | F1_6 |",
                  "|---:|---|---|---|---:|---:|---:|---:|---:|"]
        for i, r in enumerate(sub, 1):
            def fmt(k, p=3):
                v = r.get(k)
                return f"{v:.{p}f}" if isinstance(v, (int, float)) else str(v)
            lines.append(f"| {i} | `{r['run_tag']}` | {r['backbone']} | {r['train_input']} | "
                         f"{fmt('spearman')} | {fmt('r2')} | {fmt('mae')} | "
                         f"{fmt('macro_f1_3cls')} | {fmt('macro_f1_6cls')} |")
    out_path.write_text("\n".join(lines))
    print(f"  wrote {out_path}")


def _heatmap(rows, metric, eval_src, out_path):
    """Backbone × train_input heatmap for one (metric, eval_src). Uses the
    project's red-green colormap. Averages across seeds/LRs/epochs if present."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sub = [r for r in rows if r["eval_source"] == eval_src
           and isinstance(r[metric], (int, float))]
    if not sub:
        print(f"  [skip heatmap] no rows for metric={metric} eval={eval_src}")
        return

    backbones = sorted({r["backbone"] for r in sub})
    tinputs = sorted({r["train_input"] for r in sub})
    mat = np.full((len(backbones), len(tinputs)), np.nan)
    for r in sub:
        i = backbones.index(r["backbone"])
        j = tinputs.index(r["train_input"])
        v = r[metric]
        mat[i, j] = v if np.isnan(mat[i, j]) else (mat[i, j] + v) / 2  # rolling mean

    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(tinputs), 1.2 + 0.7 * len(backbones)))
    vmax = np.nanmax(np.abs(mat))
    vmin = -vmax if metric in ("spearman", "r2") else 0.0
    cmap = "RdYlGn" if metric != "mae" else "RdYlGn_r"
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=max(vmax, 1e-6), aspect="auto")

    ax.set_xticks(range(len(tinputs))); ax.set_xticklabels(tinputs)
    ax.set_yticks(range(len(backbones))); ax.set_yticklabels(backbones)
    ax.set_xlabel("train_input"); ax.set_ylabel("backbone")
    ax.set_title(f"{metric} on {eval_src}")
    for i in range(len(backbones)):
        for j in range(len(tinputs)):
            v = mat[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="black" if abs(v) < 0.6 * max(vmax, 1e-6) else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def analyze_one(sweep_dir, metric, pivot_eval):
    sweep_dir = sweep_dir.resolve()
    print(f"\n=== {sweep_dir} ===")
    summaries = _load_summaries(sweep_dir)
    if not summaries:
        print("  (no summary.json files found)")
        return
    print(f"  {len(summaries)} runs")

    rows = []
    for s in summaries:
        rows.extend(_rows_from_summary(s))

    _write_csv(rows, sweep_dir / "leaderboard.csv")
    _write_markdown(rows, sweep_dir / "leaderboard.md", pivot_eval, metric)

    evals = sorted({r["eval_source"] for r in rows})
    for ev in evals:
        _heatmap(rows, metric, ev, sweep_dir / f"heatmap_{metric}_{ev}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_dirs", nargs="+",
                    help="One or more runs_9/sweep_<stamp> directories.")
    ap.add_argument("--metric", choices=METRIC_CHOICES, default=DEFAULT_METRIC,
                    help=f"Sort + heatmap metric. Default: {DEFAULT_METRIC}")
    ap.add_argument("--pivot-eval", default=DEFAULT_PIVOT_EVAL,
                    help=f"Primary eval source for the top leaderboard. Default: {DEFAULT_PIVOT_EVAL}")
    args = ap.parse_args()

    for d in args.sweep_dirs:
        p = Path(d)
        if not p.exists():
            print(f"  [skip] {p}: does not exist", file=sys.stderr)
            continue
        analyze_one(p, args.metric, args.pivot_eval)


if __name__ == "__main__":
    main()

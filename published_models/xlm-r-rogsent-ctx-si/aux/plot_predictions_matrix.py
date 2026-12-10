#!/usr/bin/env python3
"""Recursive predictions visualizer — 3x3 confusion wall + per-eval scatter+R².

Walks a root dir, finds every `predictions_<src>.jsonl`, groups rows by
`<src>`, and renders a two-panel-per-source figure:

  [ 3-class confusion matrix (row-normalized recall) ]  [ gold vs pred scatter + R², MAE, ρ ]

Works with both this model's predictions and the bare `xlm-r-rogsent-si`
model's — predictions JSONL schema is identical. Multi-seed aggregation is
automatic: if the root contains several run_tag/ subdirs each with its own
predictions_*.jsonl, all rows for the same `<src>` are pooled.

Expected per-row fields (either style accepted):
  gold_3cls / pred_3cls   (strings "negative" | "neutral" | "positive")
  gold_scalar / pred_scalar  (floats on the 0..5 ParlaSent ordinal)

Usage (remote, from repo root):
  # single-seed publishable checkpoint
  python3 published_models/xlm-r-rogsent-ctx-si/aux/plot_predictions_matrix.py \\
      --run-dir runs_10/final/final_ctxw80_sep_s42 \\
      --out-dir published_models/xlm-r-rogsent-ctx-si/

  # multi-seed noise bar — walks every seed dir under this root
  python3 published_models/xlm-r-rogsent-ctx-si/aux/plot_predictions_matrix.py \\
      --run-dir runs_10/noisebar_W80/ \\
      --out-dir published_models/xlm-r-rogsent-ctx-si/ \\
      --tag noisebar_n3

Produces under --out-dir:
  predictions_matrix.png     (one row per eval source; CM + scatter)
  predictions_matrix.json    (per-eval source: n, R², MAE, ρ, raw counts)

Matplotlib is a soft dep — the JSON is still written if it's missing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

LABELS_3 = ["negative", "neutral", "positive"]
SENT_6_TO_3_IDX = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}

# Human-readable short names for the known eval sources. Anything missing
# here falls back to the raw source name.
EVAL_SET_SHORT = {
    "rog_dia_full":        "ROG-gold-full",
    "rog_dia_2s":          "ROG-gold-2s",
    "rog_dia_full_asr":    "ROG-asr-full",
    "parlasent_sl":        "ParlaSent-test",
    "parlaspeech_matched": "ParlaSpeech-matched",
}
# CTX overrides map back to the same display name.
for _w in range(1, 500):
    EVAL_SET_SHORT[f"rog_dia_full_ctxw{_w}_sep"]        = "ROG-gold-full"
    EVAL_SET_SHORT[f"rog_dia_2s_ctxw{_w}_sep"]          = "ROG-gold-2s"
    EVAL_SET_SHORT[f"rog_dia_full_asr_ctxw{_w}_sep"]    = "ROG-asr-full"
    EVAL_SET_SHORT[f"parlaspeech_matched_ctxw{_w}_sep"] = "ParlaSpeech-matched"
del _w

ORDER_HINT = [
    "rog_dia_full", "rog_dia_2s", "rog_dia_full_asr",
    "parlasent_sl", "parlaspeech_matched",
]


def _sort_key(src):
    display = EVAL_SET_SHORT.get(src, src)
    try:
        return (ORDER_HINT.index([k for k, v in EVAL_SET_SHORT.items()
                                  if v == display and k in ORDER_HINT][0]), src)
    except (ValueError, IndexError):
        return (99, src)


def _round6(y):
    return max(0, min(5, round(float(y))))


def _row_to_gp3(row):
    """Return (gold_3cls_idx, pred_3cls_idx, gold_scalar, pred_scalar) or None.

    Tolerates either schema: string 3cls fields, or raw scalars we collapse
    on the fly.
    """
    g3s = row.get("gold_3cls")
    p3s = row.get("pred_3cls")
    gs = row.get("gold_scalar")
    ps = row.get("pred_scalar")
    if gs is None:
        gs = row.get("gold_sent3")  # extremely-old schema; non-scalar, skip scatter
    try:
        gs_f = float(gs) if gs is not None else None
        ps_f = float(ps) if ps is not None else None
    except (TypeError, ValueError):
        gs_f = ps_f = None
    if g3s is None or p3s is None:
        if gs_f is None or ps_f is None:
            return None
        g3 = SENT_6_TO_3_IDX[_round6(gs_f)]
        p3 = SENT_6_TO_3_IDX[_round6(ps_f)]
    else:
        try:
            g3 = LABELS_3.index(g3s)
            p3 = LABELS_3.index(p3s)
        except ValueError:
            return None
    return (g3, p3, gs_f, ps_f)


def _collect(run_dir: Path):
    """Return {source_display_name: [(g3, p3, gs, ps), ...]}."""
    hits = defaultdict(list)
    files = sorted(run_dir.rglob("predictions_*.jsonl"))
    if not files:
        raise SystemExit(f"no predictions_*.jsonl found under {run_dir}")
    for p in files:
        # Source name is the stem after 'predictions_'.
        src_raw = p.stem[len("predictions_"):]
        src_display = EVAL_SET_SHORT.get(src_raw, src_raw)
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tup = _row_to_gp3(row)
                if tup is not None:
                    hits[src_display].append(tup)
    return hits, files


def _metrics(rows):
    n = len(rows)
    g3 = [r[0] for r in rows]
    p3 = [r[1] for r in rows]
    gs = [r[2] for r in rows if r[2] is not None]
    ps = [r[3] for r in rows if r[3] is not None]
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for g, p in zip(g3, p3):
        cm[g][p] += 1
    # 3-class recall + macro F1_3
    def _row_sum(i): return sum(cm[i]) or 1
    rec = [cm[i][i] / _row_sum(i) for i in range(3)]
    prec = []
    for j in range(3):
        col = sum(cm[i][j] for i in range(3)) or 1
        prec.append(cm[j][j] / col)
    f1s = []
    for i in range(3):
        if (prec[i] + rec[i]) == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * prec[i] * rec[i] / (prec[i] + rec[i]))
    macro_f1 = sum(f1s) / 3 if f1s else 0.0
    out = {
        "n": n,
        "confusion_3cls": cm,
        "per_class_recall_3cls": rec,
        "macro_f1_3cls": macro_f1,
    }
    if gs and ps and len(gs) == len(ps) and n >= 2:
        n_s = len(gs)
        mean_g = sum(gs) / n_s
        ss_tot = sum((g - mean_g) ** 2 for g in gs) or 1e-9
        ss_res = sum((g - p) ** 2 for g, p in zip(gs, ps))
        r2 = 1.0 - ss_res / ss_tot
        mae = sum(abs(g - p) for g, p in zip(gs, ps)) / n_s
        try:
            from scipy.stats import spearmanr  # type: ignore
            rho = spearmanr(gs, ps).correlation
            if rho is None or math.isnan(rho):
                rho = None
        except Exception:
            rho = None
        out.update({"r2": r2, "mae": mae, "spearman": rho,
                    "gold_scalar": gs, "pred_scalar": ps})
    return out


def _render_plot(per_src_metrics, out_path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        print(f"  [warn] matplotlib not available ({e!r}); skipping PNG.")
        return False

    sources = sorted(per_src_metrics.keys(), key=lambda s: _sort_key(s))
    n_src = len(sources)
    if n_src == 0:
        return False

    fig, axes = plt.subplots(n_src, 2, figsize=(10, 3.2 * n_src),
                             squeeze=False)
    fig.suptitle(title, fontsize=12, y=0.995)

    for row_i, src in enumerate(sources):
        m = per_src_metrics[src]
        n = m["n"]

        # --- CM panel (left) ---
        ax = axes[row_i][0]
        cm = np.array(m["confusion_3cls"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        rn = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
        im = ax.imshow(rn, cmap="RdYlGn", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
        ax.set_xticklabels([l[:3] for l in LABELS_3])
        ax.set_yticklabels([l[:3] for l in LABELS_3])
        ax.set_xlabel("pred"); ax.set_ylabel("gold")
        for i in range(3):
            for j in range(3):
                txt_color = "black" if 0.25 < rn[i, j] < 0.75 else "white"
                ax.text(j, i, f"{rn[i,j]:.2f}\n({int(cm[i,j])})",
                        ha="center", va="center", color=txt_color, fontsize=8)
        f1 = m.get("macro_f1_3cls", 0.0)
        ax.set_title(f"{src}   n={n}   F1_3={f1:.3f}", fontsize=10)

        # --- Scatter panel (right) ---
        ax2 = axes[row_i][1]
        if "gold_scalar" in m and "pred_scalar" in m and len(m["gold_scalar"]) >= 2:
            gs = np.asarray(m["gold_scalar"], dtype=float)
            ps = np.asarray(m["pred_scalar"], dtype=float)
            # Jitter the gold ordinal a little so overlapping points are visible.
            rng = np.random.default_rng(42)
            gs_j = gs + rng.uniform(-0.12, 0.12, size=gs.shape)
            ax2.scatter(gs_j, ps, s=6, alpha=0.3, edgecolors="none")
            ax2.plot([0, 5], [0, 5], color="black", linewidth=0.8, linestyle="--")
            ax2.set_xlim(-0.3, 5.3); ax2.set_ylim(-0.3, 5.3)
            ax2.set_xlabel("gold (0..5 ordinal)")
            ax2.set_ylabel("pred (scalar)")
            r2 = m.get("r2")
            mae = m.get("mae")
            rho = m.get("spearman")
            bits = []
            if r2 is not None: bits.append(f"R²={r2:.3f}")
            if rho is not None: bits.append(f"ρ={rho:.3f}")
            if mae is not None: bits.append(f"MAE={mae:.3f}")
            ax2.set_title("  ".join(bits) if bits else "scatter", fontsize=10)
            ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.4)
        else:
            ax2.text(0.5, 0.5, "no scalar predictions in JSONL",
                     ha="center", va="center", transform=ax2.transAxes)
            ax2.set_xticks([]); ax2.set_yticks([])

    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True,
                    help="Root to recursively scan for predictions_*.jsonl.")
    ap.add_argument("--out-dir", required=True,
                    help="Where to write predictions_matrix.{png,json}.")
    ap.add_argument("--tag", default=None,
                    help="Optional suffix for output filenames (e.g. 'noisebar_n3' "
                         "yields predictions_matrix_noisebar_n3.png).")
    ap.add_argument("--title", default=None,
                    help="Override figure suptitle. Default uses the run-dir name.")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"scanning {run_dir} for predictions_*.jsonl ...")
    hits, files = _collect(run_dir)
    print(f"  found {len(files)} files, {sum(len(v) for v in hits.values())} rows across "
          f"{len(hits)} eval sources")

    per_src = {src: _metrics(rows) for src, rows in hits.items() if rows}

    suffix = f"_{args.tag}" if args.tag else ""
    png_path = out_dir / f"predictions_matrix{suffix}.png"
    json_path = out_dir / f"predictions_matrix{suffix}.json"

    # JSON always, with the raw scalars dropped for size.
    json_dump = {}
    for src, m in per_src.items():
        row = {k: v for k, v in m.items() if k not in ("gold_scalar", "pred_scalar")}
        json_dump[src] = row
    json_path.write_text(json.dumps({
        "run_dir": str(run_dir),
        "n_pred_files": len(files),
        "per_source": json_dump,
    }, indent=2, ensure_ascii=False))
    print(f"wrote {json_path}")

    title = args.title or f"predictions matrix — {run_dir.name}"
    ok = _render_plot(per_src, png_path, title)
    if ok:
        print(f"wrote {png_path}")
    else:
        print("  (no PNG written — see warnings above)")


if __name__ == "__main__":
    main()

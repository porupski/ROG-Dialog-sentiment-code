#!/usr/bin/env python3
"""Condense a runs_8/sweep_<stamp>/ into a downloadable report folder.

Input:  runs_8/sweep_<stamp>/
          01_zshot_parlasent/summary.json
          02a_xlmrl_<TI>_e4_lr8e-6_s42/summary.json          (+ predictions_*.jsonl)
          02b_parlasent_<TI>_e4_lr8e-6_s42/summary.json      (+ predictions_*.jsonl)
          03_xlmrl_GA_e<E>_lr<LR>_s42/summary.json           (+ predictions_*.jsonl)

Output: runs_8/sweep_<stamp>/_report/
          summary.md                  human-readable overview + champion call-out
          step1_zshot.csv             1 row  × 5 eval sets
          step2_baseline.csv          6 rows (2 backbones × 3 train inputs)
          step3_grid.csv              9 rows (epoch × lr)
          confusion_wall_xlmrl.json   step-2a 3×5 confusion matrices (payload for card)
          confusion_wall_parlasent.json step-2b 3×5 confusion matrices
          heatmap_step3_<metric>.png  epoch × lr heatmap (matplotlib, soft-dep)
          confusion_wall_<bb>.png     3×5 panel grid (matplotlib, soft-dep)

Usage:
  python3 scripts/8_deliv_finetune_text/analyze_sweep.py runs_8/sweep_20261130_200000
  python3 scripts/8_deliv_finetune_text/analyze_sweep.py <dir> --no-plots
  python3 scripts/8_deliv_finetune_text/analyze_sweep.py <dir> --metric macro_f1_3cls
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

EVAL_SETS_ORDER = [
    "rog_dia_full", "rog_dia_2s", "rog_dia_full_asr",
    "parlasent_sl", "parlaspeech_matched",
]
EVAL_SET_SHORT = {
    "rog_dia_full":        "ROG-gold-full",
    "rog_dia_2s":          "ROG-gold-2s",
    "rog_dia_full_asr":    "ROG-asr-full",
    "parlasent_sl":        "ParlaSent-test",
    "parlaspeech_matched": "ParlaSpeech-matched",
}
TRAIN_INPUTS_ORDER = ["GOLD", "ASR", "GA"]
LABELS_3 = ["negative", "neutral", "positive"]


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
def scan_cells(sweep_dir: Path) -> list[dict]:
    cells = []
    for d in sorted(sweep_dir.iterdir()):
        s = d / "summary.json"
        if not s.exists():
            continue
        try:
            summary = json.loads(s.read_text())
        except Exception as e:
            print(f"  [warn] {s}: unparseable ({e!r})", file=sys.stderr)
            continue
        tag = summary.get("run_tag") or d.name
        cells.append({
            "dir": d,
            "tag": tag,
            "step": _step_of(tag),
            "summary": summary,
        })
    return cells


def _step_of(tag: str) -> str:
    for pfx, step in (("01_", "1"), ("02a_", "2a"), ("02b_", "2b"),
                      ("03_", "3"), ("04_", "4"), ("05_", "5"),
                      ("06_", "6"),
                      ("noisebar_", "N"), ("final_", "F")):
        if tag.startswith(pfx):
            return step
    return "?"


# ---------------------------------------------------------------------------
# Flatten to rows
# ---------------------------------------------------------------------------
def _metrics_for(summary: dict, src: str) -> dict:
    return summary.get("metrics_by_test", {}).get(src, {}) or {}


def flat_rows(cell: dict, metric: str) -> list[dict]:
    out = []
    s = cell["summary"]
    cfg = s.get("config", {})
    for src in EVAL_SETS_ORDER:
        m = _metrics_for(s, src)
        if not m:
            continue
        out.append({
            "step": cell["step"],
            "tag": cell["tag"],
            "backbone": cfg.get("backbone", ""),
            "train_input": cfg.get("train_input", "") if not cfg.get("eval_only") else "0shot",
            "epochs": cfg.get("num_epochs", ""),
            "lr": cfg.get("learning_rate", ""),
            "seed": cfg.get("seed", ""),
            "eval_set": src,
            metric: m.get(metric),
            "n": m.get("n"),
            "mae": m.get("mae"),
            "spearman": m.get("spearman"),
            "acc_3cls": m.get("acc_3cls"),
            "acc_6cls": m.get("acc_6cls"),
            "macro_f1_3cls": m.get("macro_f1_3cls"),
            "macro_f1_6cls": m.get("macro_f1_6cls"),
        })
    return out


def write_csv(path: Path, rows: list[dict], cols: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})


# ---------------------------------------------------------------------------
# Confusion-wall payloads
# ---------------------------------------------------------------------------
def confusion_wall_for_backbone(cells: list[dict], step_prefix: str) -> dict:
    """Return {train_input: {eval_set: {"confusion_3cls": [[...]], "n": N, "F1_3": f}}}."""
    wall = {}
    for cell in cells:
        if cell["step"] != step_prefix:
            continue
        cfg = cell["summary"].get("config", {})
        ti = cfg.get("train_input")
        if ti not in TRAIN_INPUTS_ORDER:
            continue
        wall.setdefault(ti, {})
        for src in EVAL_SETS_ORDER:
            m = _metrics_for(cell["summary"], src)
            if not m:
                continue
            wall[ti][src] = {
                "confusion_3cls": m.get("confusion_3cls"),
                "n": m.get("n"),
                "macro_f1_3cls": m.get("macro_f1_3cls"),
            }
    return wall


# ---------------------------------------------------------------------------
# Champion selection
# ---------------------------------------------------------------------------
def pick_step3_champion(step3_cells: list[dict], metric: str, anchor_src: str) -> dict | None:
    best = None
    for c in step3_cells:
        m = _metrics_for(c["summary"], anchor_src)
        v = m.get(metric)
        if v is None:
            continue
        if best is None or v > best["value"]:
            best = {"cell": c, "value": v}
    return best


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------
def _fmt(x, d=3):
    if x is None:
        return "—"
    try:
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return str(x)


def _fmt_lr(lr):
    # Pretty LR: "8e-6" not "8e-06", "1.6e-5" not "1.6e-05".
    return f"{lr:g}".replace("e-0", "e-").replace("e+0", "e+")


def render_grid_section(cells_in_step, metric, anchor_src, title):
    """Render a ParlaSent epoch×LR grid (step 4/5) as a table + champion line."""
    L = [f"## {title}", ""]
    if not cells_in_step:
        L.extend(["_(no cells in this step)_", ""])
        return L
    epochs = sorted({c["summary"]["config"]["num_epochs"] for c in cells_in_step})
    lrs    = sorted({c["summary"]["config"]["learning_rate"] for c in cells_in_step})

    def _cell(e, lr):
        for c in cells_in_step:
            cfg = c["summary"]["config"]
            if cfg["num_epochs"] == e and cfg["learning_rate"] == lr:
                return c
        return None

    L.append(f"Values = `{metric}` on `{anchor_src}`.")
    L.append("")
    L.append("| epochs \\ lr | " + " | ".join(_fmt_lr(lr) for lr in lrs) + " |")
    L.append("|---|" + "|".join("---:" for _ in lrs) + "|")
    for e in epochs:
        row = [str(e)]
        for lr in lrs:
            c = _cell(e, lr)
            v = _metrics_for(c["summary"], anchor_src).get(metric) if c else None
            row.append(_fmt(v))
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    champ = pick_step3_champion(cells_in_step, metric, anchor_src)
    if champ:
        c = champ["cell"]; cfg = c["summary"]["config"]
        L.append(f"**Champion by `{metric}` on `{anchor_src}`:** "
                 f"`{c['tag']}` → value = **{_fmt(champ['value'])}**")
        L.append("")
        L.append("| Eval set | n | F1_3 | F1_6 | MAE | ρ |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for src in EVAL_SETS_ORDER:
            m = _metrics_for(c["summary"], src)
            L.append(f"| {EVAL_SET_SHORT[src]} | {m.get('n','—')} | "
                     f"{_fmt(m.get('macro_f1_3cls'))} | {_fmt(m.get('macro_f1_6cls'))} | "
                     f"{_fmt(m.get('mae'))} | {_fmt(m.get('spearman'))} |")
        L.append("")
    return L


def render_summary_md(cells, metric, anchor_src):
    step1 = [c for c in cells if c["step"] == "1"]
    step2a = [c for c in cells if c["step"] == "2a"]
    step2b = [c for c in cells if c["step"] == "2b"]
    step3 = [c for c in cells if c["step"] == "3"]
    step4 = [c for c in cells if c["step"] == "4"]
    step5 = [c for c in cells if c["step"] == "5"]
    step6 = [c for c in cells if c["step"] == "6"]
    stepN = [c for c in cells if c["step"] == "N"]
    stepF = [c for c in cells if c["step"] == "F"]

    L = []
    L.append(f"# Sweep report · primary metric = `{metric}`")
    L.append("")
    L.append(f"- {len(cells)} cells scanned.")
    L.append(f"- Champion-picking anchor: `{anchor_src}` (TODO: Ivan finalizes at write-up).")
    L.append("")

    # Step 1
    L.append("## Step 1 — ParlaSent 0-shot")
    L.append("")
    if step1:
        c = step1[0]
        L.append(f"| Eval set | n | macro F1_3 | macro F1_6 | MAE | ρ |")
        L.append(f"|---|---:|---:|---:|---:|---:|")
        for src in EVAL_SETS_ORDER:
            m = _metrics_for(c["summary"], src)
            L.append(f"| {EVAL_SET_SHORT[src]} | {m.get('n','—')} | {_fmt(m.get('macro_f1_3cls'))} | "
                     f"{_fmt(m.get('macro_f1_6cls'))} | {_fmt(m.get('mae'))} | "
                     f"{_fmt(m.get('spearman'))} |")
    else:
        L.append("_(no step-1 cell found)_")
    L.append("")

    # Step 2 — per backbone × train-input × eval set
    for step, label, cells_in_step in [
        ("2a", "Step 2a — XLM-R-L baseline (e4, lr8e-6, s42)", step2a),
        ("2b", "Step 2b — ParlaSent backbone baseline (e4, lr8e-6, s42)", step2b),
    ]:
        L.append(f"## {label}")
        L.append("")
        if not cells_in_step:
            L.append("_(no cells in this step)_")
            L.append("")
            continue
        L.append("| Train input | " + " | ".join(EVAL_SET_SHORT[s] for s in EVAL_SETS_ORDER) + " |")
        L.append("|---|" + "|".join("---:" for _ in EVAL_SETS_ORDER) + "|")
        for ti in TRAIN_INPUTS_ORDER:
            row = [ti]
            found = None
            for c in cells_in_step:
                if c["summary"].get("config", {}).get("train_input") == ti:
                    found = c
                    break
            for src in EVAL_SETS_ORDER:
                v = _metrics_for(found["summary"], src).get(metric) if found else None
                row.append(_fmt(v))
            L.append("| " + " | ".join(row) + " |")
        L.append("")

    # Step 3 — epoch × LR grid
    L.append("## Step 3 — XLM-R-L + GA · epoch × LR grid")
    L.append("")
    if step3:
        epochs = sorted({c["summary"]["config"]["num_epochs"] for c in step3})
        lrs    = sorted({c["summary"]["config"]["learning_rate"] for c in step3})

        def _cell(e, lr):
            for c in step3:
                cfg = c["summary"]["config"]
                if cfg["num_epochs"] == e and cfg["learning_rate"] == lr:
                    return c
            return None

        L.append(f"Values = `{metric}` on `{anchor_src}`.")
        L.append("")
        L.append("| epochs \\ lr | " + " | ".join(_fmt_lr(lr) for lr in lrs) + " |")
        L.append("|---|" + "|".join("---:" for _ in lrs) + "|")
        for e in epochs:
            row = [str(e)]
            for lr in lrs:
                c = _cell(e, lr)
                v = _metrics_for(c["summary"], anchor_src).get(metric) if c else None
                row.append(_fmt(v))
            L.append("| " + " | ".join(row) + " |")
        L.append("")

        champ = pick_step3_champion(step3, metric, anchor_src)
        if champ:
            c = champ["cell"]; cfg = c["summary"]["config"]
            L.append(f"**Champion (step-3) by `{metric}` on `{anchor_src}`:** "
                     f"`{c['tag']}` → value = **{_fmt(champ['value'])}**")
            L.append("")
            L.append(f"Champion full-eval row:")
            L.append("")
            L.append("| Eval set | n | F1_3 | F1_6 | MAE | ρ |")
            L.append("|---|---:|---:|---:|---:|---:|")
            for src in EVAL_SETS_ORDER:
                m = _metrics_for(c["summary"], src)
                L.append(f"| {EVAL_SET_SHORT[src]} | {m.get('n','—')} | "
                         f"{_fmt(m.get('macro_f1_3cls'))} | {_fmt(m.get('macro_f1_6cls'))} | "
                         f"{_fmt(m.get('mae'))} | {_fmt(m.get('spearman'))} |")
            L.append("")
            L.append(f"To train the final publishable checkpoint:")
            L.append("")
            L.append("```")
            L.append(f"python3 scripts/8_deliv_finetune_text/finetune.py \\")
            L.append(f"    --backbone {cfg['backbone']} \\")
            L.append(f"    --train-input {cfg['train_input']} \\")
            L.append(f"    --epochs {cfg['num_epochs']} --lr {_fmt_lr(cfg['learning_rate'])} --seed {cfg['seed']} \\")
            L.append(f"    --keep-model --run-tag final_{cfg['train_input']}_e{cfg['num_epochs']}_lr{_fmt_lr(cfg['learning_rate'])} \\")
            L.append(f"    --out runs_8/final")
            L.append("```")
            L.append("")
    else:
        L.append("_(no step-3 cells found)_")
        L.append("")

    # Step 4 / 5 — ParlaSent grids (if present)
    if step4:
        L.extend(render_grid_section(
            step4, metric, anchor_src,
            "Step 4 — ParlaSent + GOLD · epoch × LR grid (+ e10 extension)"))
    if step5:
        L.extend(render_grid_section(
            step5, metric, anchor_src,
            "Step 5 — ParlaSent + ASR · epoch × LR grid (+ e10 extension)"))

    # Step 6 — context window ablation (if present)
    if step6:
        L.append("## Step 6 — ParlaSent + GOLD · context window ablation")
        L.append("")
        L.append("Recipe fixed at e4 / lr8e-6 / s42. Compare these rows to the "
                 "sweep-2 step-4 champion (W=0) F1_3 = 0.467 on ROG-asr-full.")
        L.append("")
        L.append("| Train input | " + " | ".join(EVAL_SET_SHORT[s] for s in EVAL_SETS_ORDER) + " |")
        L.append("|---|" + "|".join("---:" for _ in EVAL_SETS_ORDER) + "|")
        for c in step6:
            ti = c["summary"].get("config", {}).get("train_input", "?")
            row = [ti]
            for src in EVAL_SETS_ORDER:
                v = _metrics_for(c["summary"], src).get(metric)
                row.append(_fmt(v))
            L.append("| " + " | ".join(row) + " |")
        L.append("")
        # champion on the anchor
        champ = pick_step3_champion(step6, metric, anchor_src)
        if champ:
            c = champ["cell"]
            L.append(f"**Context champion by `{metric}` on `{anchor_src}`:** "
                     f"`{c['tag']}` → value = **{_fmt(champ['value'])}**  "
                     f"(baseline W=0 from sweep 2 = 0.467 — compare).")
            L.append("")

    # Noise bar + final — these are the n-seed sample at the champion cell.
    # Dedupe by seed: if `final_s42` and `noisebar_s42` both exist (same
    # deterministic result), keep the `final_` cell and drop the noise-bar
    # duplicate so mean/σ aren't skewed.
    seen_seeds = set()
    seed_cells = []
    for c in stepF + stepN:   # stepF first → priority
        seed = c["summary"].get("config", {}).get("seed")
        if seed in seen_seeds:
            continue
        seen_seeds.add(seed)
        seed_cells.append(c)
    # Re-sort by seed ascending for display stability.
    seed_cells.sort(key=lambda c: c["summary"].get("config", {}).get("seed", 0))
    if seed_cells:
        L.append("## Seed noise bar (n = " + str(len(seed_cells)) + ")")
        L.append("")
        L.append("Per-run F1_3 then per-eval-set mean ± std across seeds. "
                 "The published checkpoint is whichever `final_*` cell "
                 "has `--keep-model` saved.")
        L.append("")
        L.append("| run_tag | " + " | ".join(EVAL_SET_SHORT[s] for s in EVAL_SETS_ORDER) + " |")
        L.append("|---|" + "|".join("---:" for _ in EVAL_SETS_ORDER) + "|")
        for c in seed_cells:
            row = [c["tag"]]
            for src in EVAL_SETS_ORDER:
                v = _metrics_for(c["summary"], src).get(metric)
                row.append(_fmt(v))
            L.append("| " + " | ".join(row) + " |")
        L.append("")

        # Mean ± std per eval set across the n cells.
        import math
        L.append("| summary | " + " | ".join(EVAL_SET_SHORT[s] for s in EVAL_SETS_ORDER) + " |")
        L.append("|---|" + "|".join("---:" for _ in EVAL_SETS_ORDER) + "|")
        means, stds = ["mean"], ["std"]
        both = ["mean ± σ"]
        for src in EVAL_SETS_ORDER:
            vals = [_metrics_for(c["summary"], src).get(metric) for c in seed_cells]
            vals = [v for v in vals if v is not None]
            if len(vals) >= 2:
                m = sum(vals) / len(vals)
                var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)  # sample std
                s = math.sqrt(var)
                means.append(f"{m:.3f}")
                stds.append(f"{s:.3f}")
                both.append(f"{m:.3f} ± {s:.3f}")
            elif len(vals) == 1:
                means.append(f"{vals[0]:.3f}")
                stds.append("—")
                both.append(f"{vals[0]:.3f} ± —")
            else:
                means.append("—"); stds.append("—"); both.append("—")
        L.append("| " + " | ".join(means) + " |")
        L.append("| " + " | ".join(stds) + " |")
        L.append("| " + " | ".join(both) + " |")
        L.append("")
        L.append("Copy the `mean ± σ` row into the headline table in "
                 "`published_models/rogsent-sl/README.md`.")
        L.append("")

    # Confusion wall note
    L.append("## Confusion walls (for the model card)")
    L.append("")
    L.append("3×5 payloads emitted as `confusion_wall_xlmrl.json` (from step 2a) and "
             "`confusion_wall_parlasent.json` (from step 2b). Each entry is a 3×3 "
             f"3-class confusion (rows=gold, cols=pred; {LABELS_3}).")
    L.append("")

    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Plotting (soft-dep)
# ---------------------------------------------------------------------------
def plot_step3_heatmap(step3_cells, metric, anchor_src, out_path):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print(f"  [skip] matplotlib not available — no heatmap written.")
        return
    if not step3_cells:
        return
    epochs = sorted({c["summary"]["config"]["num_epochs"] for c in step3_cells})
    lrs    = sorted({c["summary"]["config"]["learning_rate"] for c in step3_cells})
    M = np.full((len(epochs), len(lrs)), np.nan)
    for c in step3_cells:
        cfg = c["summary"]["config"]
        i = epochs.index(cfg["num_epochs"])
        j = lrs.index(cfg["learning_rate"])
        v = _metrics_for(c["summary"], anchor_src).get(metric)
        if v is not None:
            M[i, j] = v

    fig, ax = plt.subplots(figsize=(1.6 * len(lrs) + 2, 1.0 * len(epochs) + 2))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0.2, vmax=0.7)
    ax.set_xticks(range(len(lrs)));    ax.set_xticklabels([_fmt_lr(lr) for lr in lrs])
    ax.set_yticks(range(len(epochs))); ax.set_yticklabels([str(e) for e in epochs])
    ax.set_xlabel("learning rate")
    ax.set_ylabel("epochs")
    ax.set_title(f"step-3 · {metric} on {anchor_src}")
    for i in range(len(epochs)):
        for j in range(len(lrs)):
            v = M[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        color="black" if 0.35 < v < 0.6 else "white", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_confusion_wall(wall: dict, title: str, out_path: Path):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print(f"  [skip] matplotlib not available — no confusion wall written.")
        return
    if not wall:
        return
    rows = [t for t in TRAIN_INPUTS_ORDER if t in wall]
    cols = EVAL_SETS_ORDER
    fig, axes = plt.subplots(len(rows), len(cols),
                             figsize=(2.3 * len(cols), 2.3 * len(rows)),
                             squeeze=False)
    for i, ti in enumerate(rows):
        for j, src in enumerate(cols):
            ax = axes[i][j]
            entry = wall.get(ti, {}).get(src)
            if not entry or entry.get("confusion_3cls") is None:
                ax.set_axis_off()
                continue
            cm = np.asarray(entry["confusion_3cls"], dtype=float)
            # row-normalize for per-class recall intuition
            rowsum = cm.sum(axis=1, keepdims=True)
            rowsum[rowsum == 0] = 1
            cmn = cm / rowsum
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for a in range(3):
                for b in range(3):
                    v = cmn[a, b]
                    ax.text(b, a, f"{v:.2f}", ha="center", va="center",
                            color="white" if v > 0.55 else "black", fontsize=8)
            ax.set_xticks(range(3)); ax.set_xticklabels(["N", "0", "P"], fontsize=8)
            ax.set_yticks(range(3)); ax.set_yticklabels(["N", "0", "P"], fontsize=8)
            f13 = entry.get("macro_f1_3cls")
            n = entry.get("n")
            title_str = f"{EVAL_SET_SHORT[src]}\nF1_3={_fmt(f13)} · n={n}"
            if j == 0:
                title_str = f"train={ti}\n" + title_str
            ax.set_title(title_str, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_dir", type=Path, help="runs_8/sweep_<stamp>/")
    ap.add_argument("--out", type=Path, default=None,
                    help="Report dir (default: <sweep_dir>/_report/)")
    ap.add_argument("--metric", default="macro_f1_3cls",
                    choices=["macro_f1_3cls", "macro_f1_6cls", "acc_3cls",
                             "acc_6cls", "mae", "spearman"],
                    help="Primary metric for headline tables + champion pick.")
    ap.add_argument("--anchor", default="rog_dia_full_asr",
                    choices=EVAL_SETS_ORDER,
                    help="Eval set used as the champion-picking anchor in step 3.")
    ap.add_argument("--no-plots", action="store_true",
                    help="Skip matplotlib plots (CSV + MD only).")
    args = ap.parse_args()

    if not args.sweep_dir.exists():
        sys.exit(f"missing sweep dir: {args.sweep_dir}")
    report_dir = args.out or (args.sweep_dir / "_report")
    report_dir.mkdir(parents=True, exist_ok=True)

    cells = scan_cells(args.sweep_dir)
    print(f"scanned {len(cells)} cells under {args.sweep_dir}")
    for c in cells:
        print(f"  [{c['step']:>2}] {c['tag']}")

    step1  = [c for c in cells if c["step"] == "1"]
    step2a = [c for c in cells if c["step"] == "2a"]
    step2b = [c for c in cells if c["step"] == "2b"]
    step3  = [c for c in cells if c["step"] == "3"]

    cols = ["step", "tag", "backbone", "train_input", "epochs", "lr", "seed",
            "eval_set", "n", "mae", "spearman",
            "acc_3cls", "acc_6cls", "macro_f1_3cls", "macro_f1_6cls"]

    rows_step1 = [r for c in step1  for r in flat_rows(c, args.metric)]
    rows_step2 = [r for c in step2a + step2b for r in flat_rows(c, args.metric)]
    rows_step3 = [r for c in step3  for r in flat_rows(c, args.metric)]

    write_csv(report_dir / "step1_zshot.csv", rows_step1, cols)
    write_csv(report_dir / "step2_baseline.csv", rows_step2, cols)
    write_csv(report_dir / "step3_grid.csv", rows_step3, cols)
    print(f"  wrote {report_dir / 'step1_zshot.csv'}")
    print(f"  wrote {report_dir / 'step2_baseline.csv'}")
    print(f"  wrote {report_dir / 'step3_grid.csv'}")

    wall_xlmrl    = confusion_wall_for_backbone(cells, "2a")
    wall_parlasent = confusion_wall_for_backbone(cells, "2b")
    (report_dir / "confusion_wall_xlmrl.json").write_text(
        json.dumps(wall_xlmrl, indent=2))
    (report_dir / "confusion_wall_parlasent.json").write_text(
        json.dumps(wall_parlasent, indent=2))
    print(f"  wrote confusion_wall_*.json")

    md = render_summary_md(cells, args.metric, args.anchor)
    (report_dir / "summary.md").write_text(md)
    print(f"  wrote {report_dir / 'summary.md'}")

    if not args.no_plots:
        plot_step3_heatmap(step3, args.metric, args.anchor,
                           report_dir / f"heatmap_step3_{args.metric}.png")
        plot_confusion_wall(wall_xlmrl,     "Step 2a · XLM-R-L (baseline)",
                            report_dir / "confusion_wall_xlmrl.png")
        plot_confusion_wall(wall_parlasent, "Step 2b · ParlaSent backbone (baseline)",
                            report_dir / "confusion_wall_parlasent.png")

    print(f"\nreport ready at {report_dir}")
    print(f"to download: `tar czf sweep_report.tgz -C {args.sweep_dir.parent} "
          f"{args.sweep_dir.name}/_report`")


if __name__ == "__main__":
    main()

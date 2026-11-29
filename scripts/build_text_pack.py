#!/usr/bin/env python3
"""Build the text-side deliverable pack from local post-fix runs.

Reads from runs/from_remote/{pack_for_publish,marathon_20261129,Full_ROG_dia-v2_OR_test}/
and writes to published_results/text/.

Pack layout:
  text/
    corpus_stats.{csv,md}                 (already produced by prep_corpus_stats.py)
    local_finetune/
      matrix_long.csv                     — merged POSTFIX + matched-P + marathon with batch_source/seed/epochs
      matrix_f1_3_pivot.csv               — rows=cell, cols=test_source, values=F1_3
      matrix_spearman_pivot.csv           — same but Spearman ρ
    or_flash/
      runs_summary.csv                    — merged batch_results.csv's across all 12 Flash batches
      master.jsonl                        — per-instance predictions joined with text_gold + text_asr
    anchors.csv                           — majority / IAA / Flash best / ParlaSent 0shot headlines
    README.md
    SCHEMA.md

Run from repo root: python3 scripts/build_text_pack.py
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REMOTE = ROOT / "runs" / "from_remote"
OUT = ROOT / "published_results" / "text"

LOCAL_BATCHES = [
    # (batch_source tag, dir, provenance: {seed, epochs} per cell, or None → read from dir name)
    ("POSTFIX_9cell_20261126",
     REMOTE / "pack_for_publish" / "finetune_20261126_095153", {"seed": 42, "epochs": 4}),
    ("matchedP_8cell_20261127",
     REMOTE / "pack_for_publish" / "finetune_20261127_122919", {"seed": 42, "epochs": 4}),
]


def collect_local_finetune() -> list[dict]:
    rows: list[dict] = []
    # 1. Batched POSTFIX + matched-P (single seed, epoch from config at run time)
    for tag, d, provenance in LOCAL_BATCHES:
        csvp = d / "analysis" / "matrix_long.csv"
        if not csvp.exists():
            print(f"  [skip] {tag}: {csvp} not found")
            continue
        with open(csvp) as f:
            for r in csv.DictReader(f):
                r["batch_source"] = tag
                r["seed"] = provenance["seed"]
                r["epochs"] = provenance["epochs"]
                r["run_dir"] = str(d.relative_to(ROOT))
                rows.append(r)
        print(f"  [read] {tag} <- {csvp.relative_to(ROOT)}")

    # 2. Marathon per-cell dirs (3 seeds × 5 mixtures × e=15)
    marathon_base = REMOTE / "marathon_20261129" / "runs"
    for d in sorted(marathon_base.glob("finetune_marathon_*")):
        if not d.is_dir():
            continue
        m = re.match(r"finetune_marathon_(rfull|ctxw|ga)_s(\d+)_", d.name)
        if not m:
            continue
        seed = int(m.group(2))
        csvp = d / "analysis" / "matrix_long.csv"
        if not csvp.exists():
            continue
        with open(csvp) as f:
            for r in csv.DictReader(f):
                r["batch_source"] = "marathon_20261129"
                r["seed"] = seed
                r["epochs"] = 15
                r["run_dir"] = str(d.relative_to(ROOT))
                rows.append(r)
    print(f"  [read] marathon_20261129 ({len(rows)} rows total after marathon)")

    # Normalize the renamed test_source label for pre-rename cells.
    for r in rows:
        if r.get("test_source") == "rog_dia":
            r["test_source"] = "rog_dia_2s"
    return rows


def write_local_finetune(rows: list[dict]) -> None:
    out_dir = OUT / "local_finetune"
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = [
        "batch_source", "backbone_short", "mixture", "seed", "epochs",
        "test_source", "test_n", "status",
        "macro_f1_3cls", "macro_f1_6cls", "acc_3cls", "acc_6cls",
        "spearman", "r2", "mae",
        "rec_neg", "rec_neu", "rec_pos", "prec_neg", "prec_neu", "prec_pos",
        "train_n", "elapsed_sec", "run_dir",
    ]
    with open(out_dir / "matrix_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  [write] {out_dir / 'matrix_long.csv'}  n_rows={len(rows)}")

    # Pivots: rows = (batch, backbone, mixture, seed, epochs), cols = test_source
    def pivot(metric: str, name: str) -> None:
        test_sources = sorted({r["test_source"] for r in rows})
        buckets: dict[tuple, dict] = {}
        for r in rows:
            key = (r["batch_source"], r["backbone_short"], r["mixture"],
                   r["seed"], r["epochs"])
            b = buckets.setdefault(key, {})
            v = r.get(metric, "")
            if v not in ("", None):
                try:
                    b[r["test_source"]] = float(v)
                except ValueError:
                    pass
        out = out_dir / name
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["batch_source", "backbone", "mixture", "seed", "epochs"] + test_sources)
            for key in sorted(buckets):
                row = list(key) + [buckets[key].get(ts, "") for ts in test_sources]
                w.writerow(row)
        print(f"  [write] {out}  (metric={metric}, cells={len(buckets)})")

    pivot("macro_f1_3cls", "matrix_f1_3_pivot.csv")
    pivot("spearman", "matrix_spearman_pivot.csv")


def _macro_f1(golds: list[str], preds: list[str], classes: list[str]) -> float:
    f1s = []
    for c in classes:
        tp = sum(1 for g, p in zip(golds, preds) if g == c and p == c)
        fp = sum(1 for g, p in zip(golds, preds) if g != c and p == c)
        fn = sum(1 for g, p in zip(golds, preds) if g == c and p != c)
        if tp == 0 and (fp == 0 or fn == 0):
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


LABELS_3_OR = ["negative", "neutral", "positive"]
LABELS_6_OR = [
    "predominantlyNegative", "mixedNegative", "neutralNegative",
    "neutralPositive", "mixedPositive", "predominantlyPositive",
]


def _compute_metrics_from_predictions(run_dir: Path) -> dict | None:
    preds_path = run_dir / "predictions.jsonl"
    meta_path = run_dir / "meta.json"
    if not preds_path.exists():
        return None
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    class_scheme = None
    golds: list[str] = []
    preds: list[str] = []
    n = 0
    n_parsed = 0
    cost = 0.0
    with open(preds_path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            n += 1
            class_scheme = d.get("class_scheme") or class_scheme
            cost += float(d.get("cost_usd") or 0.0)
            if not d.get("parse_ok"):
                continue
            g = d.get("gold_for_scheme")
            p = d.get("parsed_label")
            if g is None or p is None:
                continue
            n_parsed += 1
            golds.append(g)
            preds.append(p)
    if not golds:
        return None
    classes = LABELS_3_OR if class_scheme == "3cls" else LABELS_6_OR
    f1 = _macro_f1(golds, preds, classes)
    acc = sum(1 for g, p in zip(golds, preds) if g == p) / len(golds)
    return {
        "run_id":          meta.get("run_id") or run_dir.name,
        "n":               str(n),
        "n_parsed":        str(n_parsed),
        "parse_rate":      f"{n_parsed / n:.4f}" if n else "0",
        "accuracy_parsed": f"{acc:.6f}",
        "macro_f1":        f"{f1:.6f}",
        "spearman_rho":    "",   # not computed here; derive from CSV when available
        "ordinal_mae":     "",
        "cost_usd":        f"{cost:.4f}",
        "elapsed_sec":     f"{meta.get('elapsed_sec', '')}",
        "classes":         class_scheme or "",
        "model":           _infer_model_from_run_id(meta.get("run_id") or run_dir.name),
        "shot":            _infer_shot_from_run_id(meta.get("run_id") or run_dir.name),
        "protocol":        "api",
        "modality":        "text",
    }


def _infer_model_from_run_id(run_id: str) -> str:
    for m in ("flash", "haiku", "gpt-5", "luna", "carbon"):
        if m in run_id.lower():
            return m
    return "unknown"


def _infer_shot_from_run_id(run_id: str) -> str:
    rid = run_id.lower()
    if "0shot" in rid:
        return "0shot"
    if "fshot" in rid or "18shot" in rid:
        return "fshot"
    return "unknown"


def collect_or_flash() -> tuple[list[dict], Path]:
    base = REMOTE / "Full_ROG_dia-v2_OR_test"
    summary_rows: list[dict] = []
    all_batches = sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("batch_"))
    for b in all_batches:
        bres = b / "batch_results.csv"
        if bres.exists():
            with open(bres) as f:
                for r in csv.DictReader(f):
                    r["batch_dir"] = b.name
                    summary_rows.append(r)
            print(f"  [read] {b.name}  ({sum(1 for _ in open(bres)) - 1} runs, pre-computed)")
        else:
            # Compute metrics from per-run predictions.jsonl
            n_added = 0
            for run_dir in sorted(p for p in b.iterdir() if p.is_dir()):
                m = _compute_metrics_from_predictions(run_dir)
                if m is None:
                    continue
                m["batch_dir"] = b.name
                summary_rows.append(m)
                n_added += 1
            print(f"  [calc] {b.name}  ({n_added} runs, computed from predictions)")
    return summary_rows, base


def write_or_flash_summary(rows: list[dict]) -> None:
    out_dir = OUT / "or_flash"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "batch_dir", "run_id", "modality", "model", "protocol", "shot", "classes",
        "n", "n_parsed", "parse_rate",
        "accuracy_parsed", "macro_f1", "spearman_rho", "ordinal_mae",
        "cost_usd", "elapsed_sec", "is_primary",
    ]
    with open(out_dir / "runs_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  [write] {out_dir / 'runs_summary.csv'}  n_runs={len(rows)}")


def write_or_flash_master(or_base: Path) -> None:
    """Merge per-instance predictions from all runs; join text_gold + text_asr."""
    out_dir = OUT / "or_flash"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build instance_id -> {text_gold, text_asr} lookup from the ASR JSONL.
    asr_path = ROOT / "data" / "rog_dialog_v2_instance_ASR.jsonl"
    gold_asr: dict[str, dict] = {}
    with open(asr_path) as f:
        for line in f:
            row = json.loads(line)
            gold_asr[row["instance_id"]] = {
                "text_gold": row.get("text_gold") or row.get("text"),
                "text_asr":  row.get("text_asr"),
            }
    print(f"  [index] {len(gold_asr)} instance_ids from {asr_path.relative_to(ROOT)}")

    master_path = out_dir / "master.jsonl"
    n_lines = 0
    with open(master_path, "w") as out_f:
        for batch_dir in sorted(p for p in or_base.iterdir() if p.is_dir() and p.name.startswith("batch_")):
            for run_dir in sorted(p for p in batch_dir.iterdir() if p.is_dir()):
                preds = run_dir / "predictions.jsonl"
                if not preds.exists():
                    continue
                with open(preds) as f:
                    for line in f:
                        p = json.loads(line)
                        iid = p.get("instance_id") or p.get("target_instance_id")
                        meta = gold_asr.get(iid, {})
                        rec = {
                            "batch_dir":    batch_dir.name,
                            "run_id":       p.get("run_id") or run_dir.name,
                            "instance_id":  iid,
                            "class_scheme": p.get("class_scheme"),
                            "context_mode": p.get("context_mode"),
                            "parsed_label": p.get("parsed_label"),
                            "gold_for_scheme": p.get("gold_for_scheme"),
                            "parse_ok":     p.get("parse_ok"),
                            "output_text":  p.get("output_text"),
                            "cost_usd":     p.get("cost_usd"),
                            "text_gold":    meta.get("text_gold"),
                            "text_asr":     meta.get("text_asr"),
                        }
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n_lines += 1
    print(f"  [write] {master_path}  n_lines={n_lines}")


def write_anchors() -> None:
    rows = [
        # (label, F1_3, n, test_source, provenance)
        ("majority_floor",          "0.278", "2233", "rog_dia_full",      "predict neutral always"),
        ("parlasent_0shot",         "0.457", "434",  "rog_dia_2s",        "classla/xlm-r-parlasent 0shot, 2s-filtered"),
        ("best_local_text_gold",    "0.487", "2233", "rog_dia_full",      "xlm-r-parlasent × R_full × 4ep (POSTFIX 9-cell)"),
        ("best_local_text_asr",     "0.464", "2233", "rog_dia_full_asr",  "xlm-r-parlasent × R_full × 4ep (POSTFIX 9-cell)"),
        ("best_local_text_2s_gold", "0.541", "434",  "rog_dia_2s",        "R_full_ctxw20 × e=15 × 3 seeds, marathon_20261129"),
        ("best_api_flash_gold",     "0.621", "2233", "rog_dia_full",      "Flash 0shot W=40 3cls, Full ROG"),
        ("best_api_flash_asr",     "0.567", "2233", "rog_dia_full_asr",  "Flash 0shot W=40 3cls, Chirp-3 ASR"),
        ("best_local_audio",        "0.395", "2233", "rog_dia_full",      "xls-r-300m × R_full · sqrt · e20"),
        ("iaa_ceiling",             "0.708", "2232", "rog_dia_full",      "annotator ↔ curator, full ROG"),
    ]
    out = OUT / "anchors.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["anchor", "f1_3", "n", "test_source", "provenance"])
        for r in rows:
            w.writerow(r)
    print(f"  [write] {out}")


def write_readme_and_schema() -> None:
    readme = OUT.parent / "README.md"
    readme.write_text(
        "# Published results — text track\n\n"
        "Snapshot of the post-fix (≥ 2026-11-26) text-sentiment deliverable "
        "for ROG-Dialog v2.\n\n"
        "## Layout\n\n"
        "- `text/corpus_stats.{csv,md}` — per test-slice n, word/duration stats, label distribution.\n"
        "  Generator: `scripts/1_data_prep/prep_corpus_stats.py`.\n"
        "- `text/local_finetune/matrix_long.csv` — one row per (batch × backbone × mixture × seed × epochs × test_source).\n"
        "  Sources: POSTFIX 9-cell (2026-11-26), matched-P 8-cell (2026-11-27), marathon (2026-11-29).\n"
        "- `text/local_finetune/matrix_{f1_3,spearman}_pivot.csv` — rows=cell, cols=test_source.\n"
        "- `text/or_flash/runs_summary.csv` — merged batch_results.csv for all 12 Flash OR batches.\n"
        "- `text/or_flash/master.jsonl` — per-instance predictions, joined with text_gold + text_asr.\n"
        "- `text/anchors.csv` — headline table (floor / ceilings / best per route).\n"
        "- `text/marathon_20261129/` — marathon-specific CSVs + per-cell summary.\n\n"
        "## Dev-metric fix (2026-11-26)\n\n"
        "Best-epoch selection now restricted to `rog_dia_full_asr` dev slice (Spearman ρ). "
        "Pre-fix cells are NOT in this pack.\n\n"
        "## Naming convention\n\n"
        "- `rog_dia_2s` = ROG-Dialog v2 test, filtered to 2–20 s duration (n=434).\n"
        "  Pre-rename cells wrote `rog_dia`; the pack build normalizes to `rog_dia_2s`.\n"
        "- `rog_dia_full` = unfiltered ROG test (n=2233).\n"
        "- `rog_dia_full_asr` = same rows, Chirp-3 ASR transcripts.\n\n"
        "## Audio track\n\n"
        "Not in this pack. SSP freeze-matrix + 6-cls recipe tuning pending.\n",
        encoding="utf-8",
    )
    print(f"  [write] {readme}")

    schema = OUT / "SCHEMA.md"
    schema.write_text(
        "# Schema reference\n\n"
        "## `local_finetune/matrix_long.csv`\n\n"
        "| column | meaning |\n|---|---|\n"
        "| batch_source | human tag for the run batch (e.g. `POSTFIX_9cell_20261126`) |\n"
        "| backbone_short | one of `xlm-roberta-large`, `xlm-r-parla`, `xlm-r-parlasent` |\n"
        "| mixture | training mixture key from `utils_text_finetune.MIXTURES` |\n"
        "| seed | random seed for the training run |\n"
        "| epochs | number of fine-tune epochs |\n"
        "| test_source | test slice evaluated; one of `rog_dia_2s`, `rog_dia_full`, `rog_dia_full_asr`, `parlasent_sl`, `parlaspeech_si` |\n"
        "| test_n | number of test instances |\n"
        "| macro_f1_3cls | macro F1 on the 3-class {neg, neu, pos} task (primary metric) |\n"
        "| macro_f1_6cls | macro F1 on the 6-class ordinal task |\n"
        "| spearman | Spearman ρ between predicted scalar and gold ordinal (dev metric also) |\n"
        "| r2 | coefficient of determination on the regression target |\n"
        "| mae | mean absolute error on the regression target |\n"
        "| rec_neg/neu/pos, prec_neg/neu/pos | per-class recall and precision on 3-cls |\n"
        "| train_n | training-set size for the mixture |\n"
        "| elapsed_sec | wall-clock seconds for the training run |\n"
        "| run_dir | path to the source run directory (relative to repo root) |\n\n"
        "## `or_flash/runs_summary.csv`\n\n"
        "| column | meaning |\n|---|---|\n"
        "| batch_dir | source batch directory under `Full_ROG_dia-v2_OR_test/` |\n"
        "| run_id | OpenRouter run identifier |\n"
        "| model | model slug (e.g. `flash`, `haiku`, `gpt-5`) |\n"
        "| protocol | `api` for OpenRouter |\n"
        "| shot | `0shot` or `18fshot` |\n"
        "| classes | `3cls` or `6cls` |\n"
        "| n, n_parsed, parse_rate | total eval instances, successfully parsed, parse rate |\n"
        "| accuracy_parsed, macro_f1 | accuracy on parsed subset, macro F1 (3-cls or 6-cls) |\n"
        "| spearman_rho, ordinal_mae | regression metrics on the ordinal scale |\n"
        "| cost_usd, elapsed_sec | run cost and wall-clock seconds |\n\n"
        "## `or_flash/master.jsonl`\n\n"
        "One JSON object per (batch × run × instance):\n\n"
        "```\n"
        "{\n"
        '  "batch_dir":   str,\n'
        '  "run_id":      str,\n'
        '  "instance_id": str,\n'
        '  "pred_label":  int | null,\n'
        '  "gold_label":  int,\n'
        '  "raw_output":  str,\n'
        '  "text_gold":   str,\n'
        '  "text_asr":    str | null\n'
        "}\n"
        "```\n\n"
        "`text_gold` and `text_asr` are joined from `data/rog_dialog_v2_instance_ASR.jsonl` "
        "so every row carries both surface forms independently of the batch's input.\n\n"
        "## `anchors.csv`\n\n"
        "The headline table for the overview: majority floor, IAA ceiling, best of each route. "
        "Columns: `anchor, f1_3, n, test_source, provenance`.\n",
        encoding="utf-8",
    )
    print(f"  [write] {schema}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("== local fine-tune ==")
    local = collect_local_finetune()
    write_local_finetune(local)
    print()
    print("== OR Flash ==")
    or_rows, or_base = collect_or_flash()
    write_or_flash_summary(or_rows)
    write_or_flash_master(or_base)
    print()
    print("== anchors + docs ==")
    write_anchors()
    write_readme_and_schema()


if __name__ == "__main__":
    main()

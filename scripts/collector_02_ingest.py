#!/usr/bin/env python3
"""Ingest discovered run leaves into collected/*.jsonl.

Reads one or more discovery CSVs (from collector_01_discover.py),
dispatches each leaf to the right adapter, writes:

    collected/models.jsonl                                  (one row per model_id)
    collected/results_rog_dia_v2_full.jsonl
    collected/results_rog_dia_v2_full_asr.jsonl
    collected/results_rog_dia_v2_2s.jsonl
    collected/results_parlasent_sl.jsonl
    collected/results_parlaspeech_si_matched.jsonl          (with source_tag per row)
    collected/_aux/results_rog_dia_v1_tiny.jsonl
    collected/_aux/results_parlaspeech_si_full.jsonl

Idempotence: this script does a FULL rewrite of collected/ on every run.
Easy mental model — re-discover + re-ingest to get a fresh pass. If a run
folder is deleted, the next ingest drops it from the collection.

Dedup across hosts: `remote` wins over `local`. For OR batches that only
live on local, `local` is used. The (model_id, config_hash) tuple is the
dedup key.

Usage:
    python scripts/collector_02_ingest.py \\
        --discovery collected/_discovered_local.csv \\
        --discovery collected/_discovered_remote.csv \\
        --matched-ids data/parlaspeech_v4_si_matched_to_rog.jsonl \\
        --out-root collected
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collector_common import (  # noqa: E402
    EVAL_FILES, MODELS_FILE,
    parse_eval_from_fname, canon_eval, map_or_eval_tag_to_canon,
    slug_from_folder, config_hash,
    guess_chapter, guess_chapter_from_run_folder,
)

HOST_PRIORITY = {"remote": 3, "marathon": 2, "local": 1}


# ------------------------------------------------------------------- helpers

def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _dump_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str))
            f.write("\n")


def _load_matched_ids(path):
    if not os.path.exists(path):
        print(f"warn: --matched-ids {path} not found; si_full_extract step will be skipped",
              file=sys.stderr)
        return set()
    ids = set()
    for r in _load_jsonl(path):
        iid = r.get("instance_id")
        if iid:
            ids.add(iid)
    return ids


# ---------------------------------------------------------- local-FT adapter

_LOCAL_FT_HPARAM_KEYS = (
    "learning_rate", "num_epochs", "batch_size", "max_length",
    "weight_decay", "warmup_fraction", "grad_accum", "max_grad_norm",
    "label_smoothing", "dataloader_num_workers",
)


def ingest_local_ft(leaf_path, host):
    try:
        with open(os.path.join(leaf_path, "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"skip {leaf_path}: {e}", file=sys.stderr)
        return None, {}

    cfg = summary.get("config", {}) or {}
    seed = cfg.get("seed")
    slug = slug_from_folder(leaf_path, f"s{seed}" if seed is not None else "")
    chash = config_hash(cfg)
    model_id = f"{slug}-{chash}"

    model_meta = {
        "model_id":        model_id,
        "config_hash":     chash,
        "infra":           "local_ft",
        "modality":        "text",
        "backbone":        cfg.get("backbone"),
        "train_input":     cfg.get("train_input"),
        "context_mode":    cfg.get("context_mode"),
        "context_words":   cfg.get("context_words"),
        "causal":          cfg.get("causal"),
        "seed":            seed,
        "hparams":         {k: cfg[k] for k in _LOCAL_FT_HPARAM_KEYS if k in cfg},
        "best_dev_source": summary.get("best_dev_source") or cfg.get("best_dev_source"),
        "best_dev_metric": summary.get("best_dev_metric") or cfg.get("best_metric"),
        "best_dev_value":  summary.get("best_dev_value"),
        "train_sec":       summary.get("train_sec"),
        "chapter":         guess_chapter_from_run_folder(leaf_path),
        "script":          None,          # local FT doesn't log argv; leave for later
        "run_folder":      leaf_path,
        "host":            host,
        "run_tag":         cfg.get("run_tag"),
        "metric_claim":    {
            canon_eval(src) or src: {
                "n":            m.get("n"),
                "macro_f1_3":   m.get("macro_f1_3cls"),
                "macro_f1_6":   m.get("macro_f1_6cls"),
                "spearman":     m.get("spearman"),
                "mae":          m.get("mae"),
                "r2":           m.get("r2"),
            }
            for src, m in (summary.get("metrics_by_test") or {}).items()
        },
    }

    pred_rows = defaultdict(list)
    for fname in os.listdir(leaf_path):
        if not (fname.startswith("predictions_") and fname.endswith(".jsonl")):
            continue
        eval_raw, render = parse_eval_from_fname(fname)
        canon = canon_eval(eval_raw)
        if canon is None:
            continue
        for r in _load_jsonl(os.path.join(leaf_path, fname)):
            pred_rows[canon].append({
                "instance_id": r.get("instance_id"),
                "model_id":    model_id,
                "gold_scalar": r.get("gold_scalar"),
                "gold_6cls":   r.get("gold_6cls"),
                "gold_3cls":   r.get("gold_3cls"),
                "pred_scalar": r.get("pred_scalar"),
                "pred_6cls":   r.get("pred_6cls"),
                "pred_3cls":   r.get("pred_3cls"),
                "render":      render,
                "pred_payload": None,
            })

    return model_meta, pred_rows


# ------------------------------------------------------------ OR-batch adapter

def ingest_or_leaf(leaf_path, host):
    parent = os.path.dirname(leaf_path)
    bmeta_path = os.path.join(parent, "batch_meta.json")
    try:
        with open(bmeta_path, encoding="utf-8") as f:
            bmeta = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"skip {leaf_path}: no batch_meta ({e})", file=sys.stderr)
        return None, {}

    leaf_name = os.path.basename(leaf_path)
    run_entry = next(
        (r for r in bmeta.get("runs", [])
         if r.get("run_id") == leaf_name
         or (r.get("config") or {}).get("run_id") == leaf_name),
        None,
    )
    cfg = (run_entry or {}).get("config", {}) or {}
    chash = config_hash({**cfg, "batch_id": bmeta.get("batch_id")})
    slug = slug_from_folder(leaf_name)
    model_id = f"{slug}-{chash}"

    canon = map_or_eval_tag_to_canon(bmeta.get("eval_tag"), bmeta, cfg)
    script = (bmeta.get("argv") or [""])[0] or None

    # `infra` defaults to "openrouter" for historical OR batches. Local-inference
    # batches (e.g. vLLM-run GaMS from scripts/11_gams_text/) can override by
    # setting cfg.infra = "vllm-local" (or similar) in batch_meta.
    model_meta = {
        "model_id":        model_id,
        "config_hash":     chash,
        "infra":           cfg.get("infra") or "openrouter",
        "modality":        cfg.get("modality", "text"),
        "openrouter_model": cfg.get("model"),
        "model_name":      cfg.get("model_name"),
        "shot_mode":       cfg.get("shot_mode"),
        "class_scheme":    cfg.get("class_scheme"),
        "context_mode":    cfg.get("context_mode"),
        "context_words":   cfg.get("context_words"),
        "causal":          cfg.get("causal"),
        "target_marker":   cfg.get("target_marker"),
        "cost_usd":        (run_entry or {}).get("total_cost_usd"),
        "elapsed_sec":     (run_entry or {}).get("elapsed_sec"),
        "n_instances":     (run_entry or {}).get("n_instances"),
        "n_http_ok":       (run_entry or {}).get("n_http_ok"),
        "n_errors":        (run_entry or {}).get("n_errors"),
        "n_parsed_ok":     (run_entry or {}).get("n_parsed_ok"),
        "script":          script,
        "chapter":         guess_chapter(script) or guess_chapter_from_run_folder(leaf_path),
        "run_folder":      leaf_path,
        "host":            host,
        "batch_id":        bmeta.get("batch_id"),
        "ts_run":          (run_entry or {}).get("started_at") or bmeta.get("ts_start"),
        "eval_canon":      canon,
        "metric_claim":    {},  # OR batches don't precompute; verify step fills this in
    }

    # OR probes store the final label under `parsed_label` (normalized to the
    # requested class_scheme). Older/cleaner dumps may also carry pred_3cls /
    # pred_sent3 etc., so prefer those when present and fall back on parsed_label.
    scheme = cfg.get("class_scheme")

    pred_rows = defaultdict(list)
    for r in _load_jsonl(os.path.join(leaf_path, "predictions.jsonl")):
        parsed = r.get("parsed_label") if r.get("parse_ok") else None
        pred_3 = r.get("pred_3cls") or r.get("pred_sent3")
        pred_6 = r.get("pred_6cls") or r.get("pred_sent6")
        if parsed is not None:
            if scheme == "3cls" and pred_3 is None:
                pred_3 = parsed
            elif scheme == "6cls" and pred_6 is None:
                pred_6 = parsed
        pred_rows[canon].append({
            "instance_id":  r.get("instance_id") or r.get("target_instance_id"),
            "model_id":     model_id,
            "gold_scalar":  r.get("gold_scalar"),
            "gold_6cls":    r.get("gold_sent6") or r.get("gold_6cls"),
            "gold_3cls":    r.get("gold_sent3") or r.get("gold_3cls")
                            or r.get("gold_for_scheme"),
            "pred_scalar":  r.get("pred_scalar"),
            "pred_6cls":    pred_6,
            "pred_3cls":    pred_3,
            "render":       cfg.get("context_mode"),
            "pred_payload": r,  # Ivan's call: keep raw for OR, trim later
        })

    return model_meta, pred_rows


# -------------------------------------------------------- orchestration

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--discovery", action="append", required=True,
                    help="path to a discovery CSV (repeat for multiple hosts)")
    ap.add_argument("--matched-ids", default="data/parlaspeech_v4_si_matched_to_rog.jsonl",
                    help="JSONL of matched instance_ids used to extract si_full → matched")
    ap.add_argument("--out-root", default="collected")
    args = ap.parse_args()

    # Load + sort discovery rows by host priority (remote > marathon > local)
    disc = []
    for p in args.discovery:
        with open(p, encoding="utf-8") as f:
            disc.extend(csv.DictReader(f))
    disc.sort(key=lambda r: HOST_PRIORITY.get(r["host"], 0), reverse=True)

    matched_ids = _load_matched_ids(args.matched_ids)

    models = {}                                 # model_id -> meta (first-wins via host priority)
    eval_rows = defaultdict(list)               # canon -> list of pred rows
    seen_model_ids = set()
    drop_dupes = 0

    for d in disc:
        shape = d["shape"]
        path = d["abs_path"]
        host = d["host"]
        if shape.startswith("local_ft"):
            meta, preds = ingest_local_ft(path, host)
        elif shape.startswith("or_"):
            meta, preds = ingest_or_leaf(path, host)
        else:
            continue
        if not meta:
            continue
        mid = meta["model_id"]
        if mid in seen_model_ids:
            drop_dupes += 1
            continue
        seen_model_ids.add(mid)
        models[mid] = meta
        for canon, rows in preds.items():
            eval_rows[canon].extend(rows)

    # parlaspeech_si full → matched extraction
    if "AUX_SI_FULL" in eval_rows and matched_ids:
        extracted = [
            {**r, "source_tag": "si_full_extract"}
            for r in eval_rows["AUX_SI_FULL"]
            if r.get("instance_id") in matched_ids
        ]
        # Tag native matched runs too, for symmetry
        for r in eval_rows.get("parlaspeech_si_matched", []):
            r.setdefault("source_tag", "matched_run")
        eval_rows["parlaspeech_si_matched"] = \
            eval_rows.get("parlaspeech_si_matched", []) + extracted
        print(f"extracted {len(extracted)} rows from AUX_SI_FULL → parlaspeech_si_matched",
              file=sys.stderr)

    # Write
    os.makedirs(args.out_root, exist_ok=True)
    os.makedirs(os.path.join(args.out_root, "_aux"), exist_ok=True)

    _dump_jsonl(models.values(), os.path.join(args.out_root, "models.jsonl"))
    for canon, out_rel in EVAL_FILES.items():
        rows = eval_rows.get(canon, [])
        out_abs = os.path.join(args.out_root, os.path.relpath(out_rel, "collected"))
        _dump_jsonl(rows, out_abs)
        print(f"  {len(rows):>8d}  {out_abs}", file=sys.stderr)

    print(f"\n{len(models)} models  |  {drop_dupes} dupes dropped by host-priority",
          file=sys.stderr)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Single-engine deliverable fine-tuner for the Slovenian-text sentiment HF model.

Scope (locked 2026-11-30, see published_models/PLAN.md):
  - 2 backbones: FacebookAI/xlm-roberta-large, classla/xlm-r-parlasent.
  - 3 training inputs: GOLD (rog_dia_full), ASR (rog_dia_full_asr),
    GA (gold + asr same rows, label preserved).
  - 5 fixed test sets: rog_dia_full, rog_dia_2s, rog_dia_full_asr,
    parlasent_sl, parlaspeech_matched. Evaluated on every run.
  - Regression head (num_labels=1, problem_type='regression'), MSE loss,
    z-score label normalization fit on train pool.
  - Dev-driven best-epoch restore on `best_dev_source` (default
    `rog_dia_full_asr` — TODO: Ivan to confirm at write-up time).
  - No model persistence after predict: the HF checkpoint dir is deleted
    at the end of every run. The final published checkpoint is trained
    separately with --keep-model after the sweep picks the champion.
  - Warmup: 10 % of total training steps, computed from (n_train,
    batch_size, grad_accum, num_epochs). `warmup_ratio` is not used.

Usage (direct, single cell):
  python3 scripts/8_deliv_finetune_text/finetune.py \\
      --backbone FacebookAI/xlm-roberta-large \\
      --train-input GA \\
      --epochs 4 --lr 8e-6 --seed 42 \\
      --out runs_8/test_cell

Zero-shot eval (no training):
  python3 scripts/8_deliv_finetune_text/finetune.py \\
      --backbone classla/xlm-r-parlasent --eval-only \\
      --out runs_8/zshot_parlasent
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # scripts/8_deliv_finetune_text -> repo root


# ---------------------------------------------------------------------------
# Label space
# ---------------------------------------------------------------------------
LABELS_6 = [
    "predominantlyNegative", "mixedNegative", "neutralNegative",
    "neutralPositive",       "mixedPositive", "predominantlyPositive",
]
LABELS_3 = ["negative", "neutral", "positive"]
SENT_6_TO_3_IDX = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}
SENT_6_STR_TO_ORD = {l: i for i, l in enumerate(LABELS_6)}


# ---------------------------------------------------------------------------
# Readers (one per JSONL schema)
# ---------------------------------------------------------------------------
def _reader_parlasent(row):
    if row.get("sentiment_6_ord") is None:
        return None
    return {
        "text": row["text"],
        "label_scalar": float(row["sentiment_6_ord"]),
        "split": row.get("split", "train"),
        "instance_id": row["instance_id"],
    }


def _reader_rog_from_labels(row, duration_filter=None):
    """ROG-Dialog v2 JSONL — labels are nested under row['labels']['sentiment']
    as 6-class strings; we compute the ordinal on the fly."""
    s = (row.get("labels") or {}).get("sentiment")
    if s is None:
        return None
    ord6 = SENT_6_STR_TO_ORD.get(s)
    if ord6 is None:
        return None
    if duration_filter is not None:
        dur = row.get("end_t", 0) - row.get("start_t", 0)
        lo, hi = duration_filter
        if not (lo <= dur <= hi):
            return None
    return {
        "text": row["text"],
        "label_scalar": float(ord6),
        "split": row.get("split", "train"),
        "instance_id": row["instance_id"],
    }


def _reader_rog_full(row):
    return _reader_rog_from_labels(row, duration_filter=None)


def _reader_rog_2s(row):
    return _reader_rog_from_labels(row, duration_filter=(2.0, 20.0))


def _reader_parlaspeech_matched(row):
    """Flat schema from prep_parlaspeech_matched.py — sentiment_logit at top level."""
    logit = row.get("sentiment_logit")
    if logit is None:
        return None
    return {
        "text": row.get("text") or "",
        "label_scalar": float(logit),
        "split": row.get("split", "train"),
        "instance_id": row.get("id") or "ParlaSpeech-matched_?",
    }


# ---------------------------------------------------------------------------
# Source registry — paths are relative to ROOT.
# ---------------------------------------------------------------------------
SOURCES = {
    "parlasent_sl": {
        "path": "data/parlasent_sl_instance.jsonl",
        "reader": _reader_parlasent,
    },
    "rog_dia_full": {
        "path": "data/rog_dialog_v2_instance.jsonl",
        "reader": _reader_rog_full,
    },
    "rog_dia_2s": {
        "path": "data/rog_dialog_v2_instance.jsonl",
        "reader": _reader_rog_2s,
    },
    "rog_dia_full_asr": {
        "path": "data/rog_dialog_v2_instance_ASR.jsonl",
        "reader": _reader_rog_full,
    },
    "parlaspeech_matched": {
        "path": "data/parlaspeech_v4_si_matched_to_rog.jsonl",
        "reader": _reader_parlaspeech_matched,
    },
    # Context-windowed gold ROG (per-side-word window, [SPK*] / [TARGET] markers).
    # Same label as the plain gold row; just row['text'] is the rendered multi-turn
    # window. Built by data_prep/prep_rog_context.py --W {10,20,30}. Training with
    # these needs a larger max_length (~320 covers W=30).
    "rog_dia_full_ctxw10": {
        "path": "data/rog_dialog_v2_instance_ctxw10.jsonl",
        "reader": _reader_rog_full,
    },
    "rog_dia_full_ctxw20": {
        "path": "data/rog_dialog_v2_instance_ctxw20.jsonl",
        "reader": _reader_rog_full,
    },
    "rog_dia_full_ctxw30": {
        "path": "data/rog_dialog_v2_instance_ctxw30.jsonl",
        "reader": _reader_rog_full,
    },
}


# ---------------------------------------------------------------------------
# Training-input registry — ROG-only mixtures for the deliverable.
# ---------------------------------------------------------------------------
TRAIN_INPUTS = {
    "GOLD":        ["rog_dia_full"],
    "ASR":         ["rog_dia_full_asr"],
    "GA":          ["rog_dia_full", "rog_dia_full_asr"],
    # Context-windowed gold variants for the final context sweep.
    "GOLD_CTXW10": ["rog_dia_full_ctxw10"],
    "GOLD_CTXW20": ["rog_dia_full_ctxw20"],
    "GOLD_CTXW30": ["rog_dia_full_ctxw30"],
}


# The five eval sets. Always all five, every run.
EVAL_SOURCES_DEFAULT = [
    "rog_dia_full", "rog_dia_2s", "rog_dia_full_asr",
    "parlasent_sl", "parlaspeech_matched",
]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    backbone: str = "FacebookAI/xlm-roberta-large"
    train_input: str = "GA"
    max_length: int = 128
    batch_size: int = 32
    grad_accum: int = 1
    learning_rate: float = 8e-6
    num_epochs: int = 4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_fraction: float = 0.10  # converted to warmup_steps at train-time
    dataloader_num_workers: int = 2
    seed: int = 42
    # Dev: evaluated every epoch, drives best-epoch restore.
    dev_sources: list = field(default_factory=lambda: ["rog_dia_full", "rog_dia_full_asr"])
    # TODO: Ivan to confirm champion-picking rule at write-up time.
    # Tentative: ASR, matches expected deployment surface.
    best_dev_source: str = "rog_dia_full_asr"
    best_metric: str = "macro_f1_3cls"
    # Eval.
    eval_sources: list = field(default_factory=lambda: list(EVAL_SOURCES_DEFAULT))
    # Runtime.
    out_dir: str = "runs_8/cell"
    run_tag: str | None = None
    keep_model: bool = False
    eval_only: bool = False


def backbone_short(name):
    return name.rsplit("/", 1)[-1]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _load_jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_source(src_name, root):
    meta = SOURCES[src_name]
    p = root / meta["path"]
    if not p.exists():
        raise SystemExit(f"missing source JSONL for '{src_name}': {p} — "
                         f"run data_prep/* or build the ASR jsonl first.")
    out = []
    for row in _load_jsonl(p):
        rec = meta["reader"](row)
        if rec is None:
            continue
        rec["source"] = src_name
        out.append(rec)
    return out


def split_rows(rows, split):
    return [r for r in rows if r.get("split") == split]


def load_train_dev(cfg, root):
    """Return (train_rows, {src_name: dev_rows}). Dev sets are keyed per source
    for best-epoch restore on `cfg.best_dev_source`."""
    import random
    rng = random.Random(cfg.seed)
    train_all = []
    for src in TRAIN_INPUTS[cfg.train_input]:
        rows = load_source(src, root)
        t = split_rows(rows, "train")
        train_all.extend(t)
        print(f"  [train:{src}] n={len(t)}")

    dev_by_src = {}
    for name in cfg.dev_sources:
        rows = load_source(name, root)
        d = split_rows(rows, "dev")
        if not d:
            # ROG often has a dev split; if a source is missing one, carve 10 % off train.
            t = split_rows(rows, "train")
            rng.shuffle(t)
            n = max(1, len(t) // 10)
            d = t[:n]
            print(f"  [dev:{name}] n={len(d)} (carved from train)")
        else:
            print(f"  [dev:{name}] n={len(d)}")
        dev_by_src[name] = d

    rng.shuffle(train_all)
    return train_all, dev_by_src


def load_test_sets(cfg, root):
    out = {}
    for src in cfg.eval_sources:
        rows = load_source(src, root)
        t = split_rows(rows, "test")
        out[src] = t
        print(f"  [test:{src}] n={len(t)}")
    return out


# ---------------------------------------------------------------------------
# Label normalization (z-score fit on train pool only)
# ---------------------------------------------------------------------------
class LabelNormalizer:
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0

    def fit(self, labels):
        import statistics
        if len(labels) < 2:
            return self
        self.mean = statistics.fmean(labels)
        self.std = statistics.pstdev(labels) or 1.0
        return self

    def norm(self, y): return (y - self.mean) / self.std
    def denorm(self, y): return y * self.std + self.mean


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics_from_preds(y_gold_raw, y_pred_raw):
    n = len(y_gold_raw)
    if n == 0:
        return {}
    mae = sum(abs(a - b) for a, b in zip(y_gold_raw, y_pred_raw)) / n
    mean_g = sum(y_gold_raw) / n
    ss_tot = sum((g - mean_g) ** 2 for g in y_gold_raw) or 1e-9
    ss_res = sum((g - p) ** 2 for g, p in zip(y_gold_raw, y_pred_raw))
    r2 = 1.0 - ss_res / ss_tot
    try:
        from scipy.stats import spearmanr
        sp = spearmanr(y_gold_raw, y_pred_raw).correlation
        if not np.isfinite(sp):
            sp = 0.0
    except ImportError:
        sp = None

    def round6(y): return max(0, min(5, round(y)))
    g6 = [round6(y) for y in y_gold_raw]
    p6 = [round6(y) for y in y_pred_raw]
    g3 = [SENT_6_TO_3_IDX[y] for y in g6]
    p3 = [SENT_6_TO_3_IDX[y] for y in p6]
    acc6 = sum(a == b for a, b in zip(g6, p6)) / n
    acc3 = sum(a == b for a, b in zip(g3, p3)) / n

    def per_class_prf(y_true, y_pred, k):
        precs, recs, f1s = [], [], []
        for c in range(k):
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            precs.append(prec); recs.append(rec)
            f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
        return precs, recs, f1s

    prec6, rec6, f1_6 = per_class_prf(g6, p6, 6)
    prec3, rec3, f1_3 = per_class_prf(g3, p3, 3)

    # Confusion matrix for the 3-class collapse — the model card wants this.
    cm3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for g, p in zip(g3, p3):
        cm3[g][p] += 1

    return {
        "n": n,
        "mae": mae, "r2": r2, "spearman": sp,
        "acc_6cls": acc6, "macro_f1_6cls": sum(f1_6) / 6,
        "acc_3cls": acc3, "macro_f1_3cls": sum(f1_3) / 3,
        "per_class_recall_6cls": rec6,
        "per_class_recall_3cls": rec3,
        "per_class_precision_6cls": prec6,
        "per_class_precision_3cls": prec3,
        "per_class_f1_6cls": f1_6,
        "per_class_f1_3cls": f1_3,
        "confusion_3cls": cm3,
        "minority_positive_recall": rec3[2] if len(rec3) == 3 else None,
    }


# ---------------------------------------------------------------------------
# HF model + dataset
# ---------------------------------------------------------------------------
def build_model_tokenizer(backbone):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    try:
        tok = AutoTokenizer.from_pretrained(backbone, use_fast=True)
    except Exception as e:
        print(f"  [warn] fast tokenizer load failed for {backbone} ({e!r}); "
              f"retrying with use_fast=False.")
        tok = AutoTokenizer.from_pretrained(backbone, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        backbone, num_labels=1, problem_type="regression",
    )
    return model, tok


def build_hf_datasets(rows_train, rows_dev_by_src, rows_test_by_src, tokenizer, normalizer, max_length):
    from datasets import Dataset

    def enc(batch):
        enc_out = tokenizer(batch["text"], truncation=True, max_length=max_length, padding=False)
        enc_out["labels"] = [normalizer.norm(y) for y in batch["label_scalar"]]
        return enc_out

    def to_ds(rows):
        return Dataset.from_list(rows).map(
            enc, batched=True,
            remove_columns=[c for c in rows[0].keys()
                            if c not in ("instance_id", "source", "label_scalar")],
        )

    train_ds = to_ds(rows_train) if rows_train else None
    dev_ds = {k: to_ds(v) for k, v in rows_dev_by_src.items()} if rows_dev_by_src else None
    test_ds = {k: to_ds(v) for k, v in rows_test_by_src.items() if v}
    return train_ds, dev_ds, test_ds


# ---------------------------------------------------------------------------
# Train + predict
# ---------------------------------------------------------------------------
def run(cfg, root, out_dir):
    import os, random
    import torch
    from transformers import Trainer, TrainingArguments, DataCollatorWithPadding

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)

    tag = cfg.run_tag or f"{backbone_short(cfg.backbone)}__{cfg.train_input}" \
                        f"__e{cfg.num_epochs}_lr{cfg.learning_rate:g}_s{cfg.seed}"
    if cfg.eval_only:
        tag = cfg.run_tag or f"{backbone_short(cfg.backbone)}__zshot"
    run_dir = out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== RUN {tag} ===")
    print(f"  backbone   = {cfg.backbone}")
    print(f"  train_input= {cfg.train_input}  ({TRAIN_INPUTS[cfg.train_input]})" if not cfg.eval_only
          else "  (eval-only — no training)")
    if not cfg.eval_only:
        print(f"  lr={cfg.learning_rate}  batch={cfg.batch_size}x{cfg.grad_accum}  "
              f"epochs={cfg.num_epochs}  seed={cfg.seed}")

    # Data.
    if cfg.eval_only:
        train_rows, dev_by_src = [], {}
        normalizer = LabelNormalizer()  # identity — model outputs already in 0..5 scale.
        print("  (eval-only) skipping label normalization — using raw model outputs.")
    else:
        print("  loading train + dev...")
        train_rows, dev_by_src = load_train_dev(cfg, root)
        normalizer = LabelNormalizer().fit([r["label_scalar"] for r in train_rows])
        print(f"  train={len(train_rows)}  label_norm: mean={normalizer.mean:.3f} std={normalizer.std:.3f}")
        best_metric_key = f"eval_{cfg.best_dev_source}_{cfg.best_metric}"
        print(f"  best-epoch restore keyed on: {best_metric_key}")

    print("  loading test sets...")
    test_rows_by_src = load_test_sets(cfg, root)

    # Model.
    model, tok = build_model_tokenizer(cfg.backbone)
    train_ds, dev_ds, test_ds_by_src = build_hf_datasets(
        train_rows, dev_by_src, test_rows_by_src, tok, normalizer, cfg.max_length,
    )

    def compute_metrics_hf(eval_pred):
        preds = eval_pred.predictions.reshape(-1).tolist()
        labels = eval_pred.label_ids.reshape(-1).tolist()
        preds_raw = [normalizer.denorm(p) for p in preds]
        labels_raw = [normalizer.denorm(l) for l in labels]
        return compute_metrics_from_preds(labels_raw, preds_raw)

    train_sec = 0.0
    best_metric_value = None
    best_epoch = None
    state_history = None

    if cfg.eval_only:
        # Build a minimal Trainer just to use predict(). No training, no checkpoints.
        args = TrainingArguments(
            output_dir=str(run_dir / "_hf"),
            per_device_eval_batch_size=cfg.batch_size,
            dataloader_num_workers=cfg.dataloader_num_workers,
            report_to=[],
            remove_unused_columns=True,
            seed=cfg.seed,
        )
        trainer_kwargs = dict(
            model=model, args=args,
            data_collator=DataCollatorWithPadding(tok),
            compute_metrics=compute_metrics_hf,
        )
        import inspect
        if "processing_class" in inspect.signature(Trainer.__init__).parameters:
            trainer_kwargs["processing_class"] = tok
        else:
            trainer_kwargs["tokenizer"] = tok
        trainer = Trainer(**trainer_kwargs)
    else:
        # Warmup: 10 % of total training steps, computed from loader size + epochs.
        steps_per_epoch = max(math.ceil(len(train_ds) / cfg.batch_size) // max(1, cfg.grad_accum), 1)
        total_steps = steps_per_epoch * cfg.num_epochs
        warmup_steps = max(1, int(round(cfg.warmup_fraction * total_steps)))
        print(f"  warmup: {warmup_steps} / {total_steps} steps "
              f"({cfg.warmup_fraction*100:.0f}% of total)")

        args = TrainingArguments(
            output_dir=str(run_dir / "_hf"),
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.grad_accum,
            learning_rate=cfg.learning_rate,
            warmup_steps=warmup_steps,
            max_grad_norm=cfg.max_grad_norm,
            weight_decay=cfg.weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model=f"eval_{cfg.best_dev_source}_{cfg.best_metric}",
            greater_is_better=True,
            report_to=[],
            logging_steps=50,
            dataloader_num_workers=cfg.dataloader_num_workers,
            save_total_limit=1,  # best epoch only
            remove_unused_columns=True,
            seed=cfg.seed,
        )
        trainer_kwargs = dict(
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=dev_ds,
            data_collator=DataCollatorWithPadding(tok),
            compute_metrics=compute_metrics_hf,
        )
        import inspect
        if "processing_class" in inspect.signature(Trainer.__init__).parameters:
            trainer_kwargs["processing_class"] = tok
        else:
            trainer_kwargs["tokenizer"] = tok
        trainer = Trainer(**trainer_kwargs)

        t0 = time.time()
        trainer.train()
        train_sec = time.time() - t0
        best_metric_value = trainer.state.best_metric
        state_history = trainer.state.log_history
        print(f"  training done in {train_sec:.1f}s · best-dev metric = "
              f"{best_metric_value if best_metric_value is not None else 'n/a'}")

    # Predict on each test source.
    per_src_metrics = {}
    for src_name, ds in test_ds_by_src.items():
        print(f"  predicting on test:{src_name}  (n={len(ds)}) ...")
        preds_obj = trainer.predict(ds)
        preds_norm = preds_obj.predictions.reshape(-1).tolist()
        labels_norm = preds_obj.label_ids.reshape(-1).tolist()
        preds_raw = [normalizer.denorm(p) for p in preds_norm]
        labels_raw = [normalizer.denorm(l) for l in labels_norm]
        metrics = compute_metrics_from_preds(labels_raw, preds_raw)
        per_src_metrics[src_name] = metrics

        src_rows = test_rows_by_src[src_name]
        pred_path = run_dir / f"predictions_{src_name}.jsonl"
        with open(pred_path, "w") as f:
            for row, p_raw in zip(src_rows, preds_raw):
                def round6(y): return max(0, min(5, round(y)))
                g6 = round6(row["label_scalar"]); p6 = round6(p_raw)
                g3 = SENT_6_TO_3_IDX[g6]; p3 = SENT_6_TO_3_IDX[p6]
                f.write(json.dumps({
                    "instance_id": row["instance_id"],
                    "source": src_name,
                    "backbone": cfg.backbone,
                    "train_input": cfg.train_input if not cfg.eval_only else "0shot",
                    "text": row["text"],
                    "gold_scalar": row["label_scalar"],
                    "pred_scalar": p_raw,
                    "gold_6cls": LABELS_6[g6], "pred_6cls": LABELS_6[p6],
                    "gold_3cls": LABELS_3[g3], "pred_3cls": LABELS_3[p3],
                }, ensure_ascii=False) + "\n")

        rho_s = "n/a" if metrics["spearman"] is None else f"{metrics['spearman']:.3f}"
        rec3 = metrics["per_class_recall_3cls"]
        print(f"    -> {pred_path.relative_to(root)}: "
              f"R²={metrics['r2']:.3f} ρ={rho_s} MAE={metrics['mae']:.3f} "
              f"F1_6cls={metrics['macro_f1_6cls']:.3f} F1_3cls={metrics['macro_f1_3cls']:.3f} "
              f"| rec_3cls neg/neu/pos = {rec3[0]:.2f}/{rec3[1]:.2f}/{rec3[2]:.2f}")

    # Save summary.
    summary = {
        "run_tag": tag,
        "config": asdict(cfg),
        "train_sources": TRAIN_INPUTS[cfg.train_input] if not cfg.eval_only else [],
        "train_n": len(train_rows),
        "dev_n_by_src": {k: len(v) for k, v in dev_by_src.items()},
        "test_n_by_src": {k: len(v) for k, v in test_rows_by_src.items()},
        "label_norm": {"mean": normalizer.mean, "std": normalizer.std},
        "train_sec": round(train_sec, 1),
        "best_dev_source": cfg.best_dev_source if not cfg.eval_only else None,
        "best_dev_metric": cfg.best_metric if not cfg.eval_only else None,
        "best_dev_value": best_metric_value,
        "state": state_history,
        "metrics_by_test": per_src_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Model persistence policy: by default, discard the HF checkpoint dir so
    # sweep runs leave only summary.json + predictions_*.jsonl on disk. The final
    # published checkpoint is trained in its own run with --keep-model.
    hf_dir = run_dir / "_hf"
    if hf_dir.exists():
        if cfg.keep_model and not cfg.eval_only:
            final_model_dir = run_dir / "model"
            print(f"  keeping model → saving to {final_model_dir.relative_to(root)}")
            trainer.save_model(str(final_model_dir))
            try:
                tok.save_pretrained(str(final_model_dir))
            except Exception as e:
                print(f"  [warn] tokenizer save failed: {e!r}")
            shutil.rmtree(hf_dir)
        else:
            shutil.rmtree(hf_dir)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _apply_config_file(cfg, path):
    if path is None or not Path(path).exists():
        return cfg
    j = json.loads(Path(path).read_text())
    for k, v in j.items():
        if k.startswith("_"):  # free-text notes keys
            continue
        if not hasattr(cfg, k):
            raise SystemExit(f"config.json: unknown key '{k}' (not a Config field)")
        setattr(cfg, k, v)
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", "-c", default=str(HERE / "config.json"))
    p.add_argument("--backbone", "-b",
                   help="HF slug (e.g. FacebookAI/xlm-roberta-large, classla/xlm-r-parlasent)")
    p.add_argument("--train-input", "-x", choices=list(TRAIN_INPUTS),
                   help="Which ROG-text variant(s) the fine-tune sees: GOLD | ASR | GA.")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--max-length", type=int,
                   help="Token truncation cap. 128 for plain text; 320 covers context "
                        "windows up to W=30.")
    p.add_argument("--best-dev-source", choices=list(SOURCES))
    p.add_argument("--out", "-o", default=None)
    p.add_argument("--run-tag", default=None)
    p.add_argument("--eval-only", action="store_true",
                   help="Skip training; load the backbone as-is and run predict "
                        "on the five fixed test sets.")
    p.add_argument("--keep-model", action="store_true",
                   help="Save the trained model to <out>/<tag>/model/ after predict. "
                        "Default: discard the HF checkpoint dir to keep sweep runs lean.")
    args = p.parse_args()

    cfg = Config()
    cfg = _apply_config_file(cfg, args.config)

    # CLI overrides beat config.json.
    if args.backbone is not None:        cfg.backbone = args.backbone
    if args.train_input is not None:     cfg.train_input = args.train_input
    if args.epochs is not None:          cfg.num_epochs = args.epochs
    if args.lr is not None:              cfg.learning_rate = args.lr
    if args.seed is not None:            cfg.seed = args.seed
    if args.batch_size is not None:      cfg.batch_size = args.batch_size
    if args.max_length is not None:      cfg.max_length = args.max_length
    if args.best_dev_source is not None: cfg.best_dev_source = args.best_dev_source
    if args.eval_only:                   cfg.eval_only = True
    if args.keep_model:                  cfg.keep_model = True
    if args.run_tag is not None:         cfg.run_tag = args.run_tag

    # Resolve to absolute so pred_path.relative_to(root) later works even when
    # the caller passed a relative --out like `runs_8/final_xxx`.
    out_dir = (Path(args.out) if args.out else (ROOT / cfg.out_dir)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run(cfg, ROOT, out_dir)
    print(f"\nWrote {out_dir / summary['run_tag']}/summary.json")


if __name__ == "__main__":
    main()

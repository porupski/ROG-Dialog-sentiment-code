#!/usr/bin/env python3
"""Fine-tuner for the SEP-context variant of xlm-r-rogsent-si.

Fork of scripts/8_deliv_finetune_text/finetune.py. Same engine, same five eval
sets, same best-epoch policy, same regression head. The only differences:

  - TRAIN_INPUTS adds GOLD_CTXW{10,20,30}_SEP, pointing at the JSONLs produced
    by data_prep/prep_rog_context_sep.py (turns joined by XLM-R's native </s>,
    target identified by a single ASCII speaker prefix).
  - The non-SEP CTX variants (GOLD_CTXW10/20/30) are NOT registered here —
    those live in 8_deliv/finetune.py and that package reproduces the current
    negative context result verbatim.
  - Default out_dir points at runs_10/ so the SEP sweep never collides with
    the exploratory and deliverable runs under runs_8/.

Everything else — label normalization, warmup policy, dev-driven best-epoch
restore, --keep-model semantics — is unchanged.

Usage (single cell):
  python3 scripts/10_deliv_ctx_text/finetune.py \\
      --backbone classla/xlm-r-parlasent --train-input GOLD_CTXW20_SEP \\
      --epochs 4 --lr 8e-6 --seed 42 --max-length 320 \\
      --out runs_10/test_cell

Baseline-in-engine (reproduce W=0 under this package's accounting):
  python3 scripts/10_deliv_ctx_text/finetune.py \\
      --backbone classla/xlm-r-parlasent --train-input GOLD \\
      --epochs 4 --lr 8e-6 --seed 42 \\
      --out runs_10/baseline_w0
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
ROOT = HERE.parent.parent  # scripts/10_deliv_ctx_text -> repo root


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
# Readers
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
# Source registry — _sep variants ONLY for CTX. Plain sources reused from the
# standard eval suite so the five fixed test sets are identical to the 8_deliv
# headline numbers.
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
}


# ─── CTX registry (auto-generated) ──────────────────────────────────────────
# Two parallel families per W value:
#   *_SEP       — symmetric (prev AND next turns around the target). Includes
#                 look-ahead and is NOT deployable (future turns don't exist
#                 at inference time in a streaming dialogue system). Kept
#                 as an informative CEILING for paper analysis — see the
#                 runs_10/ sweeps on remote. Not what the shipped CTX
#                 model trains on from 2026-12-10 onward.
#   *_PREV_SEP  — causal / prev-only (prev turns + target, nothing after).
#                 This is the shipped CTX model's training input. Rendered
#                 by prep_rog_context_prev_sep.py and prep_psm_context_prev_sep.py.
#
# Both families register SOURCES, TRAIN_INPUTS, and CTX_EVAL_OVERRIDES entries.
# Add new W values HERE — argparse choices derive from TRAIN_INPUTS keys, so
# `--train-input GOLD_CTXW<new>_PREV_SEP` fails validation if <new> isn't listed.
# Each new W needs the matching JSONLs built first:
#   prep_rog_context_prev_sep.py --W <N> [--corpus asr]   (ROG prev-only)
#   prep_psm_context_prev_sep.py --W <N>                  (PSM prev-only, soft)
# Symmetric variants (prep_rog_context_sep.py etc.) are only needed if you
# want to re-measure the leaky ceiling.
SUPPORTED_CTX_WS = [3, 5, 10, 20, 30, 40, 50, 80, 100, 120, 160, 200]

TRAIN_INPUTS = {
    # Baselines kept so this package can produce a W=0 reference inside its
    # own accounting if we ever need one not routed through runs_8/.
    "GOLD":              ["rog_dia_full"],
    "ASR":               ["rog_dia_full_asr"],
    "GA":                ["rog_dia_full", "rog_dia_full_asr"],
}

# When training on a context-rendered mixture, the matching eval sources are
# the ones at the SAME W rendered the SAME way. Without this swap, the model
# is trained to interpret `A: tgt</s>prev</s>next…` strings and tested on bare
# utterances — not a test of "does context help" but a test of OOD robustness.
# PSM and ParlaSent are NOT swapped here (no SEP corpus built for them yet;
# ParlaSent sentences are standalone — no turn structure to context-render).
CTX_EVAL_OVERRIDES = {}

for _W in SUPPORTED_CTX_WS:
    # Symmetric (legacy, look-ahead ceiling).
    _full_src      = f"rog_dia_full_ctxw{_W}_sep"
    _2s_src        = f"rog_dia_2s_ctxw{_W}_sep"
    _asr_src       = f"rog_dia_full_asr_ctxw{_W}_sep"
    _psm_src       = f"parlaspeech_matched_ctxw{_W}_sep"
    _train_input   = f"GOLD_CTXW{_W}_SEP"
    _gold_jsonl    = f"data/rog_dialog_v2_instance_ctxw{_W}_sep.jsonl"
    _asr_jsonl     = f"data/rog_dialog_v2_instance_ASR_ctxw{_W}_sep.jsonl"
    _psm_jsonl     = f"data/parlaspeech_v4_si_matched_to_rog_ctxw{_W}_sep.jsonl"
    SOURCES[_full_src] = {"path": _gold_jsonl, "reader": _reader_rog_full}
    SOURCES[_2s_src]   = {"path": _gold_jsonl, "reader": _reader_rog_2s}
    SOURCES[_asr_src]  = {"path": _asr_jsonl,  "reader": _reader_rog_full}
    SOURCES[_psm_src]  = {"path": _psm_jsonl,  "reader": _reader_parlaspeech_matched}
    TRAIN_INPUTS[_train_input] = [_full_src]
    CTX_EVAL_OVERRIDES[_train_input] = {
        "rog_dia_full":        _full_src,     # hard swap
        "rog_dia_2s":          _2s_src,       # hard swap
        "rog_dia_full_asr":    _asr_src,      # hard swap
        "parlaspeech_matched": _psm_src,      # soft swap — see apply_ctx_eval_overrides
    }

    # Prev-only (causal, shipped CTX).
    _full_src_p    = f"rog_dia_full_ctxw{_W}_prev_sep"
    _2s_src_p      = f"rog_dia_2s_ctxw{_W}_prev_sep"
    _asr_src_p     = f"rog_dia_full_asr_ctxw{_W}_prev_sep"
    _psm_src_p     = f"parlaspeech_matched_ctxw{_W}_prev_sep"
    _train_input_p = f"GOLD_CTXW{_W}_PREV_SEP"
    _gold_jsonl_p  = f"data/rog_dialog_v2_instance_ctxw{_W}_prev_sep.jsonl"
    _asr_jsonl_p   = f"data/rog_dialog_v2_instance_ASR_ctxw{_W}_prev_sep.jsonl"
    _psm_jsonl_p   = f"data/parlaspeech_v4_si_matched_to_rog_ctxw{_W}_prev_sep.jsonl"
    SOURCES[_full_src_p] = {"path": _gold_jsonl_p, "reader": _reader_rog_full}
    SOURCES[_2s_src_p]   = {"path": _gold_jsonl_p, "reader": _reader_rog_2s}
    SOURCES[_asr_src_p]  = {"path": _asr_jsonl_p,  "reader": _reader_rog_full}
    SOURCES[_psm_src_p]  = {"path": _psm_jsonl_p,  "reader": _reader_parlaspeech_matched}
    TRAIN_INPUTS[_train_input_p] = [_full_src_p]
    CTX_EVAL_OVERRIDES[_train_input_p] = {
        "rog_dia_full":        _full_src_p,   # hard swap
        "rog_dia_2s":          _2s_src_p,     # hard swap
        "rog_dia_full_asr":    _asr_src_p,    # hard swap
        "parlaspeech_matched": _psm_src_p,    # soft swap
    }
del _W, _full_src, _2s_src, _asr_src, _psm_src, _train_input
del _gold_jsonl, _asr_jsonl, _psm_jsonl
del _full_src_p, _2s_src_p, _asr_src_p, _psm_src_p, _train_input_p
del _gold_jsonl_p, _asr_jsonl_p, _psm_jsonl_p

# Swap sources that are conditional on file presence (soft). If the PSM CTX
# JSONL hasn't been built for a given W, apply_ctx_eval_overrides falls back
# to the bare source with a log line instead of raising a "missing file"
# error at load_source time. PSM was added later than the ROG sources and
# may not be built for every W.
SOFT_SWAP_SOURCES = frozenset({"parlaspeech_matched"})


def apply_ctx_eval_overrides(train_input, eval_sources, root=None):
    """Swap bare eval sources to the matching SEP variants when the training
    input is a context-rendered mixture. Non-overridden entries pass through
    unchanged (e.g. parlasent_sl — no multi-turn structure to context-render).

    Sources in SOFT_SWAP_SOURCES are only swapped if the target JSONL exists
    on disk; otherwise the bare source is kept and a one-liner logs the
    fallback. Hard sources raise at load_source time if missing, which is
    the intended behaviour: a CTX run on missing ROG CTX data is an
    inconsistent experiment and should fail loudly."""
    from pathlib import Path as _Path
    _root = _Path(root) if root else ROOT
    overrides = CTX_EVAL_OVERRIDES.get(train_input)
    if not overrides:
        return list(eval_sources)
    result = []
    for s in eval_sources:
        swap = overrides.get(s, s)
        if swap != s and s in SOFT_SWAP_SOURCES:
            target_path = _root / SOURCES[swap]["path"]
            if not target_path.exists():
                print(f"  [ctx-override] {s}: soft-swap target {swap} not built "
                      f"({target_path.relative_to(_root) if _root in target_path.parents else target_path}); "
                      f"keeping bare eval.")
                result.append(s)
                continue
        result.append(swap)
    return result


EVAL_SOURCES_DEFAULT = [
    "rog_dia_full", "rog_dia_2s", "rog_dia_full_asr",
    "parlasent_sl", "parlaspeech_matched",
]


@dataclass
class Config:
    backbone: str = "classla/xlm-r-parlasent"
    train_input: str = "GOLD_CTXW20_SEP"
    max_length: int = 320
    batch_size: int = 32
    grad_accum: int = 1
    learning_rate: float = 8e-6
    num_epochs: int = 4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_fraction: float = 0.10
    dataloader_num_workers: int = 2
    seed: int = 42
    dev_sources: list = field(default_factory=lambda: ["rog_dia_full", "rog_dia_full_asr"])
    best_dev_source: str = "rog_dia_full_asr"
    best_metric: str = "macro_f1_3cls"
    eval_sources: list = field(default_factory=lambda: list(EVAL_SOURCES_DEFAULT))
    out_dir: str = "runs_10/cell"
    run_tag: str | None = None
    keep_model: bool = False
    eval_only: bool = False
    show_prompt: bool = False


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
                         f"run data_prep/prep_rog_context_prev_sep.py --W <N> "
                         f"(prev-only, shipped CTX) or data_prep/prep_rog_context_sep.py "
                         f"(symmetric, legacy ceiling) first.")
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
# Label normalization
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


def _dump_prompt_samples(cfg, train_rows, test_rows_by_src, tok, run_dir, n_train=2, n_test=2):
    """Print the first n_train train rows and first n_test rows from each test
    source, raw text + tokenization. Marks sep_token_id occurrences so the
    reader can see whether the sep rendering survived tokenization."""
    sep = tok.sep_token
    sep_id = tok.sep_token_id

    def _show(label, rows, n):
        print(f"\n=== {label}  (n={len(rows)}, showing {min(n, len(rows))}) ===")
        for i, row in enumerate(rows[:n]):
            text = row["text"]
            enc = tok(text, add_special_tokens=True, truncation=True,
                      max_length=cfg.max_length)
            ids = enc["input_ids"]
            n_sep_str = text.count(sep) if sep else 0
            n_sep_ids = sum(1 for tid in ids if tid == sep_id) if sep_id is not None else 0
            print(f"\n--- sample {i+1}  (instance_id={row.get('instance_id', '?')}) ---")
            print(f"  gold_scalar = {row['label_scalar']}")
            print(f"  raw text ({len(text)} chars):")
            for line_part in text.split(sep) if sep and sep in text else [text]:
                print(f"    | {line_part}")
            print(f"  tokenized: n_ids={len(ids)}  n_sep_in_text={n_sep_str}  "
                  f"n_sep_id_in_ids={n_sep_ids}  (sep_token={sep!r}, sep_id={sep_id})")
            # Mark sep positions in the id stream for quick visual inspection.
            marked = ["[SEP]" if tid == sep_id else str(tid) for tid in ids[:60]]
            if len(ids) > 60:
                marked.append(f"... (+{len(ids)-60} more)")
            print(f"  first 60 ids: {marked}")

    print("\n" + "=" * 72)
    print(f"--show-prompt: cfg.train_input={cfg.train_input}  "
          f"max_length={cfg.max_length}  backbone={cfg.backbone}")
    print("=" * 72)
    if train_rows:
        _show(f"train sample  (src={train_rows[0].get('source', '?')})", train_rows, n_train)
    for src_name, rows in test_rows_by_src.items():
        _show(f"test sample   (src={src_name})", rows, n_test)

    # Also persist the raw samples to disk so a reviewer can diff them later.
    dump = {
        "cfg": {"train_input": cfg.train_input, "backbone": cfg.backbone,
                "max_length": cfg.max_length},
        "sep_token": sep, "sep_token_id": sep_id,
        "train_samples": [{"instance_id": r.get("instance_id"),
                           "source": r.get("source"), "text": r["text"],
                           "label_scalar": r["label_scalar"]}
                          for r in train_rows[:n_train]],
        "test_samples_by_src": {
            src: [{"instance_id": r.get("instance_id"), "text": r["text"],
                   "label_scalar": r["label_scalar"]}
                  for r in rows[:n_test]]
            for src, rows in test_rows_by_src.items()
        },
    }
    out = run_dir / "prompt_samples.json"
    out.write_text(json.dumps(dump, indent=2, ensure_ascii=False))
    print(f"\nWrote {out}")


def _log_sep_sanity(train_rows, tok, max_samples=3):
    """For context runs, confirm the rendered </s>s are actually recognized by
    the tokenizer as sep_token_id. Non-fatal — just a loud print."""
    sep = tok.sep_token
    sep_id = tok.sep_token_id
    if not train_rows or sep is None or sep_id is None:
        return
    first_text = train_rows[0]["text"]
    if sep not in first_text:
        # Non-CTX training (W=0 baseline through this engine) — nothing to check.
        return
    print(f"  SEP sanity-check  (sep_token={sep!r}, id={sep_id})")
    for i, row in enumerate(train_rows[:max_samples]):
        s = row["text"]
        enc = tok(s, add_special_tokens=True)
        n_sep_str = s.count(sep)
        n_sep_ids = sum(1 for tid in enc["input_ids"] if tid == sep_id)
        n_ids = len(enc["input_ids"])
        marker = "ok" if n_sep_ids >= n_sep_str + 1 else "FAIL"
        print(f"    [{i+1}] n_ids={n_ids:>4}  n_sep_in_str={n_sep_str}  "
              f"n_sep_in_ids={n_sep_ids}  {marker}")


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
              f"epochs={cfg.num_epochs}  seed={cfg.seed}  max_length={cfg.max_length}")

    # Apply CTX eval-source overrides — swap bare ROG eval sources to their
    # _ctxw{W}_sep siblings when training on a CTX mixture. Logged so the
    # change is visible in the run output + summary.json.
    resolved_eval_sources = apply_ctx_eval_overrides(cfg.train_input, cfg.eval_sources)
    if resolved_eval_sources != list(cfg.eval_sources):
        print(f"  CTX eval override ({cfg.train_input}):")
        for before, after in zip(cfg.eval_sources, resolved_eval_sources):
            marker = "->" if before != after else "  "
            print(f"    {before:<24} {marker} {after}")
    cfg_eval_sources_effective = resolved_eval_sources

    # Train rows are loaded in both modes: during training to fit the label
    # normalizer and to feed the Trainer; in eval-only mode purely to refit
    # the normalizer so model logits (which live in z-space, since training
    # used z-scored labels) can be denormalized back to the [0, 5] ParlaSent
    # scale. Context rendering does not change label_scalar, so any train
    # source with the same underlying pool reproduces the training mean/std.
    print("  loading train + dev..." if not cfg.eval_only
          else "  (eval-only) loading train rows to refit label normalizer...")
    train_rows, dev_by_src = load_train_dev(cfg, root)
    normalizer = LabelNormalizer().fit([r["label_scalar"] for r in train_rows])
    print(f"  train={len(train_rows)}  label_norm: mean={normalizer.mean:.3f} std={normalizer.std:.3f}")
    if not cfg.eval_only:
        best_metric_key = f"eval_{cfg.best_dev_source}_{cfg.best_metric}"
        print(f"  best-epoch restore keyed on: {best_metric_key}")

    print("  loading test sets...")
    # Temporarily point cfg.eval_sources at the resolved list for load_test_sets.
    original_eval_sources = cfg.eval_sources
    cfg.eval_sources = cfg_eval_sources_effective
    test_rows_by_src = load_test_sets(cfg, root)
    cfg.eval_sources = original_eval_sources

    if cfg.show_prompt:
        # Fast path: skip model build. Load tokenizer only, dump first row of
        # train + each test source, then return — no training, no prediction.
        from transformers import AutoTokenizer
        try:
            tok = AutoTokenizer.from_pretrained(cfg.backbone, use_fast=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(cfg.backbone, use_fast=False)
        _dump_prompt_samples(cfg, train_rows, test_rows_by_src, tok, run_dir)
        return {
            "run_tag": tag, "config": asdict(cfg), "show_prompt": True,
            "resolved_eval_sources": cfg_eval_sources_effective,
        }

    model, tok = build_model_tokenizer(cfg.backbone)

    if not cfg.eval_only:
        _log_sep_sanity(train_rows, tok)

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
    state_history = None

    if cfg.eval_only:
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
            save_total_limit=1,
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

    summary = {
        "run_tag": tag,
        "config": asdict(cfg),
        "resolved_eval_sources": cfg_eval_sources_effective,
        "ctx_eval_override_applied": cfg_eval_sources_effective != list(cfg.eval_sources),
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
        if k.startswith("_"):
            continue
        if not hasattr(cfg, k):
            raise SystemExit(f"config.json: unknown key '{k}' (not a Config field)")
        setattr(cfg, k, v)
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", "-c", default=str(HERE / "config.json"))
    p.add_argument("--backbone", "-b")
    p.add_argument("--train-input", "-x", choices=list(TRAIN_INPUTS))
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--max-length", type=int,
                   help="Token truncation cap. 320 covers W=30 SEP windows.")
    p.add_argument("--best-dev-source", choices=list(SOURCES))
    p.add_argument("--out", "-o", default=None)
    p.add_argument("--run-tag", default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--keep-model", action="store_true",
                   help="Save the trained model to <out>/<tag>/model/ after predict.")
    p.add_argument("--show-prompt", action="store_true",
                   help="Load data + tokenizer, print the first train and first test "
                        "samples for each source (raw text + tokenization + sep-id "
                        "positions), write prompt_samples.json, and exit without "
                        "training. Fast path for auditing the CTX render / eval override.")
    p.add_argument("--gpu", default=None,
                   help="CUDA device index to use (e.g. '4'). Sets CUDA_VISIBLE_DEVICES "
                        "before torch imports — the process sees only this GPU as "
                        "cuda:0. Pass '' (empty string) to force CPU. REQUIRED on a "
                        "shared box: if neither --gpu nor CUDA_VISIBLE_DEVICES is "
                        "set, the script hard-fails instead of silently picking "
                        "GPU 0. --show-prompt skips this check (no model load).")
    args = p.parse_args()

    # GPU pinning — done BEFORE any `import torch` happens inside run(). If
    # the caller passed --gpu we overwrite CUDA_VISIBLE_DEVICES; otherwise we
    # require that it was already set in the environment (which is what
    # run_sweep.py does when launching cells). Silent default-to-GPU-0 is
    # unsafe on a shared box.
    import os as _os
    if args.gpu is not None:
        _os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"[gpu] CUDA_VISIBLE_DEVICES set to {args.gpu!r} via --gpu")
    elif not args.show_prompt:
        if "CUDA_VISIBLE_DEVICES" not in _os.environ:
            raise SystemExit(
                "no GPU selected. Pass --gpu N (e.g. --gpu 4) or export "
                "CUDA_VISIBLE_DEVICES=N before launching. --gpu '' forces CPU. "
                "This guard is intentional — a shared GPU box should never "
                "silently default to GPU 0."
            )
        print(f"[gpu] CUDA_VISIBLE_DEVICES inherited from env: "
              f"{_os.environ['CUDA_VISIBLE_DEVICES']!r}")

    cfg = Config()
    cfg = _apply_config_file(cfg, args.config)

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
    if args.show_prompt:                 cfg.show_prompt = True
    if args.run_tag is not None:         cfg.run_tag = args.run_tag

    out_dir = (Path(args.out) if args.out else (ROOT / cfg.out_dir)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run(cfg, ROOT, out_dir)
    if summary.get("show_prompt"):
        print(f"\n--show-prompt done; wrote {out_dir / summary['run_tag']}/prompt_samples.json")
    else:
        print(f"\nWrote {out_dir / summary['run_tag']}/summary.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Single-engine deliverable fine-tuner for the Slovenian-audio sentiment HF model.

Scope:
  - 3 backbones: facebook/wav2vec2-base, facebook/wav2vec2-xls-r-300m,
    facebook/w2v-bert-2.0.
  - 3 training inputs: ROG (rog_dia_v2), PSMATCHED (parlaspeech matched),
    ROG_PSM (union, labels preserved per row).
  - 2 fixed test sets: rog_dia_v2, parlaspeech_matched. Evaluated on every run.
  - Regression head: masked mean-pool + Linear(1), MSE/L1 loss. Two twin
    implementations — Wav2Vec2ForRegression and Wav2Vec2BertForRegression —
    dispatched off the backbone's model_type.
  - Label normalization: z-score fit on train pool (default), or 'none' to
    train on raw labels. Toggle via --normalize.
  - Duration filter: --min-duration / --max-duration applied in-memory at
    dataset build. No separate pre-filtered JSONL is produced.
  - Dev-driven best-epoch restore on best_dev_source (default rog_dia_v2).
  - No model persistence after predict unless --keep-model. The final
    published checkpoint is trained separately after the sweep picks a winner.

Usage (direct, single cell):
  python3 scripts/9_deliv_finetune_audio/finetune.py \\
      --backbone facebook/wav2vec2-xls-r-300m \\
      --train-input ROG_PSM \\
      --epochs 10 --lr 1e-5 --seed 42 \\
      --out runs_9/test_cell

Zero-shot eval (no training):
  python3 scripts/9_deliv_finetune_audio/finetune.py \\
      --backbone facebook/wav2vec2-xls-r-300m --eval-only \\
      --out runs_9/zshot
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # scripts/9_deliv_finetune_audio -> repo root


# ---------------------------------------------------------------------------
# Label space (mirrors scripts/8_deliv_finetune_text/finetune.py)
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
def _resolve_audio(path_str, root):
    p = Path(path_str)
    return p if p.is_absolute() else (root / p)


def _reader_rog_audio(row, root, min_dur, max_dur):
    """ROG-Dialog v2 jsonl — labels.sentiment is a 6-way camelCase string.
    Scalar target is the integer ordinal 0..5 (per the parlasent mapping).
    audio_path is repo-relative; resolved against repo root."""
    s = (row.get("labels") or {}).get("sentiment")
    if s is None:
        return None
    ord6 = SENT_6_STR_TO_ORD.get(s)
    if ord6 is None:
        return None
    start = row.get("start_t"); end = row.get("end_t")
    dur = (end - start) if (start is not None and end is not None) else None
    if dur is not None and (dur < min_dur or dur > max_dur):
        return None
    ap = row.get("audio_path")
    if not ap:
        return None
    return {
        "instance_id": row["instance_id"],
        "audio_path":  str(_resolve_audio(ap, root)),
        "duration_s":  float(dur) if dur is not None else None,
        "label_scalar": float(ord6),
        "split":       row.get("split", "train"),
    }


def _reader_parlaspeech_matched_audio(row, root, min_dur, max_dur):
    """prep_parlaspeech_matched_audio.py output — sentiment_logit at top level,
    audio_path is an absolute path on the remote ssp mount."""
    logit = row.get("sentiment_logit")
    if logit is None:
        return None
    dur = row.get("duration")
    if dur is not None and (dur < min_dur or dur > max_dur):
        return None
    ap = row.get("audio_path")
    if not ap:
        return None
    return {
        "instance_id": row.get("id") or "ParlaSpeech-matched_?",
        "audio_path":  ap,
        "duration_s":  float(dur) if dur is not None else None,
        "label_scalar": float(logit),
        "split":       row.get("split", "train"),
    }


# ---------------------------------------------------------------------------
# Source registry — paths are relative to ROOT. Readers take (row, root, min, max).
# ---------------------------------------------------------------------------
SOURCES = {
    "rog_dia_v2": {
        "path":   "data/rog_dialog_v2_instance.jsonl",
        "reader": _reader_rog_audio,
    },
    "parlaspeech_matched": {
        "path":   "data/parlaspeech_v4_si_matched_to_rog_audio.jsonl",
        "reader": _reader_parlaspeech_matched_audio,
    },
}

TRAIN_INPUTS = {
    "ROG":       ["rog_dia_v2"],
    "PSMATCHED": ["parlaspeech_matched"],
    "ROG_PSM":   ["rog_dia_v2", "parlaspeech_matched"],
}

EVAL_SOURCES_DEFAULT = ["rog_dia_v2", "parlaspeech_matched"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    backbone: str = "facebook/wav2vec2-xls-r-300m"
    train_input: str = "ROG_PSM"
    batch_size: int = 8
    grad_accum: int = 4
    learning_rate: float = 1e-5
    num_epochs: int = 10
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    warmup_fraction: float = 0.10
    dataloader_num_workers: int = 2
    seed: int = 42
    # Duration filter (in-memory)
    min_duration_s: float = 0.0
    max_duration_s: float = 15.0
    # Label handling
    normalize: str = "zscore"       # "zscore" | "none"
    loss_function: str = "mse"      # "mse" | "l1" | "ccc"
    # Backbone freezing. Orthogonal flags:
    #   freeze_encoder          — lock the whole encoder (head-only probe)
    #   freeze_feature_extractor — lock just the CNN frontend; transformer trains
    #   freeze_layers_upto N     — lock the CNN + first N transformer layers
    freeze_encoder: bool = False
    freeze_feature_extractor: bool = False
    freeze_layers_upto: int | None = None
    # Dev / best-epoch restore
    dev_sources: list = field(default_factory=lambda: ["rog_dia_v2"])
    best_dev_source: str = "rog_dia_v2"
    best_metric: str = "spearman"
    # Eval
    eval_sources: list = field(default_factory=lambda: list(EVAL_SOURCES_DEFAULT))
    # Runtime
    out_dir: str = "runs_9/cell"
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


def load_source(src_name, cfg, root):
    meta = SOURCES[src_name]
    p = root / meta["path"]
    if not p.exists():
        raise SystemExit(f"missing source jsonl for '{src_name}': {p} — "
                         f"run data_prep/* first.")
    reader = meta["reader"]
    out = []
    n_filtered = 0
    for row in _load_jsonl(p):
        rec = reader(row, root, cfg.min_duration_s, cfg.max_duration_s)
        if rec is None:
            n_filtered += 1
            continue
        rec["source"] = src_name
        out.append(rec)
    if n_filtered:
        print(f"  [load:{src_name}] dropped {n_filtered} rows "
              f"(duration filter / missing fields)")
    return out


def split_rows(rows, split):
    return [r for r in rows if r.get("split") == split]


def load_train_dev(cfg, root):
    import random
    rng = random.Random(cfg.seed)
    train_all = []
    for src in TRAIN_INPUTS[cfg.train_input]:
        rows = load_source(src, cfg, root)
        t = split_rows(rows, "train")
        train_all.extend(t)
        print(f"  [train:{src}] n={len(t)}")

    dev_by_src = {}
    for name in cfg.dev_sources:
        rows = load_source(name, cfg, root)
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
        rows = load_source(src, cfg, root)
        t = split_rows(rows, "test")
        out[src] = t
        print(f"  [test:{src}] n={len(t)}")
    return out


# ---------------------------------------------------------------------------
# Label normalization (z-score on train, or no-op)
# ---------------------------------------------------------------------------
class LabelNormalizer:
    def __init__(self, kind="zscore"):
        self.kind = kind
        self.mean = 0.0
        self.std = 1.0

    def fit(self, labels):
        if self.kind != "zscore":
            return self
        import statistics
        if len(labels) < 2:
            return self
        self.mean = statistics.fmean(labels)
        self.std = statistics.pstdev(labels) or 1.0
        return self

    def norm(self, y):
        return (y - self.mean) / self.std if self.kind == "zscore" else y

    def denorm(self, y):
        return y * self.std + self.mean if self.kind == "zscore" else y


# ---------------------------------------------------------------------------
# Metrics (identical surface to 8_deliv_finetune_text/finetune.py)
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
# Regression heads — ported from ssp/4_instance_models/utils_instance_train.py,
# plus a Wav2Vec2Bert twin for w2v-bert-2.0.
# ---------------------------------------------------------------------------
def _compute_loss(loss_type, pred, labels):
    """MSE / L1 / CCC. CCC is concordance correlation, the standard loss for
    dimensional SER (Wagner et al. 2022) — penalizes both correlation and
    mean/variance drift, which tends to prevent the mean-collapse pattern we
    saw with xls-r-300m under plain MSE."""
    import torch
    import torch.nn as nn
    if loss_type == "mse":
        return nn.MSELoss()(pred.view(-1), labels.view(-1))
    if loss_type == "l1":
        return nn.L1Loss()(pred.view(-1), labels.view(-1))
    if loss_type == "ccc":
        p = pred.view(-1); g = labels.view(-1)
        pm, gm = p.mean(), g.mean()
        pv = ((p - pm) ** 2).mean()
        gv = ((g - gm) ** 2).mean()
        cov = ((p - pm) * (g - gm)).mean()
        ccc = (2 * cov) / (pv + gv + (pm - gm) ** 2 + 1e-8)
        return 1.0 - ccc
    raise ValueError(f"unknown loss_function={loss_type!r}")


def _build_regression_classes():
    """Lazy-import transformers only when needed, so argparse --help is fast."""
    import torch.nn as nn
    from transformers import (
        Wav2Vec2Model, Wav2Vec2PreTrainedModel,
        Wav2Vec2BertModel, Wav2Vec2BertPreTrainedModel,
        HubertModel, HubertPreTrainedModel,
        WavLMModel, WavLMPreTrainedModel,
    )

    class Wav2Vec2ForRegression(Wav2Vec2PreTrainedModel):
        """Wav2Vec2 + masked mean-pool + Linear(1). MSE/L1/CCC."""
        def __init__(self, config, loss_type: str = "mse"):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.regression_head = nn.Linear(config.hidden_size, 1)
            self.loss_type = loss_type
            self.post_init()

        def _feat_mask(self, feat_len, attn):
            import torch
            stride = attn.shape[1] / feat_len
            idx = (torch.arange(feat_len, device=attn.device) * stride).long()
            idx = torch.clamp(idx, max=attn.shape[1] - 1)
            return torch.index_select(attn, 1, idx)

        def forward(self, input_values, attention_mask=None, labels=None):
            import torch
            out = self.wav2vec2(input_values, attention_mask=attention_mask)
            h = out.last_hidden_state
            if attention_mask is not None:
                m = self._feat_mask(h.shape[1], attention_mask).unsqueeze(-1).float()
                pooled = (h * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
            else:
                pooled = h.mean(dim=1)
            logits = self.regression_head(pooled)
            loss = _compute_loss(self.loss_type, logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits.view(-1)}

    class Wav2Vec2BertForRegression(Wav2Vec2BertPreTrainedModel):
        """Wav2Vec2-BERT 2.0 + masked mean-pool + Linear(1). 2-D log-Mel input;
        the model's own subsampling helper maps input-side attention mask to
        hidden-sequence mask."""
        def __init__(self, config, loss_type: str = "mse"):
            super().__init__(config)
            self.wav2vec2_bert = Wav2Vec2BertModel(config)
            self.regression_head = nn.Linear(config.hidden_size, 1)
            self.loss_type = loss_type
            self.post_init()

        def _feat_mask(self, feat_len, attn):
            import torch
            try:
                return self.wav2vec2_bert._get_feature_vector_attention_mask(feat_len, attn)
            except Exception:
                stride = attn.shape[1] / feat_len
                idx = (torch.arange(feat_len, device=attn.device) * stride).long()
                idx = torch.clamp(idx, max=attn.shape[1] - 1)
                return torch.index_select(attn, 1, idx)

        def forward(self, input_features, attention_mask=None, labels=None):
            import torch
            out = self.wav2vec2_bert(input_features, attention_mask=attention_mask)
            h = out.last_hidden_state
            if attention_mask is not None:
                m = self._feat_mask(h.shape[1], attention_mask).unsqueeze(-1).float()
                pooled = (h * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
            else:
                pooled = h.mean(dim=1)
            logits = self.regression_head(pooled)
            loss = _compute_loss(self.loss_type, logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits.view(-1)}

    class HubertForRegression(HubertPreTrainedModel):
        """HuBERT + masked mean-pool + Linear(1). Raw 16 kHz input, same shape
        as wav2vec2 — needed because HuBERT exposes its own PreTrainedModel
        base class in transformers."""
        def __init__(self, config, loss_type: str = "mse"):
            super().__init__(config)
            self.hubert = HubertModel(config)
            self.regression_head = nn.Linear(config.hidden_size, 1)
            self.loss_type = loss_type
            self.post_init()

        def _feat_mask(self, feat_len, attn):
            import torch
            try:
                return self.hubert._get_feature_vector_attention_mask(feat_len, attn)
            except Exception:
                stride = attn.shape[1] / feat_len
                idx = (torch.arange(feat_len, device=attn.device) * stride).long()
                idx = torch.clamp(idx, max=attn.shape[1] - 1)
                return torch.index_select(attn, 1, idx)

        def forward(self, input_values, attention_mask=None, labels=None):
            import torch
            out = self.hubert(input_values, attention_mask=attention_mask)
            h = out.last_hidden_state
            if attention_mask is not None:
                m = self._feat_mask(h.shape[1], attention_mask).unsqueeze(-1).float()
                pooled = (h * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
            else:
                pooled = h.mean(dim=1)
            logits = self.regression_head(pooled)
            loss = _compute_loss(self.loss_type, logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits.view(-1)}

    class WavLMForRegression(WavLMPreTrainedModel):
        """WavLM + masked mean-pool + Linear(1). Raw 16 kHz input, shares the
        wav2vec2-like interface."""
        def __init__(self, config, loss_type: str = "mse"):
            super().__init__(config)
            self.wavlm = WavLMModel(config)
            self.regression_head = nn.Linear(config.hidden_size, 1)
            self.loss_type = loss_type
            self.post_init()

        def _feat_mask(self, feat_len, attn):
            import torch
            try:
                return self.wavlm._get_feature_vector_attention_mask(feat_len, attn)
            except Exception:
                stride = attn.shape[1] / feat_len
                idx = (torch.arange(feat_len, device=attn.device) * stride).long()
                idx = torch.clamp(idx, max=attn.shape[1] - 1)
                return torch.index_select(attn, 1, idx)

        def forward(self, input_values, attention_mask=None, labels=None):
            import torch
            out = self.wavlm(input_values, attention_mask=attention_mask)
            h = out.last_hidden_state
            if attention_mask is not None:
                m = self._feat_mask(h.shape[1], attention_mask).unsqueeze(-1).float()
                pooled = (h * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
            else:
                pooled = h.mean(dim=1)
            logits = self.regression_head(pooled)
            loss = _compute_loss(self.loss_type, logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits.view(-1)}

    return {
        "wav2vec2":      Wav2Vec2ForRegression,
        "wav2vec2-bert": Wav2Vec2BertForRegression,
        "hubert":        HubertForRegression,
        "wavlm":         WavLMForRegression,
    }


def build_model_and_extractor(cfg: Config):
    """Dispatch on model_type. Forces return_attention_mask=True on the
    feature extractor — wav2vec2-base ships with it off, and without the
    mask the mean-pool collapses over padding (the regression-collapse bug)."""
    from transformers import (
        AutoConfig, AutoFeatureExtractor,
        Wav2Vec2Model, Wav2Vec2BertModel, HubertModel, WavLMModel,
    )

    config_obj = AutoConfig.from_pretrained(cfg.backbone, num_labels=1)
    model_type = getattr(config_obj, "model_type", "unknown")

    cls_by_type = _build_regression_classes()
    if model_type not in cls_by_type:
        raise SystemExit(
            f"unsupported backbone model_type={model_type!r} ({cfg.backbone!r}). "
            f"Supported: {sorted(cls_by_type)}. Add a matching regression head."
        )

    model = cls_by_type[model_type](config_obj, loss_type=cfg.loss_function)
    # The backbone encoder lives under model.<base_model_prefix>. Reload the
    # pretrained encoder weights into it, ignoring any task-head mismatch from
    # the checkpoint (e.g. audeering's 3-output A/D/V head vs. our 1-output).
    backbone_cls = {
        "wav2vec2": Wav2Vec2Model, "wav2vec2-bert": Wav2Vec2BertModel,
        "hubert":   HubertModel,   "wavlm":         WavLMModel,
    }[model_type]
    setattr(model, model.base_model_prefix, backbone_cls.from_pretrained(
        cfg.backbone, config=config_obj, ignore_mismatched_sizes=True,
    ))

    fe = AutoFeatureExtractor.from_pretrained(cfg.backbone)
    fe.return_attention_mask = True

    _apply_freezing(model, cfg)
    return model, fe, model_type


def _freeze_feature_extractor(backbone):
    """Lock the CNN frontend (feature_extractor / feature_projection). Shared
    helper for freeze_feature_extractor and freeze_layers_upto. Returns the
    number of frozen parameters."""
    n = 0
    for attr in ("feature_extractor", "feature_projection", "masked_spec_embed"):
        sub = getattr(backbone, attr, None)
        if hasattr(sub, "parameters"):
            for p in sub.parameters():
                if p.requires_grad:
                    p.requires_grad = False; n += p.numel()
    return n


def _apply_freezing(model, cfg: Config):
    """Honor cfg.freeze_encoder, cfg.freeze_feature_extractor, and
    cfg.freeze_layers_upto. Applied in that order — the broader option
    subsumes the narrower one, so passing multiple is safe."""
    backbone_name = model.base_model_prefix
    backbone = getattr(model, backbone_name, None)
    if backbone is None:
        return
    if cfg.freeze_encoder:
        n = 0
        for p in backbone.parameters():
            p.requires_grad = False
            n += p.numel()
        print(f"  [freeze] entire backbone '{backbone_name}' frozen ({n/1e6:.1f}M params)")
        return
    if cfg.freeze_feature_extractor:
        n = _freeze_feature_extractor(backbone)
        print(f"  [freeze] CNN feature extractor frozen ({n/1e6:.1f}M params); "
              f"transformer trains")
    if cfg.freeze_layers_upto is not None and cfg.freeze_layers_upto > 0:
        n = _freeze_feature_extractor(backbone)
        enc = getattr(backbone, "encoder", None)
        layers = getattr(enc, "layers", None) if enc is not None else None
        if layers is not None:
            k = min(cfg.freeze_layers_upto, len(layers))
            for layer in layers[:k]:
                for p in layer.parameters():
                    if p.requires_grad:
                        p.requires_grad = False; n += p.numel()
            print(f"  [freeze] CNN + first {k}/{len(layers)} transformer layers "
                  f"frozen ({n/1e6:.1f}M params)")


# ---------------------------------------------------------------------------
# Audio preprocessing + collator
# ---------------------------------------------------------------------------
def preprocess_function(examples, feature_extractor):
    """Load each audio file from disk, resample to 16 kHz if needed, run
    through the feature extractor. 1-D (wav2vec2) and 2-D (w2v-bert/Seamless)
    branches diverge at the extractor call — the 2-D branch needs padding
    within the map batch so numpy can stack variable-length frame counts."""
    import soundfile as sf
    audio_key = feature_extractor.model_input_names[0]
    audio_arrays = []
    for path in examples["audio_path"]:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != 16000:
            import librosa
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        audio_arrays.append(data)

    if audio_key == "input_values":
        inputs = feature_extractor(
            audio_arrays, sampling_rate=16000, return_tensors=None, padding=False,
        )
        processed = inputs[audio_key]
    else:
        inputs = feature_extractor(
            audio_arrays, sampling_rate=16000, return_tensors="np", padding="longest",
        )
        features = inputs[audio_key]         # (B, max_frames, feat_dim)
        mask = inputs["attention_mask"]      # (B, max_frames)
        processed = [features[i, : int(mask[i].sum())] for i in range(len(features))]

    return {audio_key: processed, "labels": examples["_label"]}


class DataCollatorForInstance:
    """Pads audio within each training batch. Mirrors ssp's collator — handles
    the 1-D wav2vec2 case via feature_extractor.pad(), and the 2-D w2v-bert
    case manually (HF's SequenceFeatureExtractor._pad is 1-D only on some
    transformers versions)."""
    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor
        self.audio_key = feature_extractor.model_input_names[0]

    def __call__(self, features):
        import torch
        audio_seqs = [f[self.audio_key] for f in features]
        labels = [f["labels"] for f in features]

        if self.audio_key == "input_features":
            n_feat = None
            lens = []
            for a in audio_seqs:
                arr = np.asarray(a)
                if arr.ndim == 2:
                    lens.append(arr.shape[0])
                    if n_feat is None and arr.shape[1] > 0:
                        n_feat = arr.shape[1]
                else:
                    lens.append(0)
            if n_feat is None:
                n_feat = getattr(self.feature_extractor, "feature_size", 80) or 80
            max_len = max(1, max(lens))
            padded = np.zeros((len(audio_seqs), max_len, n_feat), dtype=np.float32)
            attn = np.zeros((len(audio_seqs), max_len), dtype=np.int64)
            for i, a in enumerate(audio_seqs):
                T = lens[i]
                if T > 0:
                    arr = np.asarray(a, dtype=np.float32)
                    padded[i, :T] = arr
                    attn[i, :T] = 1
                else:
                    attn[i, 0] = 1
            batch = {
                self.audio_key: torch.from_numpy(padded),
                "attention_mask": torch.from_numpy(attn),
            }
        else:
            batch = self.feature_extractor.pad(
                {self.audio_key: audio_seqs},
                padding=True, return_attention_mask=True, return_tensors="pt",
            )
        batch["labels"] = torch.tensor(labels, dtype=torch.float32)
        return batch


def build_hf_datasets(rows_train, rows_dev_by_src, rows_test_by_src,
                      feature_extractor, normalizer):
    from datasets import Dataset
    audio_key = feature_extractor.model_input_names[0]

    def to_ds(rows):
        items = [{
            "audio_path":  r["audio_path"],
            "_label":      normalizer.norm(r["label_scalar"]),
            "instance_id": r["instance_id"],
            "source":      r["source"],
            "label_scalar": r["label_scalar"],
        } for r in rows]
        ds = Dataset.from_list(items)
        ds = ds.map(
            lambda b: preprocess_function(b, feature_extractor),
            batched=True, batch_size=16,
            remove_columns=["audio_path", "_label"],
        )
        return ds

    train_ds = to_ds(rows_train) if rows_train else None
    dev_ds = {k: to_ds(v) for k, v in rows_dev_by_src.items()} if rows_dev_by_src else None
    test_ds = {k: to_ds(v) for k, v in rows_test_by_src.items() if v}
    return train_ds, dev_ds, test_ds


# ---------------------------------------------------------------------------
# Train + predict
# ---------------------------------------------------------------------------
def run(cfg, root, out_dir):
    import random
    import torch
    from transformers import Trainer, TrainingArguments

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)

    tag = cfg.run_tag or (
        f"{backbone_short(cfg.backbone)}__{cfg.train_input}"
        f"__e{cfg.num_epochs}_lr{cfg.learning_rate:g}_s{cfg.seed}"
    )
    if cfg.eval_only:
        tag = cfg.run_tag or f"{backbone_short(cfg.backbone)}__zshot"
    run_dir = out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== RUN {tag} ===")
    print(f"  backbone    = {cfg.backbone}")
    if cfg.eval_only:
        print("  (eval-only — no training)")
    else:
        print(f"  train_input = {cfg.train_input}  ({TRAIN_INPUTS[cfg.train_input]})")
        print(f"  lr={cfg.learning_rate}  batch={cfg.batch_size}x{cfg.grad_accum}  "
              f"epochs={cfg.num_epochs}  seed={cfg.seed}")
        print(f"  duration    = [{cfg.min_duration_s}, {cfg.max_duration_s}] s")
        print(f"  normalize   = {cfg.normalize}   loss = {cfg.loss_function}")
        if cfg.freeze_encoder:
            print("  freeze_encoder = True")
        if cfg.freeze_layers_upto:
            print(f"  freeze_layers_upto = {cfg.freeze_layers_upto}")

    # Data.
    if cfg.eval_only:
        train_rows, dev_by_src = [], {}
        normalizer = LabelNormalizer(kind="none")
        print("  (eval-only) using raw labels — no z-score normalization.")
    else:
        print("  loading train + dev...")
        train_rows, dev_by_src = load_train_dev(cfg, root)
        if not train_rows:
            raise SystemExit("no training rows loaded — check sources and duration filter.")
        normalizer = LabelNormalizer(kind=cfg.normalize).fit(
            [r["label_scalar"] for r in train_rows]
        )
        print(f"  train={len(train_rows)}  label_norm={normalizer.kind} "
              f"mean={normalizer.mean:.3f} std={normalizer.std:.3f}")
        print(f"  best-epoch restore keyed on: "
              f"eval_{cfg.best_dev_source}_{cfg.best_metric}")

    print("  loading test sets...")
    test_rows_by_src = load_test_sets(cfg, root)

    model, fe, model_type = build_model_and_extractor(cfg)
    print(f"  model_type  = {model_type}   sampling_rate = {fe.sampling_rate}")

    print("  building HF datasets (reads audio, runs feature extractor)...")
    t_build = time.time()
    train_ds, dev_ds, test_ds_by_src = build_hf_datasets(
        train_rows, dev_by_src, test_rows_by_src, fe, normalizer,
    )
    print(f"  datasets built in {time.time()-t_build:.1f}s")

    def compute_metrics_hf(eval_pred):
        preds = eval_pred.predictions.reshape(-1).tolist()
        labels = eval_pred.label_ids.reshape(-1).tolist()
        preds_raw = [normalizer.denorm(p) for p in preds]
        labels_raw = [normalizer.denorm(l) for l in labels]
        return compute_metrics_from_preds(labels_raw, preds_raw)

    train_sec = 0.0
    best_metric_value = None
    state_history = None
    collator = DataCollatorForInstance(fe)

    if cfg.eval_only:
        args = TrainingArguments(
            output_dir=str(run_dir / "_hf"),
            per_device_eval_batch_size=cfg.batch_size,
            dataloader_num_workers=cfg.dataloader_num_workers,
            report_to=[],
            remove_unused_columns=False,
            seed=cfg.seed,
        )
        trainer = Trainer(
            model=model, args=args,
            data_collator=collator,
            compute_metrics=compute_metrics_hf,
        )
    else:
        steps_per_epoch = max(
            math.ceil(len(train_ds) / cfg.batch_size) // max(1, cfg.grad_accum), 1,
        )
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
            remove_unused_columns=False,
            seed=cfg.seed,
        )
        trainer = Trainer(
            model=model, args=args,
            train_dataset=train_ds, eval_dataset=dev_ds,
            data_collator=collator,
            compute_metrics=compute_metrics_hf,
        )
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
                    "source":      src_name,
                    "backbone":    cfg.backbone,
                    "train_input": cfg.train_input if not cfg.eval_only else "0shot",
                    "gold_scalar": row["label_scalar"],
                    "pred_scalar": p_raw,
                    "gold_6cls":   LABELS_6[g6], "pred_6cls": LABELS_6[p6],
                    "gold_3cls":   LABELS_3[g3], "pred_3cls": LABELS_3[p3],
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
        "config":  asdict(cfg),
        "train_sources": TRAIN_INPUTS[cfg.train_input] if not cfg.eval_only else [],
        "train_n": len(train_rows),
        "dev_n_by_src":  {k: len(v) for k, v in dev_by_src.items()},
        "test_n_by_src": {k: len(v) for k, v in test_rows_by_src.items()},
        "label_norm":    {"kind": normalizer.kind,
                          "mean": normalizer.mean, "std": normalizer.std},
        "train_sec":     round(train_sec, 1),
        "best_dev_source": cfg.best_dev_source if not cfg.eval_only else None,
        "best_dev_metric": cfg.best_metric     if not cfg.eval_only else None,
        "best_dev_value":  best_metric_value,
        "model_type":      model_type,
        "state":           state_history,
        "metrics_by_test": per_src_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Model persistence policy: discard HF ckpt dir unless --keep-model.
    hf_dir = run_dir / "_hf"
    if hf_dir.exists():
        if cfg.keep_model and not cfg.eval_only:
            final_model_dir = run_dir / "model"
            print(f"  keeping model → saving to {final_model_dir.relative_to(root)}")
            trainer.save_model(str(final_model_dir))
            try:
                fe.save_pretrained(str(final_model_dir))
            except Exception as e:
                print(f"  [warn] feature-extractor save failed: {e!r}")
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
    p.add_argument("--backbone", "-b",
                   help="HF slug (facebook/wav2vec2-base | wav2vec2-xls-r-300m | w2v-bert-2.0)")
    p.add_argument("--train-input", "-x", choices=list(TRAIN_INPUTS),
                   help="ROG | PSMATCHED | ROG_PSM")
    p.add_argument("--epochs",     type=int)
    p.add_argument("--lr",         type=float)
    p.add_argument("--seed",       type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--min-duration", type=float, dest="min_duration_s",
                   help="In-memory duration lower bound in seconds (e.g. 2.0 to purge sub-2s overlaps).")
    p.add_argument("--max-duration", type=float, dest="max_duration_s",
                   help="In-memory duration upper bound in seconds (default 15.0).")
    p.add_argument("--normalize", choices=["zscore", "none"])
    p.add_argument("--loss",      choices=["mse", "l1", "ccc"], dest="loss_function",
                   help="mse|l1|ccc — ccc is concordance correlation, the "
                        "standard loss for dimensional SER (Wagner et al. 2022).")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="Head-only probe: lock the entire backbone, only train the head.")
    p.add_argument("--freeze-feature-extractor", action="store_true",
                   help="Lock just the CNN frontend; transformer blocks still train. "
                        "Standard recipe for dimensional SER.")
    p.add_argument("--freeze-layers-upto", type=int,
                   help="Lock CNN + first N transformer layers.")
    p.add_argument("--best-dev-source", choices=list(SOURCES))
    p.add_argument("--best-metric",     choices=["spearman", "macro_f1_3cls", "macro_f1_6cls", "r2"])
    p.add_argument("--out", "-o",  default=None)
    p.add_argument("--run-tag",    default=None)
    p.add_argument("--eval-only",  action="store_true")
    p.add_argument("--keep-model", action="store_true")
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
    if args.grad_accum is not None:      cfg.grad_accum = args.grad_accum
    if args.min_duration_s is not None:  cfg.min_duration_s = args.min_duration_s
    if args.max_duration_s is not None:  cfg.max_duration_s = args.max_duration_s
    if args.normalize is not None:       cfg.normalize = args.normalize
    if args.loss_function is not None:   cfg.loss_function = args.loss_function
    if args.freeze_encoder:              cfg.freeze_encoder = True
    if args.freeze_feature_extractor:    cfg.freeze_feature_extractor = True
    if args.freeze_layers_upto is not None: cfg.freeze_layers_upto = args.freeze_layers_upto
    if args.best_dev_source is not None: cfg.best_dev_source = args.best_dev_source
    if args.best_metric is not None:     cfg.best_metric = args.best_metric
    if args.eval_only:                   cfg.eval_only = True
    if args.keep_model:                  cfg.keep_model = True
    if args.run_tag is not None:         cfg.run_tag = args.run_tag

    out_dir = (Path(args.out) if args.out else (ROOT / cfg.out_dir)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run(cfg, ROOT, out_dir)
    print(f"\nWrote {out_dir / summary['run_tag']}/summary.json")


if __name__ == "__main__":
    main()

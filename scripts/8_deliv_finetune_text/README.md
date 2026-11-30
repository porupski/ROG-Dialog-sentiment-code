# `8_deliv_finetune_text` — HuggingFace deliverable fine-tune

Self-contained package that produces the Slovenian-text sentiment regressor
we publish on HuggingFace. Everything is cut down from the exploratory
`scripts/4_finetune_text/` folder to this single purpose.

## Layout

```
8_deliv_finetune_text/
├── README.md           (this file)
├── config.json         (engine defaults — CLI flags override)
├── finetune.py         (single engine: train + eval + predict)
├── run_sweep.py        (overnight 16-cell task list)
└── data_prep/
    ├── prep_parlasent.py                (download + canonical JSONL)
    ├── prep_parlaspeech_matched.py      (duration/WPS-matched ParlaSpeech-SI)
    └── prep_rog_test.py                 (--filter {full,2s,both})
```

Outputs land under `runs_8/` (never `runs/` — kept separate to isolate the
deliverable sweep from exploratory runs).

## The deliverable contract

- **Backbones**: `FacebookAI/xlm-roberta-large`, `classla/xlm-r-parlasent`.
- **Training inputs** (`--train-input`):
  - `GOLD` — `rog_dia_full` (unfiltered gold ROG)
  - `ASR`  — `rog_dia_full_asr` (unfiltered Chirp 3 ROG)
  - `GA`   — gold + ASR of the same rows (label preserved)
- **Five fixed eval sets** on every run:
  - `rog_dia_full`, `rog_dia_2s`, `rog_dia_full_asr`,
    `parlasent_sl`, `parlaspeech_matched`
- **Head**: scalar regression (`num_labels=1`, `problem_type="regression"`),
  MSE loss, z-score label normalization fit on the train pool.
- **Best-epoch restore** keyed on
  `eval_<best_dev_source>_<best_metric>` — default
  `rog_dia_full_asr` + `macro_f1_3cls`. TODO: Ivan to confirm the champion-
  picking rule at write-up.
- **Warmup**: 10 % of total training steps, resolved to `warmup_steps` inside
  `finetune.py`. The deprecated `warmup_ratio` argument is not used.
- **Model persistence**: default is to delete the HF checkpoint dir after
  predict. Pass `--keep-model` only on the final champion run.

## Regenerating the data

The engine reads from these files under `data/`. Full ParlaSpeech, ParlaSent,
and ROG gold are assumed present (identical to their current contents); the
prep scripts below reproduce the derived JSONLs byte-for-byte.

```
# 1. ParlaSent (download + canonicalize)
python3 scripts/8_deliv_finetune_text/data_prep/prep_parlasent.py

# 2. ParlaSpeech-SI matched to ROG distribution
python3 scripts/8_deliv_finetune_text/data_prep/prep_parlaspeech_matched.py

# 3. ROG test subsets (flat schema for probes; the engine reads the big jsonl
#    directly, but these are the pinned eval contracts)
python3 scripts/8_deliv_finetune_text/data_prep/prep_rog_test.py --filter both

# 4. ROG ASR JSONL — produced by the Chirp 3 pipeline, unchanged location:
#    scripts/7_open_router_asr/04_build_asr_jsonl.py
```

## Running the sweep

```
# Dry-run to see the 16 cells.
python3 scripts/8_deliv_finetune_text/run_sweep.py --dry-run

# Full overnight run on GPU 3.
python3 scripts/8_deliv_finetune_text/run_sweep.py --gpu 3

# Single step (e.g. just the 0-shot baseline).
python3 scripts/8_deliv_finetune_text/run_sweep.py --steps 1 --gpu 3
```

The 16 cells, in order:

| Step | Count | What                                                              |
|------|------:|-------------------------------------------------------------------|
| 1    |     1 | `classla/xlm-r-parlasent` 0-shot on the five eval sets            |
| 2a   |     3 | XLM-R-L × {GOLD, ASR, GA} at baseline recipe (e4 / lr8e-6 / s42)  |
| 2b   |     3 | ParlaSent-backbone × {GOLD, ASR, GA} at baseline recipe           |
| 3    |     9 | XLM-R-L + GA · epochs {4, 6, 8} × lrs {4e-6, 8e-6, 1.6e-5}         |

Each cell emits:

- `summary.json` — config, metrics per eval set, best-dev value, log history.
- `predictions_<src>.jsonl` — one row per test instance (gold, pred, 3-cls,
  6-cls) for all five eval sets.

Nothing writes model weights in the sweep. The final publishable checkpoint is
trained separately, after champion selection:

```
python3 scripts/8_deliv_finetune_text/finetune.py \
    --backbone <champion> --train-input <champion> \
    --epochs <champion> --lr <champion> --seed 42 \
    --keep-model --run-tag final_<name> \
    --out runs_8/final
```

## Direct single-cell usage

```
# Train a single cell
python3 scripts/8_deliv_finetune_text/finetune.py \
    --backbone FacebookAI/xlm-roberta-large \
    --train-input GA \
    --epochs 4 --lr 8e-6 --seed 42 \
    --out runs_8/test_cell

# Zero-shot only
python3 scripts/8_deliv_finetune_text/finetune.py \
    --backbone classla/xlm-r-parlasent --eval-only \
    --out runs_8/zshot
```

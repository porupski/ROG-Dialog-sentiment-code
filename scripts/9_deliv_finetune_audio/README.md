# `9_deliv_finetune_audio` — HuggingFace deliverable fine-tune (audio)

Audio analogue of `scripts/8_deliv_finetune_text/`. Trains a single-logit
regression head on top of three audio backbones and publishes the winner
as `classla/<winning-backbone>-rogsent-si`.

## Layout

```
9_deliv_finetune_audio/
├── README.md           (this file)
├── config.json         (engine defaults — CLI flags override)
├── finetune.py         (single engine: train + eval + predict)
├── run_sweep.py        (long task-list runner, pausable at block boundaries)
├── analyze_sweep.py    (leaderboard + heatmaps)
└── data_prep/
    ├── prep_rog_audio.py                       (writes data/rog_dia_v2_audio_regr.jsonl)
    └── prep_parlaspeech_matched_audio.py       (resolves sharded flac paths via ssp index)
```

Outputs land under `runs_9/` (parallel to `runs_8/`), never `runs/`.

## The deliverable contract

- **Backbones**: `facebook/wav2vec2-base`, `facebook/wav2vec2-xls-r-300m`,
  `facebook/w2v-bert-2.0`.
- **Training inputs** (`--train-input`):
  - `ROG`       — ROG-Dialog v2 only (labels 0..5 from the 6-way string label)
  - `PSMATCHED` — ParlaSpeech-SI matched to ROG only (real-valued sentiment_logit)
  - `ROG_PSM`   — union of the above, labels preserved per row
- **Two fixed eval sets** on every run:
  - `rog_dia_v2`, `parlaspeech_matched`
- **Head**: scalar regression. For wav2vec2-family (`wav2vec2-base`,
  `xls-r-300m`) a `Wav2Vec2ForRegression` head (masked mean-pool + Linear(1),
  MSE loss, ported from `ssp/4_instance_models/utils_instance_train.py`).
  For `w2v-bert-2.0` the twin `Wav2Vec2BertForRegression` head (same shape,
  2-D log-Mel input, uses `SeamlessM4TFeatureExtractor`).
- **Label normalization**: `zscore` (default) fits mean/std on the train pool
  and inverts at eval; `none` trains on raw labels. Toggle via `--normalize`.
- **Best-epoch restore** keyed on `eval_<best_dev_source>_<best_metric>`,
  default `rog_dia_v2` + `spearman`.
- **Duration filter**: `--min-duration` / `--max-duration` applied in-memory
  when the dataset is built. No separate pre-filtered JSONL is produced.
- **Model persistence**: default is to delete the HF checkpoint dir after
  predict. Pass `--keep-model` only on the final champion run.

## Label mapping

ROG carries a 6-way camelCase string under `labels.sentiment`. We map to an
integer 0..5 using the parlasent ordering (identical to `8_deliv_finetune_text`):

| int | ROG string              | parlasent label    |
|----:|-------------------------|--------------------|
| 0   | `predominantlyNegative` | Negative           |
| 1   | `mixedNegative`         | Mixed Negative     |
| 2   | `neutralNegative`       | Neutral Negative   |
| 3   | `neutralPositive`       | Neutral Positive   |
| 4   | `mixedPositive`         | Mixed Positive     |
| 5   | `predominantlyPositive` | Positive           |

ParlaSpeech-matched already carries `sentiment_logit` as a float; used as-is.

At eval, scalar predictions are rounded + clipped to `{0..5}` for F1 metrics,
and collapsed via `6 // 2` to a 3-class {negative, neutral, positive} label.

## Audio paths

- **ROG-Dialog v2** audio is in this repo at
  `data/processed_audio/ROG-Dialog-v2/`. Paths in the jsonl are repo-relative
  and resolved against the repo root at train-time.
- **ParlaSpeech-SI matched** audio is NOT in this repo — it lives in the
  Slavic Speech Pipeline at `/cache/ivanp/projects/slavic-speech-pipeline/`
  (remote-only mount). The data_prep script resolves sharded flac names via
  `data/processed_jsonl/parlaspeech_v4_si_audio_index.json` and writes
  absolute paths into the training JSONL. These scripts therefore only run
  on the remote.

## Regenerating the data

```
python3 scripts/9_deliv_finetune_audio/data_prep/prep_rog_audio.py
python3 scripts/9_deliv_finetune_audio/data_prep/prep_parlaspeech_matched_audio.py
```

The ROG prep reads `data/rog_dialog_v2_instance.jsonl`; the PSM prep reads
`data/parlaspeech_v4_si_matched_to_rog.jsonl` and the ssp audio index.

## Running the sweep

```
python3 scripts/9_deliv_finetune_audio/run_sweep.py --dry-run
python3 scripts/9_deliv_finetune_audio/run_sweep.py --gpu 0
python3 scripts/9_deliv_finetune_audio/run_sweep.py --steps 1 --gpu 0
```

## Direct single-cell usage

```
python3 scripts/9_deliv_finetune_audio/finetune.py \
    --backbone facebook/wav2vec2-xls-r-300m \
    --train-input ROG_PSM \
    --epochs 10 --lr 1e-5 --seed 42 \
    --out runs_9/test_cell

python3 scripts/9_deliv_finetune_audio/finetune.py \
    --backbone facebook/wav2vec2-xls-r-300m --eval-only \
    --out runs_9/zshot
```

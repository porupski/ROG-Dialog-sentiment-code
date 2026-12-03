# Sentiment Search

Probing where sentiment signal actually lives — **text vs audio, across models and domains** — for short Slovenian spoken utterances. Target deliverable: a Slovenian speech-sentiment model for 2–5 s dialogue clips.

Three data sources, same ParlaSent 0–5 ordinal schema:
- **ParlaSent-SL** — parliamentary text, 1,024 Slovenian sentences
- **ParlaSpeech-SI v4** — parliamentary speech (audio + transcripts), ParlaSent-labeled
- **ROG-Dialog v2** — colloquial Slovenian dialogue (audio + transcripts), human-labeled

See [`collective_results.md`](collective_results.md) for numbers and [`development_log.md`](development_log.md) for the how/why trail.

Webpage hosting active results: https://porupski.github.io/ROG-Dialog-sentiment-code/

ROG Dialog v2 on Clarin.si: http://hdl.handle.net/11356/2637

**Published text deliverable (2026-12-02):** `xlm-r-rogsent-si`, a scalar
regression head on `classla/xlm-r-parlasent` fine-tuned on gold ROG-Dialog v2.
Headline F1_3 at seed 42: 0.487 ROG-gold-full / 0.591 ROG-gold-2s /
0.467 ROG-asr-full / 0.538 ParlaSent-test / 0.690 ParlaSpeech-matched (mean
± σ over 5 seeds in the card). Card + reproducible sweep code under
[`published_models/xlm-r-rogsent-si/`](published_models/xlm-r-rogsent-si/) and
[`scripts/8_deliv_finetune_text/`](scripts/8_deliv_finetune_text/); plan at
[`published_models/PLAN.md`](published_models/PLAN.md).

Audio deliverable (`5_finetune_audio/`) is the next phase.

---

## Layout

```
data/                   source JSONLs + derived subsets  (gitignored)
misc/                   keys, cached raw downloads, notes (gitignored)
runs/                   all script outputs                (gitignored)
scripts/
  analyze_probe.py             analyzer for probe batches (02/04/05 predictions.jsonl)
  analyze_finetune.py          analyzer for finetune matrices (4_finetune_text summary.json)
  0_env_setup/                 conda env recipes (cloned from SSP)
  1_data_prep/
    01_build_subset.py         ROG eval subset + few-shot pool
    prep_parlasent.py          CLARIN.SI download + canonical JSONL
    prep_parlaspeech.py        slim a ParlaSpeech JSONL (drops heavy align fields)
  2_probe_text/
    02_run_openrouter_text.py  Claude / Gemini / GPT text zero/few-shot
    04_run_parlasent.py        local XLM-R family (fillmask / linear probe / regression head)
  3_probe_audio/
    05_run_openrouter_audio.py Gemini / GPT audio zero/few-shot
  4_finetune_text/
    finetune_text.py           single (backbone × mixture) regression fine-tune
    run_matrix.py              the full 3 × 7 matrix runner (subprocess per cell)
    utils_text_finetune.py
    config.json, README.md
  5_finetune_audio/            next phase — same shape as 4_finetune_text/
  7_open_router_asr/           Chirp-3 ROG transcripts (produced rog_dia_full_asr)
  8_deliv_finetune_text/       cut-down deliverable path for the HF text model:
    finetune.py, config.json   single engine (train + predict, --keep-model)
    run_sweep.py               sweep 1 — XLM-R-L vs ParlaSent baselines + XLM-R-L grid
    run_sweep2.py              sweep 2 — ParlaSent × {GOLD, ASR} epoch×LR grids
    run_sweep3.py              sweep 3 — context window ablation (negative)
    analyze_sweep.py           per-sweep report + seed-noise aggregator
    data_prep/                 self-contained JSONL regeneration
```

---

## Setup

```bash
bash scripts/0_env_setup/setup_env_cuda.sh   # or setup_env_cpu.sh for data prep
mamba activate ssp-cuda              # or ssp
```

Keys:

```bash
echo "<openrouter-key>" > misc/key.txt
```

## Data

**ROG-Dialog v2** — symlink from an existing checkout (text + audio):

```bash
ln -s /abs/path/to/slavic-speech-pipeline/data/processed_jsonl/rog_dialog_v2_instance.jsonl \
      data/rog_dialog_v2_instance.jsonl
mkdir -p data/processed_audio
ln -s /abs/path/to/slavic-speech-pipeline/data/processed_audio/ROG-Dialog-v2 \
      data/processed_audio/ROG-Dialog-v2
```

**ParlaSent** — downloads from CLARIN.SI:

```bash
python3 scripts/1_data_prep/prep_parlasent.py
```

**ParlaSpeech-SI v4** — slim the raw JSONL (drops `words_align` / `graph_align` / `linguistic_annots`, ~2/3 size reduction):

```bash
python3 scripts/1_data_prep/prep_parlaspeech.py
# default --src is /cache/ivanp/projects/slavic-speech-pipeline/data/unpacked/
#                  ParlaSpeech-SI-v4/ParlaSpeech-SI.v4.0/ParlaSpeech-SI.v4.0.jsonl
# default --out is data/parlaspeech_v4_si_utterance_instance.jsonl
```

If a dataset is missing, downstream scripts degrade gracefully — the finetune matrix tags affected cells `skipped(missing=...)` or `degraded(dropped=...)` instead of crashing.

## Pipeline

**Probe phase** — measure how far off-the-shelf systems get:

```bash
python3 scripts/1_data_prep/01_build_subset.py       # ROG 170-instance eval + 18 few-shots
python3 scripts/2_probe_text/02_run_openrouter_text.py
python3 scripts/2_probe_text/04_run_parlasent.py
python3 scripts/3_probe_audio/05_run_openrouter_audio.py
python3 scripts/analyze_probe.py runs/<batch_dir>
```

Each run writes `predictions.jsonl` in the same schema so `analyze_probe.py` works on any batch.

**Fine-tune phase — exploratory matrix** (`scripts/4_finetune_text/`):

```bash
# Smoke-test (CPU, ~1 min/cell, 128 train caps):
python3 scripts/4_finetune_text/run_matrix.py --mode test

# Full matrix (reserved GPU, tmux):
tmux new -s six
python3 scripts/4_finetune_text/run_matrix.py --mode full --use_gpu 2>&1 \
    | tee -a runs/finetune_$(date +%F_%H%M).log

# Summarize (CSV + markdown + heatmaps):
python3 scripts/analyze_finetune.py runs/finetune_<stamp>
```

**Fine-tune phase — HF deliverable** (`scripts/8_deliv_finetune_text/`, outputs to `runs_8/`):

```bash
# Three overnight sweeps picked the recipe: ParlaSent backbone, gold ROG-Dialog,
# epochs=4, lr=8e-6, max_length=128. See published_models/PLAN.md.
CUDA_VISIBLE_DEVICES=3 python3 scripts/8_deliv_finetune_text/run_sweep.py   # sweep 1
CUDA_VISIBLE_DEVICES=3 python3 scripts/8_deliv_finetune_text/run_sweep2.py  # sweep 2
CUDA_VISIBLE_DEVICES=3 python3 scripts/8_deliv_finetune_text/run_sweep3.py  # sweep 3 (context, negative)
python3 scripts/8_deliv_finetune_text/analyze_sweep.py runs_8/sweep_<stamp>

# 5-seed noise bar + publishable checkpoint:
#   see scripts/8_deliv_finetune_text/run_sweep2.py docstring for the exact loop
```

The analyzers are deliberately separate — `analyze_probe.py` reads `predictions.jsonl`
batches (Krippendorff across runs, confusion matrices); `analyze_finetune.py` reads the
per-cell `summary.json` from the 4_ matrix engine; `analyze_sweep.py` (in `8_deliv_...`)
reads the per-cell summaries from `runs_8/` and condenses to the format the HF card expects.

See [`scripts/4_finetune_text/README.md`](scripts/4_finetune_text/README.md) and
[`scripts/8_deliv_finetune_text/README.md`](scripts/8_deliv_finetune_text/README.md) for details.

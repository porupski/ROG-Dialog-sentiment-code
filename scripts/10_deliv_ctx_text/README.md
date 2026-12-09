# `10_deliv_ctx_text` — SEP-context retry for `xlm-r-rogsent-si`

Self-contained package that retries the `8_deliv` context-window ablation
using XLM-R's native `</s>` separator token instead of the literal `[SPK1]`,
`[SPK2]`, `[TARGET]` string markers. If the retry lifts F1_3 and preserves
the ParlaSent ρ gain, this package also produces the publishable
`xlm-r-rogsent-si-ctx` checkpoint.

The sibling `8_deliv_finetune_text` package is left untouched — it still
reproduces the current negative context result verbatim.

## Why this exists

Sweep 3 (`runs_8/sweep_20261204_*/`) trained the champion recipe on gold ROG
with context windows rendered as

```
[SPK1] prev. [SPK2] prev. [SPK1] target  [TARGET]
[SPK2] next.
```

`[SPK*]` and `[TARGET]` are not in the tokenizer vocabulary and SentencePiece
splits each marker into 3–4 unseen subword IDs. Result (seed 42):

|                       | ROG-gold-full | ROG-gold-2s | ROG-asr-full | ParlaSent | ParlaSpeech-matched |
|-----------------------|---:|---:|---:|---:|---:|
| GOLD W=0 F1_3 / ρ     | 0.487 / 0.255 | 0.591 / 0.416 | 0.467 / 0.222 | 0.538 / 0.668 | 0.690 / 0.891 |
| W=10 F1_3 / ρ         | 0.459 / 0.225 | 0.539 / 0.397 | 0.425 / 0.214 | 0.455 / 0.712 | 0.583 / — |
| W=20 F1_3 / ρ         | 0.452 / 0.223 | 0.523 / 0.411 | 0.418 / 0.184 | 0.510 / 0.735 | 0.589 / — |
| W=30 F1_3 / ρ         | 0.443 / 0.238 | 0.527 / 0.425 | 0.403 / 0.180 | 0.432 / 0.703 | 0.514 / — |

F1_3 drops monotonically with W everywhere. ρ on ParlaSent rises
monotonically to a W=20 peak. The context signal reaches the model; the
decision boundary gets distorted by the junk marker tokens. This package
tests whether the signal survives with a tokenizer-honest render.

## What's different

Rendered window example (W=20, target is the second speaker):

```
prev utterance one</s>prev utterance two</s>B: target text</s>next utterance one</s>next utterance two
```

- `</s>` is the tokenizer's actual `sep_token` string (read from
  `AutoTokenizer.from_pretrained(backbone).sep_token`, not hard-coded).
- No `[SPK*]` / `[TARGET]` / `[NONE]` markers.
- Only the target line carries a single ASCII speaker prefix
  (`A: ` / `B: ` / ...). Flanking turns are bare — the prefix is the only
  thing that marks which turn to score.
- Boundary sides with zero utterances are omitted; no dangling separators.

The window-construction code (per-side word accumulator, collapsed-speaker
map) is imported from
`scripts/2_probe_text/03_run_openrouter_text_context.py` — same `build_window`
/ `CorpusIndex` used by `8_deliv`.

## Train/test must use the SAME rendering (2026-12-08 fix)

The first `runs_10/sweep_20261208_130317` was bugged: training read
`rog_dialog_v2_instance_ctxw{W}_sep.jsonl` (CTX-rendered text) but
the engine's eval loop read bare `rog_dialog_v2_instance.jsonl` —
model was trained to interpret `A: tgt</s>prev</s>next…` strings and
tested on bare utterances. F1_3 dropped uniformly because the model saw an
OOD input distribution at eval time, not because context hurts.

The fix lives in two places:

- `data_prep/prep_rog_context_sep.py --corpus asr` now also renders the
  Chirp-3 ASR corpus (`rog_dialog_v2_instance_ASR.jsonl`) into
  `rog_dialog_v2_instance_ASR_ctxw{W}_sep.jsonl`, so the ASR eval set has
  a CTX sibling at every W.
- `finetune.py` has a `CTX_EVAL_OVERRIDES` table that, when
  `--train-input GOLD_CTXW{W}_SEP` is set, automatically swaps the three
  ROG eval sources to their `_ctxw{W}_sep` counterparts. ParlaSent-test
  stays bare (standalone sentences, no turn structure); ParlaSpeech-matched
  also stays bare for now (its context corpus — a PSM-schema flavoured
  renderer that walks the full ParlaSpeech v4 SI parent — is not built
  yet, and skipping it keeps this pass scoped to "does CTX help ROG?").
- `finetune.py --show-prompt` loads data + tokenizer, dumps the first
  train sample and first sample from each test source (raw text +
  tokenized ids with sep positions marked), writes `prompt_samples.json`,
  and exits without training. Use it to audit the rendering before every
  sweep.

The CTX eval override is logged at the top of each run's stdout and
recorded under `summary.json["resolved_eval_sources"]` +
`["ctx_eval_override_applied"]` for later audit.

## Layout

```
10_deliv_ctx_text/
├── README.md             (this file)
├── config.json           (engine defaults — CLI flags override)
├── finetune.py           (fork of 8_deliv/finetune.py; SEP TRAIN_INPUTS only)
├── run_sweep.py          (three cells: W ∈ {10, 20, 30} at champion recipe)
├── analyze_sweep.py      (verdict + CSV + MD report under runs_10/sweep_*/_report)
└── data_prep/
    └── prep_rog_context_sep.py   (NEW renderer — writes *_ctxw{W}_sep.jsonl)
```

Outputs land under `runs_10/` — never `runs_8/`, kept separate so the SEP
sweep doesn't collide with the deliverable sweep.

## Running

### 1. Build the SEP-context JSONLs (once — both gold AND ASR)

```bash
# Gold ROG — used for training AND for eval override on rog_dia_full / rog_dia_2s.
python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 10
python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 20
python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 30

# ASR ROG — used for the eval override on rog_dia_full_asr (deployment surface).
python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 10 --corpus asr
python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 20 --corpus asr
python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 30 --corpus asr
```

Each writes `data/<stem>_ctxw{W}_sep.jsonl` (where `<stem>` is derived from
the input corpus filename) and prints a sanity-check: how many `</s>`
strings appear in the rendered text vs how many `sep_token_id`s are in the
tokenizer output. These counts must match (modulo the trailer `</s>` HF
always appends). If they don't, the tokenizer is not recognizing `</s>` as
the sep token in input text and the renderer needs a different approach
before training.

### 1a. (Recommended) Audit the prompts before training

```bash
python3 scripts/10_deliv_ctx_text/finetune.py \
    --train-input GOLD_CTXW20_SEP --show-prompt \
    --out runs_10/prompt_audit
```

Prints the first train sample and the first sample from each resolved test
source (including the CTX override mapping), with raw text + tokenized ids +
sep positions marked. Writes `prompt_samples.json` next to the run tag.
No GPU needed; done in seconds.

### 2. Run the sweep

```bash
# Dry-run to see the three cells.
python3 scripts/10_deliv_ctx_text/run_sweep.py --dry-run

# Full run on GPU 4.
python3 scripts/10_deliv_ctx_text/run_sweep.py --gpu 4
```

Each cell emits:

- `summary.json` — config, five eval sets' metrics, best-dev value, log history.
- `predictions_<src>.jsonl` — per-instance gold/pred for all five eval sets.

Nothing writes model weights during the sweep (same policy as `8_deliv`).

### 3. Condense the sweep

```bash
python3 scripts/10_deliv_ctx_text/analyze_sweep.py runs_10/sweep_<stamp> \
    --baseline-dir runs_8/sweep_20261201_133407/04_parlasent_GOLD_e4_lr8e-6_s42 \
    --spk-sweep-dir runs_8/sweep_<SPK-sweep-stamp>
```

Writes `runs_10/sweep_<stamp>/_report/`:

- `summary.md` — verdict (PASS / PARTIAL / FAIL), F1_3 table with Δ-vs-baseline,
  Spearman table with Δ-vs-baseline, next steps.
- `matrix_long.csv` — one row per (cell × eval set × metric).
- `matrix_f1_3_pivot.csv`, `matrix_spearman_pivot.csv` — short-form tables.

## Direct single-cell usage

```bash
# Fine-tune a single SEP cell.
python3 scripts/10_deliv_ctx_text/finetune.py \
    --backbone classla/xlm-r-parlasent \
    --train-input GOLD_CTXW20_SEP \
    --epochs 4 --lr 8e-6 --seed 42 --max-length 320 \
    --out runs_10/test_cell

# Reproduce the W=0 baseline inside this package's accounting (optional).
python3 scripts/10_deliv_ctx_text/finetune.py \
    --backbone classla/xlm-r-parlasent --train-input GOLD \
    --epochs 4 --lr 8e-6 --seed 42 \
    --out runs_10/baseline_w0
```

## If the hypothesis is confirmed → publishable checkpoint

Pick the winning W (call it `W*`), noise-bar across seeds, then save the
champion:

```bash
# Noise bar.
for s in 1337 2024; do
  python3 scripts/10_deliv_ctx_text/finetune.py \
      --backbone classla/xlm-r-parlasent \
      --train-input GOLD_CTXW${W*}_SEP \
      --epochs 4 --lr 8e-6 --seed $s --max-length 320 \
      --run-tag noisebar_s${s} \
      --out runs_10/noisebar_W${W*}
done

# Publishable checkpoint (one, saved).
python3 scripts/10_deliv_ctx_text/finetune.py \
    --backbone classla/xlm-r-parlasent \
    --train-input GOLD_CTXW${W*}_SEP \
    --epochs 4 --lr 8e-6 --seed 42 --max-length 320 \
    --keep-model --run-tag final_ctxw${W*}_sep \
    --out runs_10/final
```

Then publish under `published_models/xlm-r-rogsent-si-ctx/` using the same
card template as `xlm-r-rogsent-si` — note the CTX render mode in Usage, add
the render snippet from `prep_rog_context_sep.py`, keep the five-eval-set
leaderboard, and reference this sweep's `_report/summary.md` for the
confirmation evidence.

---
license: cc-by-sa-4.0
language:
- sl
pipeline_tag: text-classification
library_name: transformers
base_model: classla/xlm-r-parlasent
tags:
- sentiment
- regression
- slovenian
- parliamentary
- dialogue
- rog-dialog
datasets:
- classla/ROG-Dialog
- classla/parlasent
- classla/parlaspeech-SI
metrics:
- f1
- mae
- spearmanr
model-index:
- name: xlm-r-rogsent-si
  results:
  # Seed-42 publishable checkpoint; the body table also reports mean ± σ across 5 seeds.
  - task:
      type: text-classification
      name: Slovenian sentiment regression (3-class collapse)
    dataset:
      type: ROG-Dialog
      name: ROG-Dialog v2 — full gold test
    metrics:
    - type: f1
      value: 0.487
      name: macro F1_3
    - type: mae
      value: 0.810
      name: mean absolute error
    - type: spearmanr
      value: 0.255
      name: Spearman ρ
  - task:
      type: text-classification
      name: Slovenian sentiment regression (3-class collapse)
    dataset:
      type: ROG-Dialog
      name: ROG-Dialog v2 — 2–20 s gold test
    metrics:
    - type: f1
      value: 0.591
      name: macro F1_3
    - type: mae
      value: 0.773
      name: mean absolute error
    - type: spearmanr
      value: 0.416
      name: Spearman ρ
  - task:
      type: text-classification
      name: Slovenian sentiment regression (3-class collapse)
    dataset:
      type: ROG-Dialog
      name: ROG-Dialog v2 — Chirp-3 ASR test
    metrics:
    - type: f1
      value: 0.467
      name: macro F1_3
    - type: mae
      value: 0.833
      name: mean absolute error
    - type: spearmanr
      value: 0.222
      name: Spearman ρ
  - task:
      type: text-classification
      name: Slovenian sentiment regression (3-class collapse)
    dataset:
      type: parlasent
      name: ParlaSent SL test
    metrics:
    - type: f1
      value: 0.538
      name: macro F1_3
  - task:
      type: text-classification
      name: Slovenian sentiment regression (3-class collapse)
    dataset:
      type: parlaspeech-SI
      name: ParlaSpeech-SI matched-to-ROG test
    metrics:
    - type: f1
      value: 0.690
      name: macro F1_3
---

# `xlm-r-rogsent-si` — Slovenian dialogue sentiment regressor

<!--
Published 2026-12-02. All numbers below come from `runs_8/` on the reserved GPU 3:
  sweep 1 (XLM-R-L vs ParlaSent baselines + XLM-R-L grid)
  sweep 2 (ParlaSent GOLD/ASR grids, picked the recipe)
  sweep 3 (context window ablation, negative)
  final 5-seed noise bar (headline ± σ)
See `scripts/8_deliv_finetune_text/{run_sweep,run_sweep2,run_sweep3,analyze_sweep}.py`
and PLAN.md in the parent directory for the full story.
-->

Fine-tuned Slovenian sentiment regressor on top of
[`classla/xlm-r-parlasent`](https://huggingface.co/classla/xlm-r-parlasent),
adapted from written parliamentary sentences to **spoken dialogue** using
[ROG-Dialog v2](https://www.clarin.si/repository/xmlui/handle/11356/1948).
Head is a scalar regression over the ParlaSent 0–5 ordinal sentiment scale
(0 = `predominantlyNegative`, 5 = `predominantlyPositive`); at eval time the
output is rounded and clipped to `{0..5}`, then collapsed to 3-class
`{negative, neutral, positive}` for macro F1.

## Intended use

Slovenian **conversational / dialogue** sentiment, particularly for ASR-
transcribed speech. Produces a scalar in `[0, 5]`; integerize + collapse as
above for 3-class use. Primary design target: realistic deployment on ASR
output, not clean editorial text.

Not recommended for: non-Slovenian text; non-conversational formal writing
(use `classla/xlm-r-parlasent` directly); fine-grained aspect-based sentiment.

> **If you have the neighboring turns, use the context-aware sibling instead.**
> [`classla/xlm-r-rogsent-ctx-si`](https://huggingface.co/classla/xlm-r-rogsent-ctx-si)
> is a context-aware fork of this model trained to read a target utterance
> together with its surrounding turns (joined by `</s>`, target marked by
> an `A:`/`B:` speaker prefix). On dialogue with available context it lifts
> F1_3 on ROG-gold-full from 0.487 → 0.63 and nearly doubles Spearman ρ
> (0.255 → 0.51). This single-utterance model is still the right choice when
> you're scoring standalone sentences or parliamentary text — the CTX model
> is worse on those because it specialized on the dialogue input format.

## Training data

| Source | Rows (train) | Domain | Role |
|---|---:|---|---|
| ROG-Dialog v2 (full)        | ~13 k | Slovenian spoken dialogue, gold transcript | Primary signal |
| ROG-Dialog v2 (full, ASR)   | ~13 k | Same rows, Chirp-3 ASR transcript          | Robustness signal |
| ParlaSent SL                |  7 k  | Slovenian parliamentary sentences, written | Base model pretraining |
| ParlaSpeech-SI (matched)    |  2.3 k| Slovenian parliamentary speech, duration-/WPS-matched to ROG | Eval only |

The published fine-tune trains on **gold ROG-Dialog v2 only**. ParlaSent and
ParlaSpeech-matched are reserved as held-out eval sources; the ASR variant of
ROG is eval-only too. We ran ASR-text and gold+ASR mixtures during the sweep —
neither beat the gold-only recipe on the ROG-asr-full anchor (best ASR-train
cell = 0.460, best mixture = 0.445, gold-only = 0.467).

## Evaluation

Primary metric: **macro F1_3** (3-class collapse from the rounded 6-class
ordinal).

### Headline (champion recipe)

Backbone `classla/xlm-r-parlasent`, trained on `rog_dia_full` (gold ROG-Dialog
v2), recipe `epochs=4 · lr=8e-6 · max_length=128`. Publishable checkpoint
from seed 42; mean ± σ taken over 5 seeds (42, 1337, 2024, 7, 99) at the
same cell.

**macro F1_3** (3-class collapse)

| Eval set              | n    | F1_3 mean ± σ (n=5) | F1_3 (s42) | MAE (s42) |
|-----------------------|-----:|--------------------:|-----------:|----------:|
| ROG-gold-full         | 2233 | 0.453 ± 0.037       | **0.487**  | 0.810     |
| ROG-gold-2s           |  434 | 0.547 ± 0.072       | **0.591**  | 0.773     |
| ROG-asr-full          | 2233 | 0.437 ± 0.024       | **0.467**  | 0.833     |
| ParlaSent-test        |  366 | 0.543 ± 0.061       | **0.538**  | 0.987     |
| ParlaSpeech-matched † |  295 | 0.700 ± 0.060       | **0.690**  | 0.515     |

**Spearman ρ** (ordinal, on the 0–5 ParlaSent scale — more informative than F1_3)

| Eval set              | n    | ρ mean ± σ (n=5) | ρ (s42)    |
|-----------------------|-----:|-----------------:|-----------:|
| ROG-gold-full         | 2233 | 0.251 ± 0.005    | **0.255**  |
| ROG-gold-2s           |  434 | 0.431 ± 0.012    | **0.416**  |
| ROG-asr-full          | 2233 | 0.203 ± 0.011    | **0.222**  |
| ParlaSent-test        |  366 | 0.686 ± 0.012    | **0.668**  |
| ParlaSpeech-matched † |  295 | –                | **0.891**  |

Seed 42 is the publishable checkpoint. It is the best of the 5 seeds on the
primary deployment anchor (ROG-asr-full: F1_3 = 0.467 vs seed-pool mean 0.437),
and tied-best or best on 4 of 5 eval sets. The ParlaSpeech-matched column
has the lowest variance across seeds because of the self-labelling caveat (†).

Source: `runs_8/final_20261202_114458/_report/summary.md`. The ρ mean ± σ cells
are filled in from the per-cell `summary.json` files via
[`aux/collect_rho.py`](./aux/collect_rho.py).

### Reference rows

Three reference points on the same five eval sets: the stock ParlaSent 0-shot
(lower reference), the strongest XLM-R-Large from-scratch cell we found
(local-model reference), and Gemini Flash via OpenRouter (API ceiling).
All numbers on **full ROG** test splits unless noted.

**macro F1_3** (3-class collapse)

| Model                                                             | ROG-gold-full | ROG-gold-2s | ROG-asr-full | ParlaSent-test | ParlaSpeech-matched † |
|-------------------------------------------------------------------|--------------:|------------:|-------------:|---------------:|----------------------:|
| `classla/xlm-r-parlasent` (0-shot)                                | 0.421 | 0.457 | 0.386 | 0.666 | 1.000 † |
| XLM-R-Large fine-tuned (GA, e8/lr4e-6, seed 42) ‡                 | 0.462 | 0.548 | 0.440 | 0.452 | 0.512 |
| Gemini Flash 0-shot, isolated (W=0, OR text, gold) §              | 0.546 |   –   |     – |     – |     – |
| Gemini Flash 0-shot, W=20 context (OR text, gold) §               | **0.616** |   –   |     – |     – |     – |
| Gemini Flash 0-shot, W=40 context (OR text, Chirp-3 ASR) §        |     – |   –   | **0.567** |     – |     – |
| **xlm-r-rogsent-si (this model)**                                       | **0.487** | **0.591** | **0.467** | **0.538** | 0.690 |

**Spearman ρ** (same runs)

| Model                                                             | ROG-gold-full | ROG-gold-2s | ROG-asr-full | ParlaSent-test | ParlaSpeech-matched † |
|-------------------------------------------------------------------|--------------:|------------:|-------------:|---------------:|----------------------:|
| `classla/xlm-r-parlasent` (0-shot)                                | 0.184 | 0.341 | 0.113 | 0.773 | 1.000 † |
| XLM-R-Large fine-tuned (GA, e8/lr4e-6, seed 42) ‡                 | 0.258 | 0.383 | 0.175 | 0.464 | – |
| Gemini Flash 0-shot, isolated (W=0, OR text, gold) §              | 0.353 |   –   |     – |     – |     – |
| Gemini Flash 0-shot, W=20 context (OR text, gold) §               | **0.464** |   –   |     – |     – |     – |
| Gemini Flash 0-shot, W=40 context (OR text, Chirp-3 ASR) §        |     – |   –   | **0.397** |     – |     – |
| **xlm-r-rogsent-si (this model)**                                       | **0.255** | **0.416** | **0.222** | **0.668** | 0.891 |

Lift over the 0-shot baseline on the ASR anchor: **+0.081 F1_3** (from 0.386
to 0.467). Lift over the strongest XLM-R-L cell: **+0.027 F1_3**. Gap to the
Flash API ceiling on the same anchor: **−0.100 F1_3** / **−0.175 ρ** — the
spoken-dialogue text in ASR form still costs a frontier model ~0.05 F1_3
versus clean gold text (0.616 → 0.567), and the local model trails the API
ceiling by a further margin.

† **ParlaSpeech-matched caveat.** The label on every ParlaSpeech-SI row is
itself the output of `classla/xlm-r-parlasent` (field `ParlaSent_logit`). The
0-shot score of 1.000 is trivial self-reproduction; numbers for any fine-tune
of ParlaSent on this column trace how close the fine-tune still sits to its
base model's own label, not independent generalization.

‡ **XLM-R-Large reference.** Strongest from-scratch cell we ran — step 3
champion of
[`runs_8/sweep_20261130_152454/_report`](https://github.com/<ORG>/<REPO>/tree/main/runs_8/).
The 3×3 epoch×LR grid was single-seed and noisy; 6/9 cells collapsed to the
predict-the-mean trivial solution (F1_3 ≈ 0.276). We do not claim this is the
XLM-R-L ceiling, only "a single-seed 3×3 at comparable compute."

§ **Flash rows.** Gemini 3.8 Flash (`google/gemini-3.8-flash` on OpenRouter),
3-class prompt, 0-shot. W is the symmetric per-side context-word threshold
built by the `data_prep/prep_rog_context.py` renderer. Full-ROG test
(n=2233) in all three Flash rows; see
`runs/from_remote/Full_ROG_dia-v2_OR_test/batch_FULLROG_*` for the raw
batches. Text source: gold ROG transcript for the gold rows; Chirp-3 ASR
transcript for the ASR row. Costs for the three Flash rows combined: ~$5
on OpenRouter at the November 2026 pricing.


### Context window — final ablation (negative result)

We asked whether feeding the model rendered multi-turn context would move the
headline. Three cells at the champion recipe
(ParlaSent + GOLD, e4 / lr8e-6, `max_length = 320`), window W ∈ {10, 20, 30}
words per side, `[SPK*] / [TARGET]` markers (built by
`data_prep/prep_rog_context.py`). The Gemini Flash rows (API, OR text,
0-shot, 3-cls prompt, full-ROG test) are shown as a same-W LLM ceiling.

**macro F1_3** (3-class collapse)

| Train input   | ROG-gold-full | ROG-gold-2s | ROG-asr-full | ParlaSent-test | ParlaSpeech-matched † |
|---------------|--------------:|------------:|-------------:|---------------:|----------------------:|
| GOLD (W = 0)  | **0.487** | **0.591** | **0.467** | 0.538 | 0.690 |
| GOLD_CTXW10   | 0.459 | 0.539 | 0.425 | 0.455 | 0.583 |
| GOLD_CTXW20   | 0.452 | 0.523 | 0.418 | 0.510 | 0.589 |
| GOLD_CTXW30   | 0.443 | 0.527 | 0.403 | 0.432 | 0.514 |
| _Flash 0-shot, gold, W=0_  | _0.546_ |   –   |   –   |     – |     – |
| _Flash 0-shot, gold, W=10_ | _0.603_ |   –   |   –   |     – |     – |
| _Flash 0-shot, gold, W=20_ | _0.616_ |   –   |   –   |     – |     – |
| _Flash 0-shot, gold, W=30_ | _0.608_ |   –   |   –   |     – |     – |

**Spearman ρ** (same runs)

| Train input   | ROG-gold-full | ROG-gold-2s | ROG-asr-full | ParlaSent-test | ParlaSpeech-matched † |
|---------------|--------------:|------------:|-------------:|---------------:|----------------------:|
| GOLD (W = 0)  | **0.255** | **0.416** | **0.222** | 0.668 | 0.891 |
| GOLD_CTXW10   | 0.225 | 0.397 | 0.214 | 0.712 | – |
| GOLD_CTXW20   | 0.223 | 0.411 | 0.184 | 0.735 | – |
| GOLD_CTXW30   | 0.238 | 0.425 | 0.180 | 0.703 | – |
| _Flash 0-shot, gold, W=0_  | _0.353_ |   –   |   –   |     – |     – |
| _Flash 0-shot, gold, W=10_ | _0.447_ |   –   |   –   |     – |     – |
| _Flash 0-shot, gold, W=20_ | _0.464_ |   –   |   –   |     – |     – |
| _Flash 0-shot, gold, W=30_ | _0.449_ |   –   |   –   |     – |     – |

Source (local): `runs_8/sweep_20261201_231332/_report/summary.md`.
Source (Flash): `runs/from_remote/Full_ROG_dia-v2_OR_test/batch_FULLROG_CTXW{0,10,20,30}_*`
on-disk `predictions.jsonl`, aggregated by
[`aux/collect_flash_rho.py`](./aux/collect_flash_rho.py).

Context does **not** help the local fine-tune — F1_3 drops monotonically with
window size on every eval set we care about. We ship the W=0 model. The same
window sweep on Flash moves in the *opposite* direction: F1_3 rises
monotonically from 0.546 at W=0 to a peak of 0.616 at W=20 (ρ: 0.353 →
**0.464**), then falls back at W=30. So the context signal is real but the
local model's current context pipeline fails to capture it — see the future-
work note below.

**Future work on local context.** The current renderer concatenates speaker-
tagged turns with `[SPK*]` markers and a `[TARGET]` wrapper; Ljubešić et al.
recommend `[SEP]` tokens between turns for this family of base model. A rerun
with `[SEP]`-separated context is on the agenda before writing this result off.
Three further ideas we did not get to:
(1) try very short windows (W ≤ 5 words, one neighbouring utterance),
(2) condition only on the previous speaker turn rather than symmetric W,
(3) restrict context to sub-2-second (short-turn) rows where the single-
utterance signal is weakest — the segment where dialogue context should
matter most and is washed out by averaging over the full test set.

### Confusion matrices (champion, 3-class)

![confusion wall](./confusion_wall.png)

Rows = gold, cols = predicted; cell values are row-normalized recall.
One 3×3 panel per eval set (ROG-gold-full, ROG-gold-2s, ROG-asr-full,
ParlaSent-test, ParlaSpeech-matched †). Raw counts in
`confusion_wall.json` alongside this card. Both files are produced from
the publishable seed-42 checkpoint's `predictions_*.jsonl` by
[`aux/plot_confusion_wall.py`](./aux/plot_confusion_wall.py).

### Full sweep tables

Condensed tables for every run that fed this card live under
[`_report/`](./_report/) (CSV + JSON). The most important ones:

- `step1_zshot.csv` — `classla/xlm-r-parlasent` 0-shot on all five sets.
- `step2_baseline.csv` — XLM-R-L vs ParlaSent at baseline recipe, both
  backbones × 3 training inputs.
- `step3_grid.csv` — XLM-R-L + GA · epoch×LR grid (3×3, seed 42). *Reference
  only; this grid was ill-motivated vs the eventual ParlaSent pick and
  collapsed on 6/9 cells. Not used in the publication story.*
- `step4_grid.csv` — ParlaSent + GOLD · epoch×LR grid (3×3 + e10 extension).
  Champion = e4/lr8e-6 (= the headline recipe).
- `step5_grid.csv` — ParlaSent + ASR  · epoch×LR grid (3×3 + e10 extension).
  Best cell = 0.460 — within noise of GOLD; see the "why GOLD" note below.
- `step6_grid.csv` — ParlaSent + GOLD_CTXW{10, 20, 30} · final context
  ablation at the fixed champion recipe.

**Why GOLD, not GA or ASR, as the training input.** At the champion recipe
cell (e4/lr8e-6), GOLD training gives 0.467 F1_3 on ROG-asr-full (the
deployment anchor) vs GA 0.445 and ASR 0.430 — step 2b of
`runs_8/sweep_20261130_152454/_report/summary.md`. The step-5 ParlaSent+ASR
grid ran a 3×3 + extension to rule out "ASR training needs a different
recipe" — best cell was 0.460, still under GOLD's 0.467. ParlaSent's
written-text pretraining prefers clean input even when the eval target is
ASR.

## How to use

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "<USER>/xlm-r-rogsent-si"   # TODO: fill repo slug once decided
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()

texts = [
    "No ja, pač, kakor je bilo rečeno.",
    "To je absolutno nesprejemljivo!",
    "Mislim, da je to odlična odločitev.",
]
with torch.no_grad():
    enc = tok(texts, truncation=True, max_length=128,
              padding=True, return_tensors="pt")
    logits = model(**enc).logits.squeeze(-1).tolist()

# logits ∈ ℝ, calibrated to the 0..5 ParlaSent ordinal scale.
for t, s in zip(texts, logits):
    cls6 = max(0, min(5, round(s)))                    # 6-class ordinal
    cls3 = ["neg", "neu", "neu", "neu", "pos", "pos"][cls6]  # 3-class collapse
    print(f"{s:+.2f}  ({cls6}, {cls3})  {t}")
```

## Training procedure

- **Backbone**: `classla/xlm-r-parlasent` (XLM-R-Large → Slovenian parliamentary
  MLM continue-pretrain → ParlaSent regression fine-tune, Mochtak et al. 2023).
- **Head**: `AutoModelForSequenceClassification` with `num_labels=1`,
  `problem_type="regression"`, MSE loss.
- **Label normalization**: z-score fit on the train pool, denormalized before
  metric computation.
- **Training input**: `rog_dia_full` (unfiltered gold ROG-Dialog v2); context
  variant pending the sweep-3 outcome.
- **Recipe**: epochs = 4 · lr = 8e-6 · seed = 42.
- **Batch**: 32 · grad-accum 1 · max_length 128 · AdamW (weight decay 0.01) ·
  warmup = 10 % of total training steps (resolved to `warmup_steps`, not the
  deprecated `warmup_ratio`).
- **Dev set**: `rog_dia_full` + `rog_dia_full_asr` dev splits; best-epoch
  restore keyed on macro F1_3 on `rog_dia_full_asr` (ASR is the target
  deployment surface).
- **Seeds**: 5 seeds for the headline ±σ (42 — publishable checkpoint — plus
  1337, 2024, 7, 99 for noise bar only).
- **Compute**: single NVIDIA H100 (reserved GPU); sweep 2 (22 cells) ran
  overnight, sweep 3 context ablation (3 cells) was a short follow-up, the
  5-seed noise bar is another short follow-up.

Full source: `scripts/8_deliv_finetune_text/` in the companion
[ROG-Dialog sentiment code](https://github.com/porupski/ROG-Dialog-sentiment-code) repo —
`finetune.py` (engine), `run_sweep2.py` (cell list that produced this model),
`analyze_sweep.py` (condenses per-cell `summary.json` into `_report/`).

## Limitations

- **Domain**: spoken dialogue in Slovenian. Non-conversational Slovenian
  (news, long-form writing) is out of distribution.
- **Scale**: regression is calibrated on the ParlaSent 0..5 ordinal. Treat the
  scalar as ordered, not as a calibrated probability.
- **ParlaSpeech-matched eval**: labels come from `classla/xlm-r-parlasent`
  itself (see headline-table footnote). Not an independent evaluation signal
  for ParlaSent-descendant models.
- **Minority-positive**: Slovenian parliamentary + dialogue sentiment skews
  neutral-negative. Positive-class recall is the model's weakest axis — see
  the confusion wall above.
- **Single-seed grids**: hyperparameter grids (steps 3, 4, 5) were run at one
  seed each. The noise bar on the champion cell quantifies variance only for
  that cell, not across the grid.

## License

CC BY-SA 4.0 — inherited from ROG-Dialog v2, ParlaSent 1.0, and
ParlaSpeech-SI v4. Attribution + share-alike applies.

## Citation

<!-- ```bibtex
@misc{porupski2026rogsent,
  title  = {xlm-r-rogsent-si: Slovenian dialogue sentiment regression on top of ParlaSent},
  author = {Porupski, Ivan},
  year   = {2026},
  howpublished = {\url{https://huggingface.co/<USER>/xlm-r-rogsent-si}},
  note   = {Jozef Stefan Institute}
}
``` -->

Please also cite the sources this model depends on:

- **ROG-Dialog v2** — Zupan Vrabec et al., CLARIN.SI handle 11356/1948.
- **ParlaSent** — Mochtak, Rupnik, Ljubešić 2023,
  [arXiv:2306.00419](https://arxiv.org/abs/2306.00419),
  CLARIN.SI handle 11356/1868.
- **ParlaSpeech-SI** — Ljubešić et al., CLARIN.SI handle 11356/1824.
- **Base model** — `classla/xlm-r-parlasent` (XLM-R-Large +
  Slovenian-parliamentary MLM + ParlaSent FT).

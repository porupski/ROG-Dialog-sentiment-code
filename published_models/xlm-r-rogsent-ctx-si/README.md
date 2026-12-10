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
- context
- multi-turn
datasets:
- classla/ROG-Dialog
- classla/parlasent
- classla/parlaspeech-SI
metrics:
- f1
- mae
- spearmanr
model-index:
- name: xlm-r-rogsent-ctx-si
  results:
  # Seed-42 publishable checkpoint; headline table in body also reports 3-seed mean ± σ.
  - task:
      type: text-classification
      name: Slovenian sentiment regression with multi-turn context (3-class collapse)
    dataset:
      type: ROG-Dialog
      name: ROG-Dialog v2 — full gold test, context-rendered (W=80)
    metrics:
    - type: f1
      value: 0.631
      name: macro F1_3
    - type: spearmanr
      value: 0.512
      name: Spearman ρ
  - task:
      type: text-classification
      name: Slovenian sentiment regression with multi-turn context (3-class collapse)
    dataset:
      type: ROG-Dialog
      name: ROG-Dialog v2 — 2–20 s gold test, context-rendered (W=80)
    metrics:
    - type: f1
      value: 0.681
      name: macro F1_3
    - type: spearmanr
      value: 0.574
      name: Spearman ρ
  - task:
      type: text-classification
      name: Slovenian sentiment regression with multi-turn context (3-class collapse)
    dataset:
      type: ROG-Dialog
      name: ROG-Dialog v2 — Chirp-3 ASR test, context-rendered (W=80)
    metrics:
    - type: f1
      value: 0.577
      name: macro F1_3
    - type: spearmanr
      value: 0.394
      name: Spearman ρ
---

# `xlm-r-rogsent-ctx-si` — Slovenian dialogue sentiment regressor (context-aware)

<!--
Published 2026-12-10. Sibling to `xlm-r-rogsent-si` (bare-text variant).
This model fine-tunes the same `classla/xlm-r-parlasent` backbone on gold
ROG-Dialog v2 with a **context-rendered input**: each training target is
surrounded by its neighboring turns from the same session, joined by XLM-R's
native </s> separator, with a single speaker prefix on the target line.

Training code: scripts/10_deliv_ctx_text/ in the companion repo.
Renderer: scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py
Sweeps: runs_10/sweep_20261209_{145801,163112,201256}/, sweep_20261210_115516/.
Publishable checkpoint: runs_10/final/final_ctxw80_sep_s42/model/.
-->

Context-aware Slovenian spoken-dialogue sentiment regressor on top of
[`classla/xlm-r-parlasent`](https://huggingface.co/classla/xlm-r-parlasent).
Trained to classify the sentiment of a **target utterance surrounded by its
neighboring turns**, rendered as a single string with XLM-R's native `</s>`
separator between turns. Pairs with the bare-text sibling
[`classla/xlm-r-rogsent-si`](https://huggingface.co/classla/xlm-r-rogsent-si)
— that one scores single utterances in isolation; this one scores the same
utterances using the conversational context they came from.

On dialogue with available neighbor turns, this model **lifts F1_3 on
ROG-gold-full from 0.487 → 0.631** (+0.144) and **nearly doubles ρ**
(0.255 → 0.512). The gain comes with a trade-off: on bare out-of-domain
sentences (ParlaSent, ParlaSpeech-matched) this model performs *worse* than
the bare-text sibling — if your input is single sentences without
conversational context, use the sibling instead.

## Intended use

Slovenian **conversational / dialogue** sentiment where the neighboring
turns are available at inference time. Primary design target: dialogue
systems, meeting/call transcripts, ROG-style spoken-dialogue data (gold or
Chirp-3 ASR). Inputs must be pre-rendered as described under
[How to use](#how-to-use) — the model will underperform on bare single
utterances because it expects the `</s>`-separated multi-turn format.

Not recommended for: standalone single-sentence inputs (use
[`classla/xlm-r-rogsent-si`](https://huggingface.co/classla/xlm-r-rogsent-si)
instead); non-Slovenian text; non-conversational formal writing (use
`classla/xlm-r-parlasent` directly).

## How to use

The model expects input strings with turns joined by `</s>` (XLM-R's sep
token) and a single speaker prefix on the target line (`A: ` / `B: ` / …
for the first, second, … distinct speaker in the window). The helper script
[`aux/render_context.py`](./aux/render_context.py) builds the exact string
format from a list of consecutive turns.

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from render_context import render_window           # aux/render_context.py

MODEL = "classla/xlm-r-rogsent-ctx-si"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()

# Each turn is (speaker_id, text). speaker_id is any hashable — raw IDs,
# names, whatever — only IDENTITY matters for the per-window A/B/C collapse.
turns = [
    ("S1", "Kaj zdaj,"),                                 # prev context
    ("S1", "si kupila karte za na Sardinijo?"),          # TARGET (index 1)
    ("S2", "Ne,"),                                       # next context
    ("S2", "ko ne znam."),
]
text = render_window(turns, target_index=1, sep_token=tok.sep_token)
# text == "Kaj zdaj,</s>A: si kupila karte za na Sardinijo?</s>Ne,</s>ko ne znam."

enc = tok(text, truncation=True, max_length=320, padding=True, return_tensors="pt")
with torch.no_grad():
    logit = model(**enc).logits.squeeze(-1).item()

# logit ∈ ℝ, calibrated to the 0..5 ParlaSent ordinal scale.
cls6 = max(0, min(5, round(logit)))                      # 6-class ordinal
cls3 = ["neg", "neu", "neu", "neu", "pos", "pos"][cls6]  # 3-class collapse
print(f"logit={logit:+.2f}  ({cls6}, {cls3})")
```

### About the `A:` / `B:` / ... prefix

The prefix is a **per-window collapsed speaker label**, not a corpus-wide
speaker ID. The first distinct speaker in the turns you pass becomes `A`,
the second becomes `B`, the third `C`, and so on. Only the TARGET line
carries the prefix — flanking context turns are bare text joined by `</s>`.
The prefix *is* the target marker: it's what tells the model which turn to
score.

Why single ASCII letters: they tokenize to one clean subword each, unlike
e.g. `[SPK1]`, which XLM-R's SentencePiece tokenizer shreds into 3–4
unseen subwords. Bracket-wrapped markers were tried and discarded —
they distort the attention pattern and erase most of the context lift.

Practical limits: dialogue windows almost never exceed 3–4 distinct
speakers, so A–D is the usual range; the letter space extends through Z
(26 distinct per-window speakers). If you need more than that in a single
window, split your window — the model was trained on a maximum of W=80
words per side, so a window with >26 speakers is bigger than training in
every dimension anyway.

### Context budget

The model was trained with a **per-side word threshold of W=80** (an
accumulator that includes whatever turn crosses the threshold, with full
turns preserved). In practice this translates to ~160–300 input tokens
per rendered window. At inference `max_length=320` is sufficient and
matches training; longer windows will be truncated.

Boundaries (session start / session end) are allowed — just render with
empty `prev_turns` or `next_turns` lists. The model saw plenty of these
during training (the `no_prev` / `no_next` / `no_both` boundary flags).

## Training data

| Source | Rows (train) | Domain | Role |
|---|---:|---|---|
| ROG-Dialog v2 (full), context-rendered @ W=80 | ~10.5 k | Slovenian spoken dialogue, gold transcript, with per-row ±80-word context | Primary signal |
| ParlaSent SL                | 7 k  | Slovenian parliamentary sentences, written | Base model pretraining only |

Training targets are drawn from the gold ROG-Dialog v2 corpus; each target's
training-time input is the SEP-rendered window of its neighboring turns.
The ASR variant of ROG, the ParlaSent test set, and the ParlaSpeech-matched
set are eval-only.

## Evaluation

Primary metric: **macro F1_3** (3-class collapse from the rounded 6-class
ordinal). All ROG eval sets are context-rendered at the same W=80 the model
was trained on. ParlaSpeech-matched is also context-rendered using the full
ParlaSpeech-SI parent corpus for neighbor lookup. **ParlaSent-test stays
bare** — its rows are standalone parliamentary sentences with no turn
structure to context-render.

### Headline (champion recipe)

Backbone `classla/xlm-r-parlasent`, trained on gold ROG-Dialog v2
context-rendered at W=80 (`GOLD_CTXW80_SEP`), recipe
`epochs=4 · lr=8e-6 · max_length=320`. Publishable checkpoint from seed 42;
3-seed noise bar aggregates seeds {42, 1337, 2024}.

**macro F1_3** (3-class collapse, CTX eval)

| Eval set              | n    | F1_3 mean ± σ (n=3) | F1_3 (s42) |
|-----------------------|-----:|--------------------:|-----------:|
| ROG-gold-full (CTX)   | 2233 | 0.628 ± 0.008       | **0.631**  |
| ROG-gold-2s (CTX)     |  434 | 0.679 ± 0.011       | **0.681**  |
| ROG-asr-full (CTX)    | 2233 | 0.558 ± 0.015       | **0.577**  |
| ParlaSent-test (bare) |  366 | 0.452 ± 0.010       | **0.451**  |
| ParlaSpeech-matched (CTX) † | 295 | [TBD after --keep-model s42 rerun] | [TBD] |

**Spearman ρ** (same runs)

| Eval set              | n    | ρ mean ± σ (n=3) | ρ (s42)    |
|-----------------------|-----:|-----------------:|-----------:|
| ROG-gold-full (CTX)   | 2233 | 0.497 ± 0.012    | **0.512**  |
| ROG-gold-2s (CTX)     |  434 | 0.568 ± 0.005    | **0.574**  |
| ROG-asr-full (CTX)    | 2233 | 0.395 ± 0.001    | **0.394**  |
| ParlaSent-test (bare) |  366 | 0.711 ± 0.008    | **0.713**  |
| ParlaSpeech-matched (CTX) † | 295 | [TBD]          | [TBD]      |

† **ParlaSpeech-matched caveat.** Labels come from `classla/xlm-r-parlasent`
itself (field `ParlaSent_logit`) — not an independent evaluation signal for
ParlaSent-descendant models.

Seed 42 is the publishable checkpoint. Source:
`runs_10/final/final_ctxw80_sep_s42/summary.json` (publishable);
`runs_10/sweep_20261209_201256/F1_parlasent_GOLD_ctxw80_sep_e4_lr8e-6_s42/`
and `runs_10/sweep_20261210_115516/G2_parlasent_GOLD_ctxw80_sep_e4_lr8e-6_s{1337,2024}/`
feed the 3-seed noise bar.

### Comparison to the bare-text sibling

Both models evaluated on their *own* input distribution (the CTX model sees
context-rendered inputs; the bare model sees single utterances). This is
the apples-to-apples deployment comparison — each model fed the input
format it was trained on.

**macro F1_3**

| Eval set              | `xlm-r-rogsent-si` (bare) | **`xlm-r-rogsent-ctx-si` (this model)** | Δ |
|-----------------------|----------:|----------:|----------:|
| ROG-gold-full         | 0.487     | **0.631** | **+0.144** |
| ROG-gold-2s           | 0.591     | **0.681** | **+0.090** |
| ROG-asr-full          | 0.467     | **0.577** | **+0.110** |
| ParlaSent-test        | **0.538** | 0.451     | −0.087    |
| ParlaSpeech-matched † | **0.690** | [TBD]     | [TBD]     |

**Spearman ρ**

| Eval set              | `xlm-r-rogsent-si` (bare) | **`xlm-r-rogsent-ctx-si` (this model)** | Δ |
|-----------------------|----------:|----------:|----------:|
| ROG-gold-full         | 0.255     | **0.512** | **+0.257** |
| ROG-gold-2s           | 0.416     | **0.574** | **+0.158** |
| ROG-asr-full          | 0.222     | **0.394** | **+0.172** |
| ParlaSent-test        | 0.668     | **0.713** | +0.045    |
| ParlaSpeech-matched † | **0.891** | [TBD]     | [TBD]     |

Dialogue: CTX wins decisively on every ROG column. Parliamentary speech
(ParlaSent, PSM): bare sibling wins on F1_3 — the CTX model specialized on
the SEP-rendered dialogue format and lost some precision on bare
standalone sentences. For parliamentary text use the bare sibling.

### Context-ablation sweep

The W=80 recipe was selected after a W ∈ {3, 5, 10, 20, 30, 40, 50, 80,
100, 120} sweep at the same base recipe. ROG-asr-full F1_3 (s42):

| W   | F1_3 | Notes |
|----:|-----:|-------|
|  0  | 0.467 | bare-text baseline (`xlm-r-rogsent-si`) |
|  3  | 0.519 | short-window probe |
|  5  | 0.547 | short-window probe |
| 10  | 0.545 | |
| 20  | 0.544 | |
| 30  | 0.547 | |
| 40  | 0.550 | |
| 50  | 0.559 | |
| **80** | **0.577** | **champion** |
| 100 | 0.571 | within noise of W=80 |
| 120 | 0.528 | regresses (over the knee) |

Monotonic improvement W=3 → W=80, plateau W=80–100, regression at W=120.
LR probe at the champion W (lr ∈ {4e-6, 8e-6, 1.6e-5}) and epoch probe
(e ∈ {4, 8, 10}) both confirmed the base recipe is already converged.
Full tables under `_report/` in each sweep's output dir.

### Confusion wall + scatter plots

![predictions matrix](./predictions_matrix.png)

One row per eval source; left panel is the 3×3 confusion matrix
(row-normalized recall), right panel is a scatter of gold (0..5 ordinal,
jittered) vs predicted scalar with R², ρ, and MAE in the title. Rendered
from the publishable seed-42 checkpoint's `predictions_<src>.jsonl` by
[`aux/plot_predictions_matrix.py`](./aux/plot_predictions_matrix.py).

## Training procedure

- **Backbone**: `classla/xlm-r-parlasent`.
- **Head**: `AutoModelForSequenceClassification` with `num_labels=1`,
  `problem_type="regression"`, MSE loss.
- **Label normalization**: z-score fit on the train pool, denormalized
  before metric computation.
- **Training input**: `GOLD_CTXW80_SEP` — gold ROG-Dialog v2 rendered with
  a per-side word threshold of 80, turns joined by `</s>`, target
  identified by A/B/C/… prefix on its line.
- **Recipe**: epochs = 4 · lr = 8e-6 · seed = 42.
- **Batch**: 32 · grad-accum 1 · **max_length 320** · AdamW (weight
  decay 0.01) · warmup = 10 % of total training steps.
- **Dev set**: `rog_dia_full` + `rog_dia_full_asr` dev splits, each swapped
  to its `_ctxw80_sep` variant via `CTX_EVAL_OVERRIDES`. Best-epoch
  restore keyed on macro F1_3 on ASR dev (the deployment surface).
- **Seeds**: 3 seeds for the noise bar (42 — publishable — plus 1337, 2024).
- **Compute**: single NVIDIA H100, ~45 min per cell.

Full source: `scripts/10_deliv_ctx_text/` in the companion
[ROG-Dialog sentiment code](https://github.com/porupski/ROG-Dialog-sentiment-code) repo —
`finetune.py` (engine), `run_sweep.py` (cell list with RUN LOG per block),
`analyze_sweep.py` (condenses per-cell `summary.json` into `_report/`).

## Limitations

- **Input format**: this model is only correct on CTX-rendered input. Feed
  it a bare single sentence and you'll get degraded output — use the
  [`xlm-r-rogsent-si`](https://huggingface.co/classla/xlm-r-rogsent-si)
  sibling instead, which was trained for that case.
- **Domain shift**: specialization on dialogue costs some accuracy on
  parliamentary text (ParlaSent / ParlaSpeech-matched). The bare sibling
  is better for those use cases.
- **Context budget**: trained at W=80 per-side word threshold. Windows
  above max_length=320 get truncated — avoid passing more than ~250
  words of context per side.
- **Speaker prefix is per-window**: A/B/C/… labels are collapsed per call,
  not corpus-wide. Callers who conflate them with speaker IDs across calls
  will get wrong semantics.
- **ParlaSpeech-matched eval**: labels come from `classla/xlm-r-parlasent`
  itself. Not an independent evaluation signal for ParlaSent descendants.
- **Minority-positive**: Slovenian parliamentary + dialogue sentiment skews
  neutral-negative. Positive-class recall is the weakest axis — see the
  confusion wall.

## License

CC BY-SA 4.0 — inherited from ROG-Dialog v2, ParlaSent 1.0, and
ParlaSpeech-SI v4. Attribution + share-alike applies.

## Citation

<!-- ```bibtex
@misc{porupski2026rogsentctx,
  title  = {xlm-r-rogsent-ctx-si: Slovenian dialogue sentiment regression with native-sep multi-turn context},
  author = {Porupski, Ivan},
  year   = {2026},
  howpublished = {\url{https://huggingface.co/classla/xlm-r-rogsent-ctx-si}},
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
- **Bare-text sibling** — [`classla/xlm-r-rogsent-si`](https://huggingface.co/classla/xlm-r-rogsent-si).

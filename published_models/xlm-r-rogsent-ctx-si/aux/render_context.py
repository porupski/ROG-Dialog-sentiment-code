#!/usr/bin/env python3
"""Build the exact input string `xlm-r-rogsent-ctx-si` expects at inference time.

The model was fine-tuned on turns joined by XLM-R's native sep token (</s>),
with a single ASCII speaker prefix on the TARGET line only (A: / B: / ...)
that identifies which turn to score. Flanking turns are bare — the prefix is
the target marker. Speakers are collapsed PER-WINDOW: the first distinct
speaker you pass becomes A, the next becomes B, and so on — these are NOT
corpus-wide speaker IDs.

The shipped checkpoint is CAUSAL: training input is prev turns + target,
with NO next-side context. At deployment the model can only ever see what
has already been said. If you have future turns, do not pass them — use
`render_window_prev` for a safe no-future API, or `render_window` with
`target_index=len(turns)-1` for the same effect.

Minimal self-contained usage (prev-only — safest, matches training):

    from render_context import render_window_prev

    prev_turns = [
        ("ROG-dialog-0007", "Kaj zdaj,"),
    ]
    target = ("ROG-dialog-0007", "si kupila karte za na Sardinijo?")
    text = render_window_prev(prev_turns, target, sep_token="</s>")
    # -> "Kaj zdaj,</s>A: si kupila karte za na Sardinijo?"

Lower-level usage with explicit `target_index`:

    from render_context import render_window

    turns = [
        ("ROG-dialog-0007", "Kaj zdaj,"),                           # prev
        ("ROG-dialog-0007", "si kupila karte za na Sardinijo?"),    # TARGET
    ]
    text = render_window(turns, target_index=1, sep_token="</s>")
    # -> "Kaj zdaj,</s>A: si kupila karte za na Sardinijo?"

And then feed `text` into the model:

    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    MODEL = "classla/xlm-r-rogsent-ctx-si"
    tok   = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    enc = tok(text, truncation=True, max_length=320,
              padding=True, return_tensors="pt")
    import torch
    with torch.no_grad():
        logit = model(**enc).logits.squeeze(-1).item()
    # logit ∈ ℝ, on the 0..5 ParlaSent ordinal scale.

Also provides `build_turns_from_window(prev_turns, target, next_turns)` for
when you already have the three slices separated — common in dialogue
systems where you track rolling history + the current utterance.
"""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple

Turn = Tuple[str, str]   # (speaker_id, text)

# A..Z per-window collapsed-speaker prefix. The nth distinct speaker in the
# window (chronological order, first-occurrence) becomes SPK_LETTERS[n-1].
# Dialogue windows practically never exceed ~3-4 distinct speakers, so A-D
# covers real usage with room to spare. Hitting 26 raises IndexError — if
# you actually have >26 distinct speakers in one window, your window is
# bigger than what the model was trained on anyway.
SPK_LETTERS = [chr(ord("A") + i) for i in range(26)]


def _collapse_speakers(turns: Sequence[Turn]) -> list[str]:
    """Map raw speaker IDs to per-window A/B/C/..., preserving chronological
    first-occurrence order. Returns one collapsed letter per input turn."""
    seen: dict[str, str] = {}
    out: list[str] = []
    for spk, _ in turns:
        if spk not in seen:
            seen[spk] = SPK_LETTERS[len(seen)]   # A, B, C, ...
        out.append(seen[spk])
    return out


def render_window(
    turns: Sequence[Turn],
    target_index: int,
    sep_token: str = "</s>",
) -> str:
    """Render a multi-turn window as the string the model was trained on.

    turns:         sequence of (speaker_id, text) in chronological order.
                   speaker_id can be any hashable (raw ID, name, etc.) —
                   only speaker IDENTITY matters for the collapse.
    target_index:  index into `turns` of the utterance you want scored.
    sep_token:     the tokenizer's sep token string. For XLM-R this is "</s>"
                   (the default); for a BERT-family base model it would be
                   "[SEP]". If in doubt, read it from your tokenizer:
                       AutoTokenizer.from_pretrained(MODEL).sep_token

    Returns the exact string the model expects. Only the target line carries
    a SPK prefix — flanking context turns are bare.
    """
    if not turns:
        raise ValueError("render_window: `turns` is empty")
    if not (0 <= target_index < len(turns)):
        raise IndexError(f"target_index {target_index} out of range for {len(turns)} turns")

    collapsed = _collapse_speakers(turns)
    target_letter = collapsed[target_index]

    pieces: list[str] = []
    for i, (_, text) in enumerate(turns):
        if i == target_index:
            pieces.append(f"{target_letter}: {text}")
        else:
            pieces.append(text)
    return sep_token.join(pieces)


def build_turns_from_window(
    prev_turns: Iterable[Turn],
    target: Turn,
    next_turns: Iterable[Turn],
) -> tuple[list[Turn], int]:
    """Convenience: assemble (turns, target_index) from the three slices.

    prev_turns:  chronologically ordered context BEFORE the target.
                 May be empty if the target is at the start of a session.
    target:      the (speaker_id, text) you want scored.
    next_turns:  chronologically ordered context AFTER the target.
                 May be empty if the target is at the end of a session.

    NOTE: the shipped CTX checkpoint was trained prev-only (causal). Passing
    a non-empty `next_turns` gives the model input it never saw in training
    AND, more importantly, uses information not available at real deployment
    time. Prefer `render_window_prev` (next-side-free API) unless you are
    deliberately doing post-hoc / archive analysis of a completed transcript.
    """
    prev_list = list(prev_turns)
    next_list = list(next_turns)
    turns = prev_list + [target] + next_list
    return turns, len(prev_list)


def render_window_prev(
    prev_turns: Sequence[Turn],
    target: Turn,
    sep_token: str = "</s>",
) -> str:
    """Prev-only render: the string the shipped CTX checkpoint was trained on.

    Causal by construction — there is no way to accidentally leak future
    turns through this function. Use this in dialogue systems, streaming
    transcription, meeting assistants, or any setting where "the next turn"
    is not yet known at scoring time.

    prev_turns:  chronologically ordered context BEFORE the target. May be
                 empty if the target is at the start of a session; the
                 model saw plenty of session-boundary targets in training
                 (the `no_prev` / `no_both` boundary flags).
    target:      the (speaker_id, text) you want scored.
    sep_token:   the tokenizer's sep token string. For XLM-R this is "</s>"
                 (the default). Read from your tokenizer when in doubt:
                     AutoTokenizer.from_pretrained(MODEL).sep_token

    Returns the exact string the model expects: prev turns bare, target
    carrying the collapsed A:/B:/... prefix, joined by `sep_token`. No
    trailing separator, no next-side content.
    """
    prev_list = list(prev_turns)
    turns = prev_list + [target]
    return render_window(turns, target_index=len(prev_list), sep_token=sep_token)


# A tiny CLI for quick spot-checks.
if __name__ == "__main__":
    import argparse, json, sys
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="JSON file with {'turns': [[spk,text],...], 'target_index': i}")
    ap.add_argument("--sep-token", default="</s>")
    args = ap.parse_args()
    if not args.json:
        print("Example:")
        example = [
            ["ROG-dialog-0007", "Kaj zdaj,"],
            ["ROG-dialog-0007", "si kupila karte za na Sardinijo?"],
            ["ROG-dialog-0011", "Ne,"],
            ["ROG-dialog-0011", "ko ne znam."],
        ]
        print(render_window(example, target_index=1, sep_token=args.sep_token))
        sys.exit(0)
    with open(args.json) as f:
        payload = json.load(f)
    text = render_window(payload["turns"], payload["target_index"],
                         sep_token=args.sep_token)
    print(text)

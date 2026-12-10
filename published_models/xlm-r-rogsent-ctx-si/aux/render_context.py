#!/usr/bin/env python3
"""Build the exact input string `xlm-r-rogsent-ctx-si` expects at inference time.

The model was fine-tuned on turns joined by XLM-R's native sep token (</s>),
with a single ASCII speaker prefix on the TARGET line only (A: / B: / ...)
that identifies which turn to score. Flanking turns are bare — the prefix is
the target marker. Speakers are collapsed PER-WINDOW: the first distinct
speaker you pass becomes A, the next becomes B, and so on — these are NOT
corpus-wide speaker IDs.

Minimal self-contained usage:

    from render_context import render_window

    turns = [
        ("ROG-dialog-0007", "Kaj zdaj,"),                           # prev
        ("ROG-dialog-0007", "si kupila karte za na Sardinijo?"),    # TARGET
        ("ROG-dialog-0011", "Ne,"),                                 # next
        ("ROG-dialog-0011", "ko ne znam."),                         # next
    ]
    text = render_window(turns, target_index=1, sep_token="</s>")
    # -> "Kaj zdaj,</s>A: si kupila karte za na Sardinijo?</s>Ne,</s>ko ne znam."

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
    """
    prev_list = list(prev_turns)
    next_list = list(next_turns)
    turns = prev_list + [target] + next_list
    return turns, len(prev_list)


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

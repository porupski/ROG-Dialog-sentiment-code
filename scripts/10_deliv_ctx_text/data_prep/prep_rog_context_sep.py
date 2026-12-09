#!/usr/bin/env python3
"""Render context-windowed ROG training data using XLM-R's native </s> separator.

Sibling of scripts/8_deliv_finetune_text/data_prep/prep_rog_context.py. SAME
window-construction code (imported from 03_run_openrouter_text_context.py) but a
DIFFERENT render pass:

  - Turns are joined by the tokenizer's actual sep_token string (e.g. "</s>" for
    classla/xlm-r-parlasent). No "[SPK*]" / "[TARGET]" / "[NONE]" markers.
  - The target is identified by a single ASCII speaker prefix ("A: " / "B: " /
    ...) in front of its line. Flanking context turns are bare — the prefix is
    the only thing that marks which turn to score.
  - Collapsed speaker map SPK1 -> A, SPK2 -> B, SPK3 -> C, ...

Rendered window example (target is the second speaker in its file):

    prev utterance one</s>prev utterance two</s>B: target text</s>next utterance

Output path: data/rog_dialog_v2_instance_ctxw{W}_sep.jsonl

Rationale: the original [SPK1]/[TARGET] string markers were split by XLM-R's
SentencePiece tokenizer into 3-4 unseen subword IDs per marker, which the
regression head has to learn around at 1.2k gold rows. Using the tokenizer's
native sep_token lets the model use the turn-boundary signal it was pre-trained
to attend to. W>0 cells currently lose F1_3 vs W=0 but LIFT Spearman on
ParlaSent — the signal is reaching the model, the decision boundary is being
distorted by the junk tokens. If this ablation works, F1_3 should stop dropping
and the Spearman lift should survive.

Usage:
  # Gold ROG (default). Output: data/rog_dialog_v2_instance_ctxw{W}_sep.jsonl
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 10
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 20
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 30

  # ASR ROG. Output: data/rog_dialog_v2_instance_ASR_ctxw{W}_sep.jsonl
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 10 --corpus asr
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 20 --corpus asr
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_sep.py --W 30 --corpus asr
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent  # scripts/10_deliv_ctx_text/data_prep -> repo root
DEFAULT_CORPUS = ROOT / "data" / "rog_dialog_v2_instance.jsonl"
# Known ROG-schema corpora the renderer can run against. --corpus overrides.
KNOWN_CORPORA = {
    "gold": ROOT / "data" / "rog_dialog_v2_instance.jsonl",
    "asr":  ROOT / "data" / "rog_dialog_v2_instance_ASR.jsonl",
}

# A..Z — covers more distinct speakers than any real ROG window needs.
SPK_PREFIX = [chr(ord("A") + i) for i in range(26)]


def _load_ctx_module():
    """Import 03_run_openrouter_text_context as a module despite its leading digit."""
    src = ROOT / "scripts" / "2_probe_text" / "03_run_openrouter_text_context.py"
    if not src.exists():
        raise SystemExit(
            f"context helpers missing at {src} — this script depends on the OR "
            f"context runner's build_window/CorpusIndex."
        )
    spec = importlib.util.spec_from_file_location("ctx_runner", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collapsed_to_letter(coll_spk):
    """'SPK1' -> 'A', 'SPK2' -> 'B', ... fail loudly on anything else."""
    if not coll_spk.startswith("SPK"):
        raise ValueError(f"unexpected collapsed speaker: {coll_spk!r}")
    i = int(coll_spk[3:]) - 1
    if not (0 <= i < len(SPK_PREFIX)):
        raise ValueError(f"collapsed speaker index out of range: {coll_spk}")
    return SPK_PREFIX[i]


def render_window_sep(win, sep_token):
    """Join turns with sep_token. Only the target line carries a 'A: '/'B: '/... prefix.

    Boundaries: empty side renders as the empty string (no [NONE] placeholder);
    the sep_token between target and the empty side is omitted so we never emit
    a dangling separator.
    """
    prev_texts = [it["text"] for it in win["prev_items"]]
    next_texts = [it["text"] for it in win["next_items"]]
    target_letter = _collapsed_to_letter(win["target_collapsed_speaker"])
    target_line = f"{target_letter}: {win['target_text']}"

    pieces = prev_texts + [target_line] + next_texts
    return sep_token.join(pieces)


def _load_tokenizer(backbone):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(backbone, use_fast=True)
    except Exception as e:
        print(f"  [warn] fast tokenizer load failed ({e!r}); retrying with use_fast=False")
        return AutoTokenizer.from_pretrained(backbone, use_fast=False)


def _sanity_check_sep(tok, rendered, sep_token, max_samples_printed=3):
    """Tokenize a rendered string and check sep_token_id count matches the
    number of sep_token occurrences in the raw string. Returns (ok, n_sep_in_str, n_sep_ids)."""
    enc = tok(rendered, add_special_tokens=True)
    ids = enc["input_ids"]
    n_sep_ids = sum(1 for i in ids if i == tok.sep_token_id)
    n_sep_str = rendered.count(sep_token)
    # Expect n_sep_ids == n_sep_str + (1 for trailing </s> that HF adds)
    # Some tokenizers (RoBERTa-family) also add a leading <s>, not a sep.
    expected_min = n_sep_str + 1
    ok = n_sep_ids >= expected_min and n_sep_ids <= expected_min + 1
    return ok, n_sep_str, n_sep_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--W", type=int, required=True,
                    help="per-side word threshold (10, 20, 30, ...). "
                         "W=0 reproduces the ±1-utterance window.")
    ap.add_argument("--corpus", default="gold",
                    help="Source corpus: 'gold' (default, rog_dialog_v2_instance.jsonl), "
                         "'asr' (rog_dialog_v2_instance_ASR.jsonl), or an explicit JSONL path. "
                         "Must share the ROG v2 schema (instance_id/file_id/speaker/start_t/end_t/text).")
    ap.add_argument("--backbone", default="classla/xlm-r-parlasent",
                    help="HF slug — used only to read the real sep_token string so "
                         "the renderer never hard-codes '</s>'.")
    ap.add_argument("--out", default=None,
                    help="Override output JSONL path. Default is derived from the input "
                         "corpus filename: <stem>_ctxw{W}_sep.jsonl in the same dir.")
    ap.add_argument("--peek", type=int, default=2,
                    help="Print this many fully rendered + tokenized examples for inspection.")
    args = ap.parse_args()

    ctx = _load_ctx_module()

    corpus_path = KNOWN_CORPORA.get(args.corpus, Path(args.corpus))
    if not corpus_path.is_absolute():
        corpus_path = (ROOT / corpus_path).resolve()
    if not corpus_path.exists():
        raise SystemExit(f"missing corpus: {corpus_path}")

    tok = _load_tokenizer(args.backbone)
    sep_token = tok.sep_token
    sep_id = tok.sep_token_id
    if not sep_token or sep_id is None:
        raise SystemExit(
            f"backbone {args.backbone} tokenizer has no sep_token — this renderer "
            f"has no fallback. Use a different backbone or extend the renderer."
        )
    print(f"corpus        = {corpus_path}")
    print(f"backbone      = {args.backbone}")
    print(f"sep_token     = {sep_token!r}  (id={sep_id})")

    rows_in = []
    with open(corpus_path) as f:
        for line in f:
            r = json.loads(line)
            if (r.get("labels") or {}).get("sentiment") is None:
                continue
            rows_in.append(r)
    print(f"Loaded {len(rows_in)} rows with sentiment")

    corpus = ctx.CorpusIndex(rows_in)

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = corpus_path.parent / f"{corpus_path.stem}_ctxw{args.W}_sep.jsonl"

    n_hit_prev = n_hit_next = 0
    n_no_prev = n_no_next = 0
    n_sanity_fail = 0
    peek_printed = 0
    out_rows = []
    for r in rows_in:
        win = ctx.build_window(r, corpus, args.W)
        rendered = render_window_sep(win, sep_token)
        if win["prev_hit_threshold"]:
            n_hit_prev += 1
        if win["next_hit_threshold"]:
            n_hit_next += 1
        if win["boundary_flag"] in ("no_prev", "no_both"):
            n_no_prev += 1
        if win["boundary_flag"] in ("no_next", "no_both"):
            n_no_next += 1

        if peek_printed < args.peek:
            ok, n_sep_str, n_sep_ids = _sanity_check_sep(tok, rendered, sep_token)
            print(f"\n--- peek #{peek_printed + 1} (instance_id={r['instance_id']}, "
                  f"boundary={win['boundary_flag']}) ---")
            print(f"  prev_items={win['n_prev_items']}  next_items={win['n_next_items']}  "
                  f"prev_wc={win['prev_word_count']}  next_wc={win['next_word_count']}")
            print(f"  rendered:\n    {rendered}")
            enc = tok(rendered, add_special_tokens=True)
            print(f"  n_input_ids={len(enc['input_ids'])}  "
                  f"n_sep in rendered str={n_sep_str}  "
                  f"n_sep_id in ids={n_sep_ids}  sanity_ok={ok}")
            peek_printed += 1
            if not ok:
                n_sanity_fail += 1

        out = dict(r)
        out["text_iso"] = r["text"]
        out["text"] = rendered
        out["context_words_target"] = args.W
        out["prev_word_count"] = win["prev_word_count"]
        out["next_word_count"] = win["next_word_count"]
        out["sep_token_used"] = sep_token
        out["render_mode"] = "sep_xlmr_targetprefix"
        out_rows.append(out)

    # Full-set sanity check: every 500th row's sep_id count must match
    # (n_prev_items + n_next_items + 1 context seps) + trailer, else complain.
    n_scanned = 0
    for i in range(0, len(out_rows), 500):
        rendered = out_rows[i]["text"]
        ok, n_sep_str, n_sep_ids = _sanity_check_sep(tok, rendered, sep_token)
        n_scanned += 1
        if not ok:
            n_sanity_fail += 1
            print(f"  [sanity FAIL] row {i}: n_sep in str={n_sep_str}, n_sep_id in ids={n_sep_ids}")
    print(f"\nSanity-scan: {n_scanned} rows checked, {n_sanity_fail} failures.")
    if n_sanity_fail > 0:
        print(f"WARNING: tokenizer did not recognize {sep_token!r} as sep_token_id in some rows. "
              f"The renderer's output will NOT provide the intended turn-boundary signal. "
              f"Investigate before training on this JSONL.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(out_rows)
    try:
        rel = out_path.relative_to(ROOT)
    except ValueError:
        rel = out_path
    print(f"\nwrote {rel}  n={n}")
    print(f"  prev≥W: {n_hit_prev} ({100*n_hit_prev/n:.1f}%) · "
          f"next≥W: {n_hit_next} ({100*n_hit_next/n:.1f}%)")
    print(f"  no prev: {n_no_prev} ({100*n_no_prev/n:.1f}%) · "
          f"no next: {n_no_next} ({100*n_no_next/n:.1f}%)")


if __name__ == "__main__":
    main()

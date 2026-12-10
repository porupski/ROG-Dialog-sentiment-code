#!/usr/bin/env python3
"""Render PREV-ONLY (causal) context-windowed ROG training data using XLM-R's
native </s> separator.

Sibling of prep_rog_context_sep.py — SAME window-construction code (imported
from 03_run_openrouter_text_context.py) but the renderer DISCARDS the next
side. Only prev turns + target are joined; nothing after the target leaks in.

Rationale (2026-12-10): the symmetric renderer includes the turns AFTER the
target, which is unavailable at deployment time (a dialogue agent / meeting
assistant can only see what has already been said). The symmetric numbers
are an informative CEILING for post-hoc transcript analysis but not a
deployable deliverable. Prev-only is what the shipped CTX model trains on.

Rendered window example (target is the second speaker in its file):

    prev utterance one</s>prev utterance two</s>B: target text

No trailing </s>, no next utterances. Target still carries the A:/B:/...
per-window collapsed-speaker prefix so the regression head knows which turn
to score.

Output path: data/rog_dialog_v2_instance_ctxw{W}_prev_sep.jsonl
Output path (asr): data/rog_dialog_v2_instance_ASR_ctxw{W}_prev_sep.jsonl

Usage:
  # Gold ROG (default).
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W 10
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W 80

  # ASR ROG.
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W 10 --corpus asr
  python3 scripts/10_deliv_ctx_text/data_prep/prep_rog_context_prev_sep.py --W 80 --corpus asr
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent  # scripts/10_deliv_ctx_text/data_prep -> repo root
DEFAULT_CORPUS = ROOT / "data" / "rog_dialog_v2_instance.jsonl"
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


def render_window_prev_sep(win, sep_token):
    """Join prev turns + target with sep_token. No next side rendered — the
    output ends at the target line. Target carries 'A: '/'B: '/... prefix.

    Boundary: a target at session start renders as just 'A: <target>' (no
    prev turns, no leading separator).
    """
    prev_texts = [it["text"] for it in win["prev_items"]]
    target_letter = _collapsed_to_letter(win["target_collapsed_speaker"])
    target_line = f"{target_letter}: {win['target_text']}"
    pieces = prev_texts + [target_line]
    return sep_token.join(pieces)


def _load_tokenizer(backbone):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(backbone, use_fast=True)
    except Exception as e:
        print(f"  [warn] fast tokenizer load failed ({e!r}); retrying with use_fast=False")
        return AutoTokenizer.from_pretrained(backbone, use_fast=False)


def _sanity_check_sep(tok, rendered, sep_token):
    """Confirm sep_token_id count matches the number of sep_token occurrences
    in the rendered string (allowing for HF's trailing special-token sep)."""
    enc = tok(rendered, add_special_tokens=True)
    ids = enc["input_ids"]
    n_sep_ids = sum(1 for i in ids if i == tok.sep_token_id)
    n_sep_str = rendered.count(sep_token)
    expected_min = n_sep_str + 1
    ok = n_sep_ids >= expected_min and n_sep_ids <= expected_min + 1
    return ok, n_sep_str, n_sep_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--W", type=int, required=True,
                    help="per-side word threshold (prev side only). 10, 20, 30, …")
    ap.add_argument("--corpus", default="gold",
                    help="Source corpus: 'gold' (default, rog_dialog_v2_instance.jsonl), "
                         "'asr' (rog_dialog_v2_instance_ASR.jsonl), or an explicit JSONL path.")
    ap.add_argument("--backbone", default="classla/xlm-r-parlasent",
                    help="HF slug — used only to read the real sep_token string.")
    ap.add_argument("--out", default=None,
                    help="Override output JSONL path. Default is derived from the input "
                         "corpus filename: <stem>_ctxw{W}_prev_sep.jsonl in the same dir.")
    ap.add_argument("--peek", type=int, default=2,
                    help="Print this many fully rendered + tokenized examples.")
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
            f"has no fallback."
        )
    print(f"corpus        = {corpus_path}")
    print(f"backbone      = {args.backbone}")
    print(f"sep_token     = {sep_token!r}  (id={sep_id})")
    print(f"render mode   = prev_sep_xlmr_targetprefix  (NO next-side, causal only)")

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
        out_path = corpus_path.parent / f"{corpus_path.stem}_ctxw{args.W}_prev_sep.jsonl"

    n_hit_prev = 0
    n_no_prev = 0
    n_sanity_fail = 0
    peek_printed = 0
    out_rows = []
    for r in rows_in:
        win = ctx.build_window(r, corpus, args.W)
        rendered = render_window_prev_sep(win, sep_token)
        if win["prev_hit_threshold"]:
            n_hit_prev += 1
        if win["boundary_flag"] in ("no_prev", "no_both"):
            n_no_prev += 1

        if peek_printed < args.peek:
            ok, n_sep_str, n_sep_ids = _sanity_check_sep(tok, rendered, sep_token)
            print(f"\n--- peek #{peek_printed + 1} (instance_id={r['instance_id']}, "
                  f"boundary={win['boundary_flag']}) ---")
            print(f"  prev_items={win['n_prev_items']}  prev_wc={win['prev_word_count']}")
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
        out["next_word_count"] = 0
        out["sep_token_used"] = sep_token
        out["render_mode"] = "prev_sep_xlmr_targetprefix"
        out_rows.append(out)

    # Full-set spot sanity check at every 500th row.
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
    print(f"  prev≥W: {n_hit_prev} ({100*n_hit_prev/n:.1f}%)")
    print(f"  no prev: {n_no_prev} ({100*n_no_prev/n:.1f}%)")


if __name__ == "__main__":
    main()

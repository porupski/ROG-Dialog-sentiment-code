#!/usr/bin/env python3
"""Render context-windowed ParlaSpeech-SI-matched-to-ROG using XLM-R's native
</s> separator — PSM sibling of prep_rog_context_sep.py.

The PSM subset JSONL (data/parlaspeech_v4_si_matched_to_rog.jsonl) is sparse
by design — only rows WPS/duration-matched to ROG. Context has to be pulled
from the DENSE parent corpus (data/parlaspeech_v4_si_utterance_instance_full.jsonl,
or the upstream unpacked JSONL at
/cache/ivanp/projects/slavic-speech-pipeline/data/unpacked/
ParlaSpeech-SI-v4/ParlaSpeech-SI.v4.0/ParlaSpeech-SI.v4.0.jsonl on remote).

For each PSM target row:
  - look it up in the parent by `id` (shared key across both files)
  - walk neighbors within the same session (speaker_info.Text_ID),
    ordered by audio_start, using the same per-side word accumulator as
    prep_rog_context_sep.py (imported from CorpusIndex)
  - render as `<prev>…</s>A: <target></s><next>…` using the tokenizer's
    actual sep_token (tok.sep_token, not hard-coded)

Output path: data/parlaspeech_v4_si_matched_to_rog_ctxw{W}_sep.jsonl.
Schema: preserves all PSM fields; replaces `text` with the rendered window
and copies the original utterance into `text_iso` for provenance. The
scripts/10_deliv_ctx_text/finetune.py reader (`_reader_parlaspeech_matched`)
reads `sentiment_logit` + `text`, so this schema drops straight into the
CTX_EVAL_OVERRIDES swap.

Usage (local, if the parent is present at data/…_full.jsonl):
  python3 scripts/10_deliv_ctx_text/data_prep/prep_psm_context_sep.py --W 30
  python3 scripts/10_deliv_ctx_text/data_prep/prep_psm_context_sep.py --W 80
  python3 scripts/10_deliv_ctx_text/data_prep/prep_psm_context_sep.py --W 100

Usage (remote, pointing at the unpacked parent):
  python3 scripts/10_deliv_ctx_text/data_prep/prep_psm_context_sep.py --W 30 \\
      --ps-full /cache/ivanp/projects/slavic-speech-pipeline/data/unpacked/\\
ParlaSpeech-SI-v4/ParlaSpeech-SI.v4.0/ParlaSpeech-SI.v4.0.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent  # scripts/10_deliv_ctx_text/data_prep -> repo root
DEFAULT_PSM        = ROOT / "data" / "parlaspeech_v4_si_matched_to_rog.jsonl"
DEFAULT_PS_FULL    = ROOT / "data" / "parlaspeech_v4_si_utterance_instance_full.jsonl"

SPK_PREFIX = [chr(ord("A") + i) for i in range(26)]


def _load_ctx_module():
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


def _ps_row_to_rog_schema(row):
    """Map a PS/PSM row onto the ROG v2 schema fields CorpusIndex expects.

    PS/PSM schemas share `id`, `audio_start`, `audio_end`, `text`.
    Session + speaker come from `speaker_info` (present in PS full; the PSM
    subset is thin — only full has speaker_info). We ONLY remap the full
    corpus with this function; PSM target rows are looked up by id in the
    remapped full corpus (which already has everything we need).
    """
    si = row.get("speaker_info") or {}
    sess = si.get("Text_ID")
    if not sess:
        # Fallback: derive from id — "<session>.seg<N>.<M>" -> "<session>"
        iid = row.get("id", "")
        sess = iid.rsplit(".seg", 1)[0] if ".seg" in iid else iid.rsplit(".u", 1)[0]
    return {
        "instance_id": row["id"],
        "file_id":     sess,
        "speaker":     si.get("Speaker_ID") or si.get("Speaker_name") or "UNKNOWN",
        "start_t":     float(row["audio_start"]),
        "end_t":       float(row["audio_end"]),
        "text":        row.get("text") or "",
    }


def _collapsed_to_letter(coll_spk):
    if not coll_spk.startswith("SPK"):
        raise ValueError(f"unexpected collapsed speaker: {coll_spk!r}")
    i = int(coll_spk[3:]) - 1
    if not (0 <= i < len(SPK_PREFIX)):
        raise ValueError(f"collapsed speaker index out of range: {coll_spk}")
    return SPK_PREFIX[i]


def render_window_sep(win, sep_token):
    """Same renderer as prep_rog_context_sep.py.render_window_sep — kept local
    so this script has no dependency on that one."""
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--W", type=int, required=True,
                    help="per-side word threshold (10, 20, 30, ...). "
                         "W=0 reproduces the ±1-utterance window.")
    ap.add_argument("--psm", default=str(DEFAULT_PSM),
                    help="PSM subset JSONL (target rows with sentiment_logit).")
    ap.add_argument("--ps-full", default=str(DEFAULT_PS_FULL),
                    help="Dense parent ParlaSpeech JSONL used for neighbor lookup. "
                         "Local default: data/parlaspeech_v4_si_utterance_instance_full.jsonl; "
                         "remote source-of-truth: /cache/ivanp/projects/slavic-speech-pipeline/"
                         "data/unpacked/ParlaSpeech-SI-v4/ParlaSpeech-SI.v4.0/"
                         "ParlaSpeech-SI.v4.0.jsonl")
    ap.add_argument("--backbone", default="classla/xlm-r-parlasent",
                    help="HF slug — used only to read the real sep_token string so "
                         "the renderer never hard-codes '</s>'.")
    ap.add_argument("--out", default=None,
                    help="Override output JSONL path. Default: "
                         "data/parlaspeech_v4_si_matched_to_rog_ctxw{W}_sep.jsonl")
    ap.add_argument("--peek", type=int, default=2,
                    help="Print this many fully rendered examples for inspection.")
    args = ap.parse_args()

    ctx = _load_ctx_module()

    psm_path     = Path(args.psm).resolve()
    ps_full_path = Path(args.ps_full).resolve()
    if not psm_path.exists():
        raise SystemExit(f"missing PSM subset: {psm_path}")
    if not ps_full_path.exists():
        raise SystemExit(f"missing PS full parent: {ps_full_path}")

    tok = _load_tokenizer(args.backbone)
    sep_token = tok.sep_token
    sep_id = tok.sep_token_id
    if not sep_token or sep_id is None:
        raise SystemExit(f"backbone {args.backbone} tokenizer has no sep_token.")

    print(f"psm           = {psm_path}")
    print(f"ps-full       = {ps_full_path}")
    print(f"backbone      = {args.backbone}")
    print(f"sep_token     = {sep_token!r}  (id={sep_id})")

    # Load full parent corpus and remap onto ROG schema for CorpusIndex.
    full_rows_remapped = []
    full_schema_sample = None
    with open(ps_full_path) as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            if full_schema_sample is None:
                full_schema_sample = raw
            remapped = _ps_row_to_rog_schema(raw)
            if not remapped["file_id"]:
                continue  # drop rows with no session — can't place in CorpusIndex
            full_rows_remapped.append(remapped)
    print(f"Loaded {len(full_rows_remapped)} parent-corpus sentences from {ps_full_path.name}")

    # Dedupe by instance_id. ParlaSpeech-SI's parent JSONL has some duplicated
    # segment ids (e.g. ParlaMint-SI_2011-03-25-SDZ5-Redna-26.seg268.2) from
    # overlapping re-exports / version merges. CorpusIndex requires uniqueness.
    # First occurrence wins (stable JSONL ordering).
    seen = set()
    deduped = []
    n_dup = 0
    for r in full_rows_remapped:
        iid = r["instance_id"]
        if iid in seen:
            n_dup += 1
            continue
        seen.add(iid)
        deduped.append(r)
    if n_dup:
        print(f"  deduped {n_dup} duplicate ids in parent corpus "
              f"(kept {len(deduped)}; first-occurrence wins)")
    full_rows_remapped = deduped

    corpus = ctx.CorpusIndex(full_rows_remapped)

    # Load the PSM subset (source of truth for target text + label).
    psm_rows_in = []
    with open(psm_path) as f:
        for line in f:
            if not line.strip():
                continue
            psm_rows_in.append(json.loads(line))
    print(f"Loaded {len(psm_rows_in)} PSM target rows (keeping the full set; "
          f"split filter is applied by the engine's reader).")

    out_path = Path(args.out) if args.out else (
        ROOT / "data" / f"parlaspeech_v4_si_matched_to_rog_ctxw{args.W}_sep.jsonl"
    )

    n_hit_prev = n_hit_next = 0
    n_no_prev  = n_no_next  = 0
    n_missing_in_full = 0
    peek_printed = 0
    out_rows = []

    for r in psm_rows_in:
        iid = r["id"]
        if iid not in corpus.by_id:
            n_missing_in_full += 1
            # Fall back: no context — render target alone as `A: target`.
            # This keeps the row evaluable rather than dropping it; the engine
            # expects the full PSM test set for metric parity.
            rendered = f"A: {r.get('text') or ''}"
            boundary = "orphan"
            prev_wc = next_wc = 0
            prev_hit = next_hit = False
        else:
            # build_window reads `inst['text']`, so pass the PSM row remapped
            # onto the ROG schema (uses PSM's own text — identical to full's
            # for shared ids, but defensively use PSM's since that's the
            # labeled source).
            inst_remapped = _ps_row_to_rog_schema(r)
            # speaker_info is absent in PSM; reuse the full-corpus row's
            # file_id/speaker so build_window's file_id match passes.
            full_row = corpus.by_id[iid]
            inst_remapped["file_id"] = full_row["file_id"]
            inst_remapped["speaker"] = full_row["speaker"]
            win = ctx.build_window(inst_remapped, corpus, args.W)
            rendered = render_window_sep(win, sep_token)
            boundary = win["boundary_flag"]
            prev_wc = win["prev_word_count"]
            next_wc = win["next_word_count"]
            prev_hit = win["prev_hit_threshold"]
            next_hit = win["next_hit_threshold"]

        if prev_hit: n_hit_prev += 1
        if next_hit: n_hit_next += 1
        if boundary in ("no_prev", "no_both", "orphan"): n_no_prev += 1
        if boundary in ("no_next", "no_both", "orphan"): n_no_next += 1

        if peek_printed < args.peek:
            print(f"\n--- peek #{peek_printed + 1} (id={iid}, boundary={boundary}) ---")
            print(f"  rendered ({len(rendered)} chars):")
            for piece in rendered.split(sep_token):
                print(f"    | {piece}")
            peek_printed += 1

        out = dict(r)
        out["text_iso"] = r.get("text") or ""
        out["text"] = rendered
        out["context_words_target"] = args.W
        out["prev_word_count"] = prev_wc
        out["next_word_count"] = next_wc
        out["boundary_flag"] = boundary
        out["sep_token_used"] = sep_token
        out["render_mode"] = "sep_xlmr_targetprefix"
        out_rows.append(out)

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
    if n_missing_in_full:
        print(f"  WARNING: {n_missing_in_full} PSM rows had no match in the "
              f"PS-full parent (rendered as target-only, boundary='orphan'). "
              f"This likely means the PSM subset was built from a different "
              f"parent version than {ps_full_path.name}.")


if __name__ == "__main__":
    main()

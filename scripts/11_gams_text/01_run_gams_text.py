#!/usr/bin/env python3
"""Run GaMS3-12B-Instruct text-sentiment configs LOCALLY via vLLM.

Mirror of scripts/2_probe_text/03_run_openrouter_text_context.py — same subset
schema, same corpus-joined window construction, same prompt templates, same
predictions.jsonl / batch_meta.json shape. The collector picks these batches
up without any adapter changes.

Differences from the OR script:
  * MODELS maps a short key to a HuggingFace repo id (not an OpenRouter slug).
  * `call_openrouter()` is replaced by a vLLM-backed batched `.chat()` call.
  * No API key, no HTTP retries, no per-call cost accounting.
  * Leaf folders use the `GAMS-text-...` prefix so they sort separately from
    the `OR-text-...` batches under `runs/`.
  * `batch_meta.json["runs"][i]["config"]["infra"]` is `"vllm-local"` so the
    patched collector_02_ingest records the real backend.

Supports the same context ladder as the OR CTX script:
  --context-words 0     iso / single utterance  (matches 02_run_openrouter_text.py)
  --context-words N     symmetric W-word window (matches 03_... non-prev-only)
  --prev-only           causal / prev-only window (matches `_PREV_` OR batches,
                        and `xlm-r-rogsent-ctx-si` training rendering at W=40)

The ASR eval is handled by pointing `--eval-set` AND `--corpus` at the ASR
variants and setting `--eval-tag FULLROG_ASR` (so collector maps it to
`rog_dia_v2_full_asr`). The 2s subset is produced inline by `--min-duration 2.0`
with `--eval-tag FULLROG_2S`.

Typical invocations
-------------------

  # Smoke test (3 examples, no GPU load, no vLLM import):
  python scripts/11_gams_text/01_run_gams_text.py --test --dry-run \\
      --context-words 0

  # Full ROG gold, isolated, 0shot, 3cls + 6cls:
  python scripts/11_gams_text/01_run_gams_text.py \\
      --eval-set data/subset_rog_test_full.jsonl --eval-tag FULLROG \\
      --context-words 0 --shots 0shot --schemes 3cls 6cls

  # Full ROG gold, CTXW40 prev-only (direct xlm-r-rogsent-ctx-si comparator):
  python scripts/11_gams_text/01_run_gams_text.py \\
      --eval-set data/subset_rog_test_full.jsonl --eval-tag FULLROG \\
      --context-words 40 --prev-only --shots 0shot --schemes 3cls 6cls

  # ROG ASR, same W:
  python scripts/11_gams_text/01_run_gams_text.py \\
      --eval-set data/subset_rog_test_full_ASR.jsonl \\
      --corpus   data/rog_dialog_v2_instance_ASR.jsonl \\
      --eval-tag FULLROG_ASR \\
      --context-words 40 --prev-only --shots 0shot --schemes 3cls 6cls

  # 2s subset, iso:
  python scripts/11_gams_text/01_run_gams_text.py \\
      --eval-set data/subset_rog_test_full.jsonl --eval-tag FULLROG_2S \\
      --min-duration 2.0 --context-words 0 --shots 0shot --schemes 3cls 6cls

Two-GPU parallelism: see `run_gams_full_sweep.sh` — launches two independent
processes (one per CUDA device) partitioned by class_scheme.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

DEFAULT_SUBSET = ROOT / "data" / "subset_rog_test_full.jsonl"
DEFAULT_CORPUS = ROOT / "data" / "rog_dialog_v2_instance.jsonl"
FEWSHOT = ROOT / "data" / "fewshot_pool_18_seed42_v2.jsonl"
RUNS_DIR = ROOT / "runs"
SCRIPT_LOG = RUNS_DIR / "_script_log.jsonl"

MAX_TOKENS = 30            # label-length output; GaMS is Gemma-3 based → no reasoning tokens.
TEMPERATURE = 0.0          # deterministic greedy — matches OR runs.
NONE_TOKEN = "[NONE]"
TARGET_TOKEN = "[TARGET]"
TARGET_MARKERS = ["eol", "after_spk", "own_line"]
DEFAULT_TARGET_MARKER = "eol"
DEFAULT_CONTEXT_WORDS = 0  # iso by default; CTX cells pass --context-words N explicitly.

# =========================================================================
# MODELS: short key -> HF repo id. Add new entries (e.g. GaMS-27B-Instruct)
# to try more; TASKS filters at runtime via --models.
# =========================================================================
MODELS = {
    "gams3-12b":    "cjvt/GaMS3-12B-Instruct",
    # Room to grow: add 27B once we've characterised 12B.
    # "gams3-27b":  "cjvt/GaMS-27B-Instruct",
    # "gams-9b":    "cjvt/GaMS-9B-Instruct",
}

TASKS = [
    # (model_key, shot_mode, class_scheme).
    # Mirrors the Flash pass that's hostable on this HW:
    # 0shot primary, fshot as a cheap follow-up (same model, same prompt scaffold).
    ("gams3-12b", "0shot", "3cls"),
    ("gams3-12b", "0shot", "6cls"),
    ("gams3-12b", "fshot", "3cls"),
    ("gams3-12b", "fshot", "6cls"),
]

LABELS_6 = [
    "predominantlyNegative",
    "mixedNegative",
    "neutralNegative",
    "neutralPositive",
    "mixedPositive",
    "predominantlyPositive",
]
LABELS_3 = ["negative", "neutral", "positive"]


def context_mode_tag(words):
    """Canonical context_mode string for cfg + batch_meta."""
    return "iso" if words == 0 else f"ctx_w{words}"


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- windows

class CorpusIndex:
    """file_id-ordered view of the ROG corpus for neighbour lookup."""

    def __init__(self, rows):
        self.by_id = {}
        by_file = defaultdict(list)
        for r in rows:
            iid = r["instance_id"]
            if iid in self.by_id:
                raise SystemExit(f"duplicate instance_id in corpus: {iid}")
            self.by_id[iid] = r
            by_file[r["file_id"]].append(r)
        self.pos = {}
        self.by_file = {}
        for fid, lst in by_file.items():
            lst.sort(key=lambda r: (r["start_t"], r["end_t"], r["instance_id"]))
            self.by_file[fid] = lst
            for i, r in enumerate(lst):
                self.pos[r["instance_id"]] = i


def _word_count(text):
    return len((text or "").split())


def _accumulate_side(lst, start_idx, direction, target_words):
    """Walk lst from start_idx in direction (+1 or -1), collecting utterances until the
    cumulative word count reaches target_words. The utterance that CROSSES the threshold
    is included. target_words=0 → take exactly one utterance (legacy ±1 behaviour).
    Returns (items in chronological order, cumulative word count, hit_threshold flag).
    """
    items = []
    total = 0
    i = start_idx + direction
    while 0 <= i < len(lst):
        items.append(lst[i])
        total += _word_count(lst[i]["text"])
        if target_words == 0 or total >= target_words:
            break
        i += direction
    if direction < 0:
        items.reverse()
    hit = (target_words == 0 and len(items) > 0) or (target_words > 0 and total >= target_words)
    return items, total, hit


def build_window(inst, corpus, context_words):
    """Build the window dict for one target. Target text comes from `inst` (matches what
    02_ sent); neighbours are pulled from the full corpus. context_words=0 → iso (no
    neighbours rendered; the user message is just the target text as in 02_).
    """
    iid = inst["instance_id"]
    if iid not in corpus.by_id:
        raise SystemExit(
            f"FATAL: target instance {iid} is not in the corpus. The subset was built "
            f"from this corpus, so this means the wrong corpus file (e.g. a slim sample) "
            f"or a changed subset. Refusing to pad silently."
        )
    crow = corpus.by_id[iid]
    if crow["file_id"] != inst["file_id"]:
        raise SystemExit(f"FATAL: file_id mismatch for {iid}: subset={inst['file_id']} corpus={crow['file_id']}")

    lst = corpus.by_file[crow["file_id"]]
    i = corpus.pos[iid]
    prev_items, prev_wc, prev_hit = _accumulate_side(lst, i, -1, context_words)
    next_items, next_wc, next_hit = _accumulate_side(lst, i, +1, context_words)

    have_prev, have_next = len(prev_items) > 0, len(next_items) > 0
    flag = {(True, True): "ok", (False, True): "no_prev",
            (True, False): "no_next", (False, False): "no_both"}[(have_prev, have_next)]

    spk_map = {}
    def collapse(spk):
        spk_map.setdefault(spk, f"SPK{len(spk_map) + 1}")
        return spk_map[spk]
    prev_collapsed = [collapse(r["speaker"]) for r in prev_items]
    target_collapsed = collapse(crow["speaker"])
    next_collapsed = [collapse(r["speaker"]) for r in next_items]

    def _item_d(r, cspk):
        return {"instance_id": r["instance_id"], "text": r["text"], "speaker": r["speaker"],
                "collapsed_speaker": cspk, "word_count": _word_count(r["text"]),
                "duration_sec": round((r["end_t"] - r["start_t"]), 3)}
    prev_items_d = [_item_d(r, c) for r, c in zip(prev_items, prev_collapsed)]
    next_items_d = [_item_d(r, c) for r, c in zip(next_items, next_collapsed)]
    distinct_spk = {crow["speaker"], *(r["speaker"] for r in prev_items + next_items)}

    return {
        "target_instance_id": iid,
        "target_text": inst["text"],
        "target_speaker": crow["speaker"],
        "target_collapsed_speaker": target_collapsed,
        "prev_items": prev_items_d,
        "next_items": next_items_d,
        "n_prev_items": len(prev_items_d),
        "n_next_items": len(next_items_d),
        "prev_word_count": prev_wc,
        "next_word_count": next_wc,
        "prev_hit_threshold": prev_hit,
        "next_hit_threshold": next_hit,
        "context_words_target": context_words,
        "window_distinct_speakers_count": len(distinct_spk),
        "boundary_flag": flag,
        "target_text_matches_corpus": inst["text"] == crow["text"],
    }


def render_window(win, target_marker, causal=False):
    """Render the window as [SPK*] / [NONE] / [TARGET] text lines.
    Prev side chronological; then target; then next side chronological.
    `causal=True` drops the next-side block entirely."""
    lines = []
    if win["prev_items"]:
        for it in win["prev_items"]:
            lines.append(f"[{it['collapsed_speaker']}] {it['text']}")
    else:
        lines.append(NONE_TOKEN)

    tok = f"[{win['target_collapsed_speaker']}]"
    text = win["target_text"]
    if target_marker == "eol":
        lines.append(f"{tok} {text}  {TARGET_TOKEN}")
    elif target_marker == "after_spk":
        lines.append(f"{tok} {TARGET_TOKEN} {text}")
    elif target_marker == "own_line":
        lines.append(f"{TARGET_TOKEN}\n{tok} {text}")
    else:
        raise ValueError(target_marker)

    if not causal:
        if win["next_items"]:
            for it in win["next_items"]:
                lines.append(f"[{it['collapsed_speaker']}] {it['text']}")
        else:
            lines.append(NONE_TOKEN)

    return "\n".join(lines)


# ---------------------------------------------------------------- prompts

def system_prompt_iso(class_scheme):
    labels = LABELS_6 if class_scheme == "6cls" else LABELS_3
    return (
        "You classify Slovenian spoken-dialogue utterances by sentiment.\n"
        "Choose exactly one label from this list:\n"
        + "\n".join(f"- {lbl}" for lbl in labels)
        + "\n\nReply with only the label. No explanation."
    )


def system_prompt_ctx(class_scheme, causal=False):
    labels = LABELS_6 if class_scheme == "6cls" else LABELS_3
    if causal:
        context_sentence = (
            "You are shown the preceding turns of a conversation followed by "
            f"ONE final turn marked {TARGET_TOKEN} "
            f"({NONE_TOKEN} = no preceding turn); classify ONLY the {TARGET_TOKEN} "
            "turn, using the preceding turns as context.\n"
        )
    else:
        context_sentence = (
            "You are shown a series of consecutive turns from one conversation "
            f"({NONE_TOKEN} = no turn in that position); classify ONLY the turn marked "
            f"{TARGET_TOKEN}, using the other turns as context.\n"
        )
    return (
        "You classify Slovenian spoken-dialogue utterances by sentiment.\n"
        + context_sentence
        + "Choose exactly one label from this list:\n"
        + "\n".join(f"- {lbl}" for lbl in labels)
        + "\n\nReply with only the label. No explanation."
    )


def label_for_scheme(inst, class_scheme):
    return inst["sentiment"] if class_scheme == "6cls" else inst["sentiment_3"]


def user_msg_iso(text):
    return f"Utterance: {text}"


def user_msg_ctx(win, target_marker, causal=False):
    return "Conversation:\n" + render_window(win, target_marker, causal=causal)


def build_messages(inst, win, fewshot, class_scheme, target_marker, context_words, causal):
    """fewshot is list[(example_inst, example_window_or_None)]. example_window is
    None when context_words == 0 (iso) — we fall back to the iso-style user msg."""
    iso = (context_words == 0)
    sysp = system_prompt_iso(class_scheme) if iso else system_prompt_ctx(class_scheme, causal=causal)
    msgs = [{"role": "system", "content": sysp}]
    for ex, ex_win in fewshot:
        if iso:
            msgs.append({"role": "user", "content": user_msg_iso(ex["text"])})
        else:
            msgs.append({"role": "user", "content": user_msg_ctx(ex_win, target_marker, causal=causal)})
        msgs.append({"role": "assistant", "content": label_for_scheme(ex, class_scheme)})
    if iso:
        msgs.append({"role": "user", "content": user_msg_iso(inst["text"])})
    else:
        msgs.append({"role": "user", "content": user_msg_ctx(win, target_marker, causal=causal)})
    return msgs


def parse_label(output, class_scheme):
    """Three-tier parser identical to the OR script: exact first-line match → first
    label by position (ambiguous if >1 distinct label named) → fail."""
    if not output:
        return None, False
    labels = LABELS_6 if class_scheme == "6cls" else LABELS_3
    labels_lc = [l.lower() for l in labels]

    first_line = output.strip().split("\n")[0]
    s_strict = first_line.strip().strip("`\"' \n.,:;!?*->→ ").lower()
    for i, lbl in enumerate(labels_lc):
        if s_strict == lbl:
            return labels[i], True

    sl = output.lower()
    found = []
    for i, lbl in enumerate(labels_lc):
        pos = sl.find(lbl)
        if pos >= 0:
            found.append((pos, labels[i]))
    if found:
        found.sort()
        distinct = {x[1] for x in found}
        if len(distinct) > 1:
            return found[0][1], False
        return found[0][1], True

    return None, False


# ---------------------------------------------------------------- vLLM engine

class GamsEngine:
    """Wraps a vLLM LLM so multiple TASKS in one script invocation share one load."""

    def __init__(self, hf_model_id, dtype="bfloat16", max_model_len=None,
                 gpu_memory_utilization=0.90, tensor_parallel_size=1, seed=42):
        # Import here so --dry-run smoke tests don't require vLLM installed.
        from vllm import LLM, SamplingParams     # noqa: F401 — imported in run()
        self.hf_model_id = hf_model_id
        self.dtype = dtype
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self.seed = seed
        self._llm = None
        self._SamplingParams = SamplingParams

    def load(self):
        if self._llm is not None:
            return
        from vllm import LLM
        t0 = time.time()
        print(f"[vllm] loading {self.hf_model_id} (dtype={self.dtype}, "
              f"gpu_util={self.gpu_memory_utilization}, "
              f"tp={self.tensor_parallel_size}, max_len={self.max_model_len})")
        kwargs = dict(
            model=self.hf_model_id,
            dtype=self.dtype,
            gpu_memory_utilization=self.gpu_memory_utilization,
            tensor_parallel_size=self.tensor_parallel_size,
            seed=self.seed,
            trust_remote_code=True,
        )
        if self.max_model_len is not None:
            kwargs["max_model_len"] = self.max_model_len
        self._llm = LLM(**kwargs)
        print(f"[vllm] load done in {time.time() - t0:.1f}s")

    def chat_batch(self, batches, max_tokens=MAX_TOKENS, temperature=TEMPERATURE):
        """`batches`: list of messages (each a list[{role,content}]). Returns
        list of (output_text or None, raw_response_dict_or_None)."""
        self.load()
        sampling = self._SamplingParams(
            n=1, temperature=temperature, top_p=1.0, max_tokens=max_tokens,
        )
        # vLLM's chat() accepts list[list[message]] and batches internally.
        outs = self._llm.chat(batches, sampling_params=sampling, use_tqdm=True)
        results = []
        for ro in outs:
            try:
                text = ro.outputs[0].text
            except Exception:
                text = None
            # Minimal provenance; the full prompt is already captured elsewhere.
            raw = {
                "finish_reason": getattr(ro.outputs[0], "finish_reason", None) if ro.outputs else None,
                "prompt_tokens": len(getattr(ro, "prompt_token_ids", []) or []),
                "output_tokens": len(getattr(ro.outputs[0], "token_ids", []) or []) if ro.outputs else 0,
            }
            results.append((text, raw))
        return results


# ---------------------------------------------------------------- run loop

def run_one(engine, cfg, subset, windows, fewshot, out_dir, subset_path, corpus_path,
            n_examples=None, dry_run=False):
    run_id = cfg["run_id"]
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    preds_path = run_dir / "predictions.jsonl"
    meta_path = run_dir / "meta.json"

    fewshot_examples = fewshot if cfg["shot_mode"] == "fshot" else []
    instances = subset[:n_examples] if n_examples else subset

    iso = (cfg["context_words"] == 0)
    causal = cfg.get("causal", False)
    target_marker = cfg["target_marker"]

    # Build ALL message batches up front — vLLM wants them in one chat() call.
    all_messages = []
    all_insts = []
    all_golds = []
    all_wins = []
    for inst in instances:
        gold = label_for_scheme(inst, cfg["class_scheme"])
        win = None if iso else windows[inst["instance_id"]]
        msgs = build_messages(inst, win, fewshot_examples, cfg["class_scheme"],
                              target_marker, cfg["context_words"], causal)
        all_messages.append(msgs)
        all_insts.append(inst)
        all_golds.append(gold)
        all_wins.append(win)

    started = now_iso()
    t_start = time.time()

    if dry_run:
        results = [(gold, {"_dry_run": True}) for gold in all_golds]
    else:
        results = engine.chat_batch(all_messages)

    flags = Counter()
    n_ok = n_err = n_parsed = 0

    with open(preds_path, "w") as fout:
        for i, (inst, msgs, gold, win, (output_text, raw)) in enumerate(
                zip(all_insts, all_messages, all_golds, all_wins, results)):
            parsed, parse_ok = parse_label(output_text, cfg["class_scheme"])
            if output_text is None:
                err = "no_output"
                n_err += 1
                status = None
            else:
                err = None
                n_ok += 1
                if parse_ok:
                    n_parsed += 1
                status = 200
            if not iso:
                flags[win["boundary_flag"]] += 1

            row = {
                "ts": now_iso(),
                "run_id": run_id,
                "idx": i,
                "instance_id": inst["instance_id"],
                "speaker": inst.get("speaker"),
                "split": inst.get("split"),
                "duration": inst.get("duration"),
                "text": inst["text"],
                "gold_sent6": inst["sentiment"],
                "gold_sent3": inst["sentiment_3"],
                "gold_for_scheme": gold,
                "model": cfg["model"],
                "model_name": cfg["model_name"],
                "class_scheme": cfg["class_scheme"],
                "shot_mode": cfg["shot_mode"],
                "context_mode": cfg["context_mode"],
                "context_words_target": cfg["context_words"],
                "target_marker": target_marker,
                "causal": causal,
                "request_messages": msgs,
                "request_params": {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS},
                "http_status": status,
                "response_raw": raw,
                "output_text": output_text,
                "parsed_label": parsed,
                "parse_ok": parse_ok,
                "latency_ms": None,
                "attempts": [],
                "usage": raw if isinstance(raw, dict) else None,
                "cost_usd": 0.0,
                "error": err,
            }
            if win is not None:
                row.update({
                    "target_instance_id": win["target_instance_id"],
                    "prev_items": win["prev_items"],
                    "next_items": win["next_items"],
                    "n_prev_items": win["n_prev_items"],
                    "n_next_items": win["n_next_items"],
                    "prev_word_count": win["prev_word_count"],
                    "next_word_count": win["next_word_count"],
                    "prev_hit_threshold": win["prev_hit_threshold"],
                    "next_hit_threshold": win["next_hit_threshold"],
                    "target_speaker": win["target_speaker"],
                    "window_distinct_speakers_count": win["window_distinct_speakers_count"],
                    "boundary_flag": win["boundary_flag"],
                })
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = time.time() - t_start
    meta = {
        "run_id": run_id,
        "config": cfg,
        "started_at": started,
        "ended_at": now_iso(),
        "elapsed_sec": round(elapsed, 2),
        "n_instances": len(instances),
        "n_http_ok": n_ok,
        "n_errors": n_err,
        "n_parsed_ok": n_parsed,
        "total_cost_usd": 0.0,
        "fewshot_pool_size": len(fewshot_examples),
        "boundary_flags": dict(flags) if not iso else {},
        "subset_path": str(subset_path),
        "fewshot_path": str(FEWSHOT),
        "corpus_path": str(corpus_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"  -> parsed_ok={n_parsed}/{len(instances)} errors={n_err} elapsed={elapsed:.1f}s")
    return meta


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument("--test", action="store_true", help="n_examples=3 per run")
    ap.add_argument("--n-examples", type=int, default=None, help="Cap instances per run")
    ap.add_argument("--models", nargs="*", default=None, choices=list(MODELS.keys()))
    ap.add_argument("--shots", nargs="*", default=None, choices=["0shot", "fshot"])
    ap.add_argument("--schemes", nargs="*", default=None, choices=["3cls", "6cls"])
    ap.add_argument("--target-marker", default=DEFAULT_TARGET_MARKER, choices=TARGET_MARKERS)
    ap.add_argument("--context-words", type=int, default=DEFAULT_CONTEXT_WORDS,
                    help="0 = iso (no context rendered). >0 = symmetric W-word window.")
    ap.add_argument("--prev-only", action="store_true",
                    help="Causal / prev-only rendering. Only meaningful with --context-words > 0.")
    ap.add_argument("--eval-set", default=None, help=f"default: {DEFAULT_SUBSET}")
    ap.add_argument("--corpus",   default=None, help=f"default: {DEFAULT_CORPUS} (needed only when --context-words > 0)")
    ap.add_argument("--eval-tag", default=None,
                    help="Prefix the batch_id with this tag (e.g. FULLROG, FULLROG_ASR, FULLROG_2S). "
                         "Collector maps _ASR → rog_dia_v2_full_asr, _2S → rog_dia_v2_2s.")
    ap.add_argument("--min-duration", type=float, default=0.0,
                    help="Filter eval set to rows with duration >= this. Use 2.0 for the 2s subset.")
    ap.add_argument("--out", default=str(RUNS_DIR))
    ap.add_argument("--dry-run", action="store_true", help="Echo gold labels; no vLLM, no GPU.")
    ap.add_argument("--show-prompt", action="store_true",
                    help="Print the first instance's messages per config and exit.")
    # vLLM knobs
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "auto"])
    ap.add_argument("--max-model-len", type=int, default=8192,
                    help="Cap vLLM's max_model_len. Default: 8192 — comfortably above our "
                         "longest prompt (fewshot + symmetric CTXW40 + 6cls ~3200 tokens) and "
                         "leaves most of the 40 GiB A100 for KV cache / batch concurrency. "
                         "GaMS3-12B's native max is 131072 but reserving KV at that length "
                         "OOMs at --gpu-memory-utilization 0.9 on an A100-40GB. Raise if you "
                         "ever push a wider window; drop (e.g. 4096) for even tighter batches.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--tensor-parallel-size", type=int, default=1,
                    help="Shard the model across N GPUs. Default 1 (single-GPU). "
                         "For 12B bf16 on A100-40GB, 1 is enough; set 2 only if KV cache OOMs.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.context_words < 0:
        raise SystemExit("--context-words must be >= 0")
    if args.prev_only and args.context_words == 0:
        raise SystemExit("--prev-only requires --context-words > 0")

    if args.test and args.n_examples is None:
        args.n_examples = 3

    subset_path = Path(args.eval_set).resolve() if args.eval_set else DEFAULT_SUBSET
    corpus_path = Path(args.corpus).resolve()   if args.corpus   else DEFAULT_CORPUS
    if not subset_path.exists():
        raise SystemExit(f"missing eval set: {subset_path}")

    subset = load_jsonl(subset_path)
    if args.min_duration > 0.0:
        kept = [r for r in subset if (r.get("duration") or 0.0) >= args.min_duration]
        print(f"min-duration filter: kept {len(kept)}/{len(subset)} rows with duration >= {args.min_duration}s")
        subset = kept

    W = args.context_words
    ctx_mode = context_mode_tag(W)

    windows = {}
    boundary_dist = {}
    n_single_speaker = 0
    n_text_mismatch = 0
    word_count_stats = {}
    if W > 0:
        if not corpus_path.exists():
            raise SystemExit(f"missing corpus: {corpus_path}")
        corpus = CorpusIndex(load_jsonl(corpus_path))
        windows = {inst["instance_id"]: build_window(inst, corpus, W) for inst in subset}
        boundary_dist = dict(Counter(w["boundary_flag"] for w in windows.values()))
        n_single_speaker = sum(1 for w in windows.values() if w["window_distinct_speakers_count"] == 1)
        n_text_mismatch = sum(1 for w in windows.values() if not w["target_text_matches_corpus"])
        prev_wc = [w["prev_word_count"] for w in windows.values()]
        next_wc = [w["next_word_count"] for w in windows.values()]
        word_count_stats = {
            "prev_avg": round(sum(prev_wc) / max(len(prev_wc), 1), 2),
            "next_avg": round(sum(next_wc) / max(len(next_wc), 1), 2),
            "n_prev_hit_threshold": sum(1 for w in windows.values() if w["prev_hit_threshold"]),
            "n_next_hit_threshold": sum(1 for w in windows.values() if w["next_hit_threshold"]),
            "prev_min": min(prev_wc, default=0), "prev_max": max(prev_wc, default=0),
            "next_min": min(next_wc, default=0), "next_max": max(next_wc, default=0),
        }
        print(f"Windows: {len(windows)} targets | context_mode={ctx_mode} (W={W}) | "
              f"boundary_flag: {boundary_dist} | single-speaker: {n_single_speaker}")
        print(f"  per-side word counts — prev avg={word_count_stats['prev_avg']} "
              f"(hit W: {word_count_stats['n_prev_hit_threshold']}/{len(windows)}); "
              f"next avg={word_count_stats['next_avg']} "
              f"(hit W: {word_count_stats['n_next_hit_threshold']}/{len(windows)})")
        if n_text_mismatch:
            print(f"WARNING: {n_text_mismatch} targets have subset text != corpus text "
                  "(prompt uses SUBSET text, as 02_/03_ did). Check the corpus file version.")

    fewshot_pool = load_jsonl(FEWSHOT)

    models_filter = set(args.models) if args.models else None
    shots_filter = set(args.shots) if args.shots else None
    schemes_filter = set(args.schemes) if args.schemes else None

    # batch-id tag mirrors the OR CTX script:
    #   iso + FULLROG            → batch_FULLROG_<stamp>
    #   CTXW40 + FULLROG         → batch_FULLROG_CTXW40_<stamp>
    #   CTXW40 PREV + FULLROG    → batch_FULLROG_CTXW40_PREV_<stamp>
    #   ... + GAMS               → batch_FULLROG_..._GAMS_<stamp>   (so GaMS batches sort separately)
    pieces = []
    if args.eval_tag:
        pieces.append(args.eval_tag)
    if W > 0:
        pieces.append(f"CTXW{W}")
        if args.prev_only:
            pieces.append("PREV")
    pieces.append("GAMS")                      # makes these batches obvious vs Flash-run OR batches
    if args.test:
        pieces.append("TEST")
    elif args.dry_run:
        pieces.append("DRY")
    tag = "_".join(pieces)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_id = f"batch_{tag}_{stamp}"

    configs = []
    for mname, shot, scheme in TASKS:
        if models_filter and mname not in models_filter: continue
        if shots_filter and shot not in shots_filter: continue
        if schemes_filter and scheme not in schemes_filter: continue
        run_ctx_slug = "iso" if W == 0 else (f"ctxw{W}_prev" if args.prev_only else f"ctxw{W}")
        configs.append({
            "run_id":        f"GAMS-text-{run_ctx_slug}-{mname}-{shot}-{scheme}",
            "batch_id":      batch_id,
            "infra":         "vllm-local",         # read by patched collector_02 → model_meta.infra
            "modality":      "text",
            "model":         MODELS[mname],
            "model_name":    mname,
            "context_mode":  ctx_mode,
            "context_words": W,
            "shot_mode":     shot,
            "class_scheme":  scheme,
            "target_marker": args.target_marker,
            "causal":        bool(args.prev_only),
        })
    if not configs:
        raise SystemExit("No TASKS matched the filters.")

    # Few-shot windows built once (shared across all configs).
    fewshot = []
    if any(c["shot_mode"] == "fshot" for c in configs):
        if W > 0:
            corpus = CorpusIndex(load_jsonl(corpus_path))
            fewshot = [(ex, build_window(ex, corpus, W)) for ex in fewshot_pool]
        else:
            fewshot = [(ex, None) for ex in fewshot_pool]

    if args.show_prompt:
        # Build messages for the first instance of the first config, print, exit.
        for cfg in configs:
            inst = subset[0]
            win = windows.get(inst["instance_id"]) if W > 0 else None
            msgs = build_messages(inst, win, fewshot if cfg["shot_mode"] == "fshot" else [],
                                  cfg["class_scheme"], cfg["target_marker"],
                                  cfg["context_words"], cfg["causal"])
            causal_tag = " causal=prev-only" if cfg["causal"] else ""
            print(f"\n=== {cfg['run_id']} (marker={cfg['target_marker']}{causal_tag}) ===")
            for m in msgs:
                print(f"--- {m['role']} ---\n{m['content']}")
        return

    # Materialise the engine ONLY if we're actually going to run it.
    engine = None
    if not args.dry_run:
        # Only unique HF models get loaded; in practice TASKS has a single model.
        hf_ids = sorted({c["model"] for c in configs})
        if len(hf_ids) != 1:
            raise SystemExit(f"this script loads one vLLM engine per invocation; "
                             f"got {len(hf_ids)} distinct models: {hf_ids}. "
                             f"Run them in separate invocations.")
        engine = GamsEngine(
            hf_model_id=hf_ids[0],
            dtype=args.dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=args.seed,
        )

    out_dir = Path(args.out)
    batch_dir = out_dir / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    print(f"Batch: {batch_id}")
    print(f"Running {len(configs)} configs; n_examples per run = {args.n_examples or len(subset)}")
    if args.dry_run:
        print("DRY RUN — no vLLM load.")

    script_start = now_iso()
    results = []
    try:
        for cfg in configs:
            print(f"\n=== RUN {cfg['run_id']} ===")
            meta = run_one(engine, cfg, subset, windows, fewshot, batch_dir, subset_path,
                           corpus_path, n_examples=args.n_examples, dry_run=args.dry_run)
            results.append(meta)
    finally:
        batch_meta = {
            "batch_id": batch_id,
            "ts_start": script_start,
            "ts_end": now_iso(),
            "argv": sys.argv,
            "test_mode": args.test,
            "dry_run": args.dry_run,
            "n_examples_per_run": args.n_examples,
            "n_subset": len(subset),
            "n_fewshot_pool": len(fewshot_pool),
            "subset_path": str(subset_path),
            "corpus_path": str(corpus_path),
            "eval_tag": args.eval_tag,
            "min_duration": args.min_duration,
            "fewshot_path": str(FEWSHOT),
            "context_mode": ctx_mode,
            "context_words_target": W,
            "target_marker": args.target_marker,
            "causal": args.prev_only,
            "boundary_flags_full_subset": boundary_dist,
            "n_single_speaker_windows": n_single_speaker,
            "n_target_text_mismatch": n_text_mismatch,
            "word_count_stats": word_count_stats,
            "models": {c["model_name"]: c["model"] for c in configs},
            "vllm": {
                "dtype": args.dtype,
                "max_model_len": args.max_model_len,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "tensor_parallel_size": args.tensor_parallel_size,
                "seed": args.seed,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
            "tasks_declared": [list(t) for t in TASKS],
            "runs": results,
            "total_cost_usd": 0.0,
        }
        (batch_dir / "batch_meta.json").write_text(json.dumps(batch_meta, indent=2, ensure_ascii=False))

        SCRIPT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(SCRIPT_LOG, "a") as f:
            f.write(json.dumps({
                "script": "11_gams_text/01_run_gams_text.py",
                "batch_id": batch_id,
                "ts_start": script_start,
                "ts_end": now_iso(),
                "argv": sys.argv,
                "test_mode": args.test,
                "dry_run": args.dry_run,
                "n_examples": args.n_examples,
                "context_mode": ctx_mode,
                "context_words_target": W,
                "configs_run": [r["run_id"] for r in results],
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }, ensure_ascii=False) + "\n")

    print("\n=== summary ===")
    for r in results:
        print(f"  {r['run_id']}: parsed={r['n_parsed_ok']}/{r['n_instances']} "
              f"err={r['n_errors']} elapsed={r['elapsed_sec']}s")
    try:
        rel = batch_dir.relative_to(ROOT)
    except ValueError:
        rel = batch_dir
    print(f"\nBatch: {rel}")


if __name__ == "__main__":
    main()

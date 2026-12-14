"""Shared helpers for the collector pipeline (01_discover / 02_ingest / 03_verify).

Canonical eval source map, filename parsing, model_id slug, config hash,
chapter / script heuristics. Nothing in here touches the filesystem beyond
pure-text transforms.
"""
import hashlib
import json
import os
import re

# --- Canonical eval source names (Ivan's 2026-12-12 call) --------------------

# Any row from predictions_<raw>.jsonl: look up <raw> here to get the canonical
# eval source. "AUX_TINY" = v1 rog_dia (tiny eval, aux bucket, not main).
# "AUX_SI_FULL" = pre-matched parlaspeech full dump (aux bucket + feeds matched
# via instance_id filter during ingest).
EVAL_CANON = {
    "rog_dia":              "AUX_TINY",
    "rog_dia_v2":           "rog_dia_v2_full",
    "rog_dia_full":         "rog_dia_v2_full",
    "rog_dia_full_asr":     "rog_dia_v2_full_asr",
    "rog_dia_2s":           "rog_dia_v2_2s",
    "parlasent_sl":         "parlasent_sl",
    "parlaspeech_si":       "AUX_SI_FULL",
    "parlaspeech_matched":  "parlaspeech_si_matched",
}

# Where ingested predictions land, keyed by canonical eval name.
EVAL_FILES = {
    "rog_dia_v2_full":        "collected/results_rog_dia_v2_full.jsonl",
    "rog_dia_v2_full_asr":    "collected/results_rog_dia_v2_full_asr.jsonl",
    "rog_dia_v2_2s":          "collected/results_rog_dia_v2_2s.jsonl",
    "parlasent_sl":           "collected/results_parlasent_sl.jsonl",
    "parlaspeech_si_matched": "collected/results_parlaspeech_si_matched.jsonl",
    "AUX_TINY":               "collected/_aux/results_rog_dia_v1_tiny.jsonl",
    "AUX_SI_FULL":            "collected/_aux/results_parlaspeech_si_full.jsonl",
}

MODELS_FILE = "collected/models.jsonl"

# predictions_<eval>[_ctxw<N>[_prev][_sep]].jsonl
_FNAME_RE = re.compile(
    r"^predictions_(?P<eval>[a-z0-9_]+?)"
    r"(?P<render>_ctxw\d+(?:_prev)?(?:_sep)?)?\.jsonl$"
)


def parse_eval_from_fname(fname):
    """('predictions_rog_dia_full_ctxw40_prev_sep.jsonl')
       -> ('rog_dia_full', 'ctxw40_prev_sep')"""
    m = _FNAME_RE.match(fname)
    if not m:
        return None, None
    return m.group("eval"), (m.group("render") or "").lstrip("_") or None


def canon_eval(eval_raw):
    """Map a raw eval key (from filename) to a canonical name; None if unknown."""
    if eval_raw is None:
        return None
    if eval_raw in EVAL_CANON:
        return EVAL_CANON[eval_raw]
    # longest-prefix fallback (handles future suffixes we didn't anticipate)
    for k in sorted(EVAL_CANON, key=len, reverse=True):
        if eval_raw.startswith(k):
            return EVAL_CANON[k]
    return None


def map_or_eval_tag_to_canon(eval_tag, bmeta, cfg):
    """OR batches use --eval-tag FULLROG | FULLROG_ASR | ... Map to our canonical."""
    tag = (eval_tag or "").upper()
    if "ASR" in tag:
        return "rog_dia_v2_full_asr"
    if "2S" in tag:
        return "rog_dia_v2_2s"
    if "PARLASENT" in tag:
        return "parlasent_sl"
    if "PARLASPEECH" in tag or "PSM" in tag:
        return "parlaspeech_si_matched"
    # default: full ROG gold
    return "rog_dia_v2_full"


# --- model_id slug + config hash --------------------------------------------

_SLUG_SANITIZE = re.compile(r"[^a-z0-9\-]")
_SLUG_COLLAPSE = re.compile(r"-+")


def slug_from_folder(folder_path, extra=""):
    name = os.path.basename(folder_path.rstrip(os.sep))
    s = name.lower().replace("_", "-").replace(".", "-")
    s = _SLUG_SANITIZE.sub("", s)
    s = _SLUG_COLLAPSE.sub("-", s).strip("-")
    if extra:
        s = f"{s}-{extra}"
    return s[:96]


def config_hash(d, length=8):
    s = json.dumps(d, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:length]


# --- chapter / script attribution --------------------------------------------

_CHAPTER_RE = re.compile(r"scripts/(\d+_[a-z0-9_]+)/")
_FLAT_SCRIPT_RE = re.compile(r"scripts/0?(\d+)_([a-z0-9_]+?)\.py$")

# Flat-form historic scripts (top-level under scripts/, no subdir) → chapter.
_FLAT_CHAPTER_MAP = {
    "run_openrouter_text":  "2_probe_text",
    "run_openrouter_audio": "3_probe_audio",
    "run_overnight_text":   "8_deliv_finetune_text",
    "run_marathon_text":    "8_deliv_finetune_text",
    "run_epoch_sweep_text": "8_deliv_finetune_text",
    "analyze_finetune":     "8_deliv_finetune_text",
    "analyze_probe":        "2_probe_text",
    "build_text_pack":      "1_data_prep",
}


def guess_chapter(path):
    """Extract the 'scripts/<N>_...' chapter from any path string. None if absent."""
    if not path:
        return None
    p = path.replace("\\", "/")
    m = _CHAPTER_RE.search(p)
    if m:
        return m.group(1)
    m = _FLAT_SCRIPT_RE.search(p)
    if m:
        return _FLAT_CHAPTER_MAP.get(m.group(2))
    return None


def guess_chapter_from_run_folder(folder):
    """Best-effort chapter mapping when the script argv isn't available."""
    f = folder.replace("\\", "/")
    if "/sweep_" in f or "/final/" in f or "/followups/" in f or re.search(r"/runs_\d+/", f):
        return "10_deliv_ctx_text"          # sweeps + finals all under ctx era by convention
    if "/finetune_ASR" in f:
        return "9_deliv_finetune_audio"
    if "/finetune_" in f:
        return "8_deliv_finetune_text"
    if "/batch_AUDIO_" in f:
        return "3_probe_audio"
    if "/batch_" in f and ("CTX" in f or "LOCAL" in f or "FULLROG" in f or "TEST" in f):
        return "2_probe_text"
    return None

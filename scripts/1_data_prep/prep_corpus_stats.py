"""Corpus statistics for the published-results methodology table.

For each test slice used in the Chapter-4 fine-tune matrix + Chapter-2/3 OR
sweeps, compute:
  - n_instances, total_words
  - words/instance: min / max / mean / median
  - duration (s) / instance: min / max / mean / median (where audio-backed)
  - 3-cls label distribution
  - 6-cls label distribution (where 6-cls labels exist)

Writes
  published_results/text/corpus_stats.csv   long form (test_source, metric, value)
  published_results/text/corpus_stats.md    one row per test_source, metric columns

Index.html pastes the .md block into the methodology section.

Run (from repo root):
  python3 scripts/1_data_prep/prep_corpus_stats.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "published_results" / "text"

SENT_6_TO_3 = {
    "predominantlyNegative": "negative",
    "mixedNegative":         "negative",
    "neutralNegative":       "neutral",
    "neutralPositive":       "neutral",
    "mixedPositive":         "positive",
    "predominantlyPositive": "positive",
}
LABELS_6 = [
    "predominantlyNegative", "mixedNegative", "neutralNegative",
    "neutralPositive",       "mixedPositive", "predominantlyPositive",
]
LABELS_3 = ["negative", "neutral", "positive"]

# ParlaSpeech uses human-readable strings; map them onto the 6cls / 3cls scheme.
PARLASPEECH_6_TO_CANON = {
    "Negative":          "predominantlyNegative",
    "Mixed Negative":    "mixedNegative",
    "Neutral Negative":  "neutralNegative",
    "Neutral":           "neutralNegative",  # ParlaSpeech sometimes emits a bare 'Neutral'; fold into neutralNegative lane (matches ParlaSent 0..2 bucket)
    "Neutral Positive":  "neutralPositive",
    "Mixed Positive":    "mixedPositive",
    "Positive":          "predominantlyPositive",
}
PARLASPEECH_3_TO_CANON = {
    "Negative": "negative",
    "Neutral":  "neutral",
    "Positive": "positive",
}


def _row_rog(row: dict) -> dict | None:
    """ROG-Dia v2 (gold + ASR share schema). Returns None if sentiment missing."""
    labels = row.get("labels", {}) or {}
    s6 = labels.get("sentiment")
    if s6 is None:
        return None
    dur = None
    if "end_t" in row and "start_t" in row:
        try:
            dur = float(row["end_t"]) - float(row["start_t"])
        except (TypeError, ValueError):
            dur = None
    return {
        "text":      row.get("text", "") or "",
        "duration":  dur,
        "sent_6":    s6,
        "sent_3":    SENT_6_TO_3.get(s6),
    }


def _row_rog_asr(row: dict) -> dict | None:
    """ROG-Dia v2 ASR variant: same schema as gold but text swapped for Chirp-3."""
    base = _row_rog(row)
    if base is None:
        return None
    # Prefer the explicit text_asr field; fall back to text (which 04_build_asr_jsonl.py
    # also sets to the ASR output).
    base["text"] = row.get("text_asr") or row.get("text", "") or ""
    return base


def _row_parlasent(row: dict) -> dict | None:
    """ParlaSent-SL — sentiment_6_ord / sentiment_6 strings available."""
    s6 = row.get("sentiment")
    s3 = row.get("sentiment_3")
    if s6 is None:
        return None
    return {
        "text":     row.get("text", "") or "",
        "duration": None,
        "sent_6":   s6,
        "sent_3":   s3 or SENT_6_TO_3.get(s6),
    }


def _row_parlaspeech(row: dict) -> dict | None:
    """ParlaSpeech-SI — audio-backed, ParlaSent_6 / _3 strings."""
    sent = row.get("sentiment") or {}
    s6_raw = sent.get("ParlaSent_6")
    s3_raw = sent.get("ParlaSent_3")
    if s6_raw is None and s3_raw is None:
        return None
    dur = row.get("audio_length")
    try:
        dur = float(dur) if dur is not None else None
    except (TypeError, ValueError):
        dur = None
    return {
        "text":     row.get("text", "") or "",
        "duration": dur,
        "sent_6":   PARLASPEECH_6_TO_CANON.get(s6_raw) if s6_raw else None,
        "sent_3":   PARLASPEECH_3_TO_CANON.get(s3_raw) if s3_raw else None,
    }


def _row_parlaspeech_matched(row: dict) -> dict | None:
    """ParlaSpeech-SI subsampled + duration/WPS-matched to ROG (flat schema).
    Used by `Pm` / `PmR_full` / `SPmR_full*` mixtures — the P actually fed into
    the fine-tune matrix, in contrast to the 735 k-row full ParlaSpeech above."""
    s6_raw = row.get("sentiment_6")
    s3_raw = row.get("label_3")
    if s6_raw is None and s3_raw is None:
        return None
    dur = row.get("duration")
    try:
        dur = float(dur) if dur is not None else None
    except (TypeError, ValueError):
        dur = None
    return {
        "text":     row.get("text", "") or "",
        "duration": dur,
        "sent_6":   PARLASPEECH_6_TO_CANON.get(s6_raw) if s6_raw else None,
        "sent_3":   s3_raw if s3_raw in LABELS_3 else None,
    }


def _rog_2s_filter(entry: dict) -> bool:
    """Chapter-4 R-mixture rule: keep rows with 2 <= duration <= 20 s."""
    d = entry.get("duration")
    return d is not None and 2.0 <= d <= 20.0


# test_source -> (jsonl path, row-normalizer, optional extra filter)
SLICES: list[tuple[str, str, callable, callable | None]] = [
    ("rog_dia_2s",        "data/rog_dialog_v2_instance.jsonl",             _row_rog,        _rog_2s_filter),
    ("rog_dia_full",      "data/rog_dialog_v2_instance.jsonl",             _row_rog,        None),
    ("rog_dia_full_asr",  "data/rog_dialog_v2_instance_ASR.jsonl",         _row_rog_asr,    None),
    ("parlasent_sl",      "data/parlasent_sl_instance.jsonl",              _row_parlasent,  None),
    ("parlaspeech_si",    "data/parlaspeech_v4_si_utterance_instance_full.jsonl",
                                                                           _row_parlaspeech, None),
    # The actually-trained-on P: subsampled + duration/WPS-matched to ROG scale.
    # `parlaspeech_si` above is the full pool (never flowed into the fine-tune);
    # `parlaspeech_si_matched_to_rog` is what the Pm / PmR_full / SPmR_full*
    # mixtures see.
    ("parlaspeech_si_matched_to_rog",
                          "data/parlaspeech_v4_si_matched_to_rog.jsonl",
                                                                           _row_parlaspeech_matched, None),
]


def _summarize(xs: list[float]) -> dict:
    if not xs:
        return {"min": None, "max": None, "mean": None, "median": None}
    return {
        "min":    min(xs),
        "max":    max(xs),
        "mean":   statistics.fmean(xs),
        "median": statistics.median(xs),
    }


def _collect(slice_name: str, path: Path, normalizer, extra_filter) -> dict:
    entries: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "test":
                continue
            e = normalizer(row)
            if e is None:
                continue
            if extra_filter is not None and not extra_filter(e):
                continue
            entries.append(e)
    wc = [len(e["text"].split()) for e in entries]
    durs = [e["duration"] for e in entries if e["duration"] is not None]
    dist_3 = Counter(e["sent_3"] for e in entries if e["sent_3"])
    dist_6 = Counter(e["sent_6"] for e in entries if e["sent_6"])
    return {
        "test_source":   slice_name,
        "n_instances":   len(entries),
        "total_words":   sum(wc),
        "words":         _summarize(wc),
        "duration_sec":  _summarize(durs) if durs else None,
        "dist_3cls":     dict(dist_3),
        "dist_6cls":     dict(dist_6),
    }


def _fmt_num(x, places=1):
    if x is None:
        return ""
    if isinstance(x, int):
        return f"{x}"
    return f"{x:.{places}f}"


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_source", "metric", "value"])
        for r in rows:
            name = r["test_source"]
            w.writerow([name, "n_instances",  r["n_instances"]])
            w.writerow([name, "total_words",  r["total_words"]])
            for k, v in r["words"].items():
                w.writerow([name, f"words_per_inst_{k}", _fmt_num(v, 2)])
            if r["duration_sec"] is not None:
                for k, v in r["duration_sec"].items():
                    w.writerow([name, f"duration_sec_{k}", _fmt_num(v, 3)])
            for label in LABELS_3:
                w.writerow([name, f"n_{label}_3cls", r["dist_3cls"].get(label, 0)])
            for label in LABELS_6:
                w.writerow([name, f"n_{label}_6cls", r["dist_6cls"].get(label, 0)])


def write_md(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "test_source", "n", "total_words",
        "words/inst (mean / med / min–max)",
        "duration s (mean / med / min–max)",
        "3cls (neg / neu / pos)",
        "6cls (pN / mN / nN / nP / mP / pP)",
    ]
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        w = r["words"]
        d = r["duration_sec"]
        words_cell = f"{_fmt_num(w['mean'],1)} / {_fmt_num(w['median'],1)} / {_fmt_num(w['min'])}–{_fmt_num(w['max'])}"
        dur_cell = (
            f"{_fmt_num(d['mean'],2)} / {_fmt_num(d['median'],2)} / "
            f"{_fmt_num(d['min'],2)}–{_fmt_num(d['max'],2)}"
            if d is not None else "—"
        )
        dist3 = r["dist_3cls"]
        n3 = r["n_instances"]
        cls3_cell = " / ".join(
            f"{dist3.get(l, 0)} ({dist3.get(l, 0)/n3:.1%})" if n3 else "0"
            for l in LABELS_3
        )
        dist6 = r["dist_6cls"]
        if sum(dist6.values()) > 0:
            cls6_cell = " / ".join(str(dist6.get(l, 0)) for l in LABELS_6)
        else:
            cls6_cell = "—"
        lines.append(
            f"| `{r['test_source']}` | {r['n_instances']} | {r['total_words']} | "
            f"{words_cell} | {dur_cell} | {cls3_cell} | {cls6_cell} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    rows: list[dict] = []
    for name, rel_path, normalizer, extra_filter in SLICES:
        p = ROOT / rel_path
        if not p.exists():
            print(f"[skip] {name}: {p} not found")
            continue
        print(f"[read] {name}: {p}")
        rows.append(_collect(name, p, normalizer, extra_filter))

    csv_path = args.out_dir / "corpus_stats.csv"
    md_path = args.out_dir / "corpus_stats.md"
    write_csv(rows, csv_path)
    write_md(rows, md_path)
    print(f"[write] {csv_path}")
    print(f"[write] {md_path}")

    for r in rows:
        wm = r["words"]["mean"]
        wm_s = f"{wm:.1f}" if wm is not None else "—"
        print(
            f"  {r['test_source']:>32s}  n={r['n_instances']:>6d}  "
            f"total_words={r['total_words']:>8d}  "
            f"words_mean={wm_s}"
        )


if __name__ == "__main__":
    main()

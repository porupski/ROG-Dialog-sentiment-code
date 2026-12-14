#!/usr/bin/env python3
"""Analyze the finished GaMS3-12B sweep against Flash + shipped XLM-R comparators.

Reads collected/collected_merged/{metrics.jsonl, models.jsonl} as the metric
source of truth (the collector is canonical — this script does NOT recompute
F1 / ρ). Walks runs_gams/ + runs/ for per-batch window diagnostics
(boundary flags, single-speaker counts, prompt-length stats) and joins them
onto the pivot by (eval, W bucket).

Output: runs_gams/_analysis_<YYYYMMDD>.md with
    * per-eval pivot:  rows = W bucket (iso, W10, W20, W30, W40, W40_prev),
      cols = (scheme × shot), cell = F1_3 primary · ρ_6 secondary
    * side-by-side vs Flash (same evals, from the same metrics.jsonl)
    * side-by-side vs xlm-r-rogsent-si + xlm-r-rogsent-ctx-si
    * boundary-flag / single-speaker / parse-failure table per cell

Assumes the pipeline (collector_01 → 02 → 04 → 03 → 05) has already run.
Driven by scripts/run_full_collect.sh.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# ------------------------------------------------------------- comparators
EVALS = [
    ("rog_dia_v2_full",     "FULLROG gold"),
    ("rog_dia_v2_full_asr", "FULLROG ASR"),
    ("rog_dia_v2_2s",       "FULLROG 2s"),
]
W_BUCKETS = ["iso", "W10", "W20", "W30", "W40", "W40_prev"]
SHIPPED = {
    "02b-parlasent-gold-e4-lr8e-6-s42-s42-82ddb4e7": "xlm-r-rogsent-si",
    "final-ctxw40-prev-sep-s42-s42-c6e61f4a":        "xlm-r-rogsent-ctx-si",
}


# ------------------------------------------------------------- loaders

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def w_bucket_for(meta):
    """Map a model row to its W bucket label. Returns None if not a text/ctx row."""
    cw = meta.get("context_words")
    causal = meta.get("causal")
    if cw in (None, 0):
        return "iso"
    if cw == 40 and causal:
        return "W40_prev"
    if cw in (10, 20, 30, 40):
        return f"W{cw}"
    return None


def is_gams(meta):
    if (meta.get("infra") or "") == "vllm-local":
        return True
    if (meta.get("chapter") or "") == "11_gams_text":
        return True
    mn = (meta.get("model_name") or "").lower()
    return mn.startswith("gams")


def is_flash_text(meta):
    return (
        (meta.get("infra") or "") == "openrouter"
        and (meta.get("model_name") or "") == "flash"
        and (meta.get("modality") or "text") == "text"
    )


# ------------------------------------------------------------- batch diagnostics

def scan_batch_metas(roots):
    """Return a dict keyed by (eval_canon, W bucket) → list of batch_meta dicts.

    Picks up both runs/batch_*GAMS*/ (original landing site) and runs_gams/batch_*/
    (post-move). Deduplicates by batch_id.
    """
    from collector_common import map_or_eval_tag_to_canon  # noqa: E402
    seen = {}
    for root in roots:
        if not root.exists():
            continue
        for bdir in sorted(root.glob("batch_*")):
            bm_path = bdir / "batch_meta.json"
            if not bm_path.exists():
                continue
            try:
                bm = json.loads(bm_path.read_text())
            except json.JSONDecodeError:
                continue
            if "GAMS" not in (bm.get("batch_id") or ""):
                continue
            bid = bm.get("batch_id")
            if bid in seen:
                continue
            seen[bid] = bm
    out = defaultdict(list)
    for bm in seen.values():
        eval_canon = map_or_eval_tag_to_canon(bm.get("eval_tag"), bm, {})
        W = bm.get("context_words_target") or 0
        causal = bool(bm.get("causal"))
        if W == 0:
            bucket = "iso"
        elif W == 40 and causal:
            bucket = "W40_prev"
        else:
            bucket = f"W{W}"
        out[(eval_canon, bucket)].append(bm)
    return out


# ------------------------------------------------------------- pivot building

def row_key(meta):
    """(bucket, scheme, shot) — the pivot cell coordinates. None if not pivotable."""
    bucket = w_bucket_for(meta)
    if bucket is None:
        return None
    scheme = meta.get("class_scheme")
    shot   = meta.get("shot_mode")
    if scheme not in ("3cls", "6cls") or shot not in ("0shot", "fshot"):
        return None
    return bucket, scheme, shot


def build_pivot(models_by_id, metrics_rows, predicate):
    """pivot[eval][bucket][(scheme,shot)] = {"F1_3": ..., "rho_6": ..., "n": ...,
    "model_id": ..., "n_instances": ..., "n_parsed_ok": ...}.
    When multiple models share the cell (e.g. duplicate re-runs), keep the
    one with largest n (then most recent ts_run).
    """
    pivot = {eval_canon: defaultdict(dict) for eval_canon, _ in EVALS}
    for m in metrics_rows:
        mid = m["model_id"]
        meta = models_by_id.get(mid, {})
        if not predicate(meta):
            continue
        rk = row_key(meta)
        if rk is None:
            continue
        bucket, scheme, shot = rk
        ev = m.get("eval")
        if ev not in pivot:
            continue
        cell_key = (scheme, shot)
        candidate = {
            "F1_3":        m.get("macro_f1_3"),
            "F1_6":        m.get("macro_f1_6"),
            "rho_3":       m.get("rho_3"),
            "rho_6":       m.get("rho_6"),
            "n":           m.get("n"),
            "model_id":    mid,
            "n_instances": meta.get("n_instances"),
            "n_parsed_ok": meta.get("n_parsed_ok"),
            "ts_run":      meta.get("ts_run") or "",
        }
        prev = pivot[ev][bucket].get(cell_key)
        if prev is None:
            pivot[ev][bucket][cell_key] = candidate
        else:
            # prefer larger n, then newer ts_run
            if (candidate["n"] or 0) > (prev["n"] or 0) or (
                (candidate["n"] or 0) == (prev["n"] or 0)
                and candidate["ts_run"] > prev["ts_run"]
            ):
                pivot[ev][bucket][cell_key] = candidate
    return pivot


# ------------------------------------------------------------- rendering

def fmt(v, d=3):
    if v is None:
        return "—"
    try:
        return f"{v:.{d}f}"
    except (TypeError, ValueError):
        return str(v)


def render_eval_pivot(pivot_ev, title, bucket_order=W_BUCKETS):
    """Return markdown table lines for one eval of one model family's pivot.
    Columns: (3cls-0shot, 3cls-fshot, 6cls-0shot, 6cls-fshot).
    Each cell: F1_3 (ρ_6) — F1_3 on the 3cls row, ρ_6 on the 6cls row.
    """
    cols = [("3cls", "0shot"), ("3cls", "fshot"),
            ("6cls", "0shot"), ("6cls", "fshot")]
    out = [f"### {title}", ""]
    out.append("| W | 3cls-0shot F1_3 / ρ_3 | 3cls-fshot F1_3 / ρ_3 "
               "| 6cls-0shot F1_6 / ρ_6 | 6cls-fshot F1_6 / ρ_6 |")
    out.append("|---|---:|---:|---:|---:|")
    for bucket in bucket_order:
        if bucket not in pivot_ev:
            continue
        cells = pivot_ev[bucket]
        row = [bucket]
        for (scheme, shot) in cols:
            c = cells.get((scheme, shot))
            if c is None:
                row.append("—")
                continue
            if scheme == "3cls":
                primary = c.get("F1_3")
                secondary = c.get("rho_3")
            else:
                primary = c.get("F1_6")
                secondary = c.get("rho_6")
            row.append(f"{fmt(primary)} / {fmt(secondary)}")
        out.append("| " + " | ".join(row) + " |")
    out.append("")
    return out


def render_shipped(metrics_rows, models_by_id):
    """Shipped XLM-R comparators — one row per (shipped model, eval)."""
    out = ["## Shipped XLM-R comparators", ""]
    out.append("| model | eval | n | F1_3 | ρ_3 | F1_6 | ρ_6 |")
    out.append("|---|---|---:|---:|---:|---:|---:|")
    by_eval = defaultdict(dict)
    for m in metrics_rows:
        mid = m.get("model_id")
        if mid in SHIPPED:
            by_eval[m.get("eval")][mid] = m
    for eval_canon, eval_label in EVALS:
        for mid, label in SHIPPED.items():
            m = by_eval.get(eval_canon, {}).get(mid)
            if m is None:
                out.append(f"| {label} | {eval_label} | — | — | — | — | — |")
                continue
            out.append(
                f"| {label} | {eval_label} | {m.get('n') or '—'} "
                f"| {fmt(m.get('macro_f1_3'))} | {fmt(m.get('rho_3'))} "
                f"| {fmt(m.get('macro_f1_6'))} | {fmt(m.get('rho_6'))} |"
            )
    out.append("")
    return out


def render_diagnostics(gams_pivot, batch_metas_by_cell):
    """Per-cell diagnostics joined on (eval, W bucket).
    Window stats are per batch, independent of scheme/shot."""
    out = ["## Window + parse diagnostics (per eval × W bucket)", ""]
    out.append(
        "`boundary_flag` counts come from the batch_meta of the GaMS run that "
        "produced the cell — the window construction is identical across "
        "scheme/shot, so this is per (eval × W). `parse_rate` is the min "
        "parsed/declared ratio across the cell's four (scheme, shot) rows."
    )
    out.append("")
    out.append("| eval | W | n_targets | boundary_flag | single-spk | "
               "prev avg wc | next avg wc | min parse_rate |")
    out.append("|---|---|---:|---|---:|---:|---:|---:|")
    for eval_canon, eval_label in EVALS:
        for bucket in W_BUCKETS:
            batches = batch_metas_by_cell.get((eval_canon, bucket), [])
            cells = gams_pivot.get(eval_canon, {}).get(bucket, {})
            if not batches and not cells:
                continue
            bm = batches[0] if batches else None
            n_t = bm.get("n_subset") if bm else None
            flags = bm.get("boundary_flags_full_subset") if bm else {}
            n_ss = bm.get("n_single_speaker_windows") if bm else None
            wcs = (bm.get("word_count_stats") or {}) if bm else {}
            prev_avg = wcs.get("prev_avg")
            next_avg = wcs.get("next_avg")
            min_pr = None
            for c in cells.values():
                n_inst = c.get("n_instances") or 0
                n_parsed = c.get("n_parsed_ok") or 0
                if n_inst:
                    pr = n_parsed / n_inst
                    min_pr = pr if min_pr is None else min(min_pr, pr)
            flag_str = ("; ".join(f"{k}:{v}" for k, v in sorted(flags.items()))
                        if flags else ("—" if bucket == "iso" else "—"))
            out.append(
                f"| {eval_label} | {bucket} | {n_t or '—'} | {flag_str} | "
                f"{n_ss if n_ss is not None else '—'} | "
                f"{prev_avg if prev_avg is not None else '—'} | "
                f"{next_avg if next_avg is not None else '—'} | "
                f"{fmt(min_pr)} |"
            )
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collected", default="collected/collected_merged")
    ap.add_argument("--out", default=None, help="output path (default: runs_gams/_analysis_<YYYYMMDD>.md)")
    args = ap.parse_args()

    # Make collector_common importable (map_or_eval_tag_to_canon used in scan_batch_metas)
    sys.path.insert(0, str(ROOT / "scripts"))

    coll = Path(args.collected)
    if not coll.is_absolute():
        coll = ROOT / coll
    models_path = coll / "models.jsonl"
    metrics_path = coll / "metrics.jsonl"
    for p in (models_path, metrics_path):
        if not p.exists():
            sys.exit(f"missing {p} — did collector_02/04/05 run?")

    models_by_id = {m["model_id"]: m for m in load_jsonl(models_path)}
    metrics_rows = list(load_jsonl(metrics_path))

    gams_pivot  = build_pivot(models_by_id, metrics_rows, is_gams)
    flash_pivot = build_pivot(models_by_id, metrics_rows, is_flash_text)

    n_gams_cells = sum(len(b) for ev in gams_pivot.values() for b in ev.values())
    if n_gams_cells == 0:
        print("warn: no GaMS cells found in metrics.jsonl — "
              "check infra=='vllm-local' / chapter='11_gams_text'",
              file=sys.stderr)

    batch_metas_by_cell = scan_batch_metas([ROOT / "runs_gams", ROOT / "runs"])

    stamp = datetime.now().strftime("%Y%m%d")
    out_path = Path(args.out) if args.out else (ROOT / "runs_gams" / f"_analysis_{stamp}.md")
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append(f"# GaMS3-12B sweep analysis — {stamp}")
    lines.append("")
    lines.append(f"Source: `{coll.relative_to(ROOT) if coll.is_relative_to(ROOT) else coll}/"
                 f"metrics.jsonl` + `models.jsonl`. "
                 f"{n_gams_cells} GaMS (eval × W × scheme × shot) cells; "
                 f"{len(batch_metas_by_cell)} distinct (eval, W) batches in runs_gams/+runs/.")
    lines.append("")
    lines.append("Cells: primary = F1 at the scheme (F1_3 for 3cls, F1_6 for 6cls); "
                 "secondary = Spearman ρ at the scheme. The collector is canonical — "
                 "no metrics recomputed here.")
    lines.append("")

    # GaMS pivots
    lines.append("## GaMS3-12B — per eval")
    lines.append("")
    for eval_canon, eval_label in EVALS:
        lines.extend(render_eval_pivot(gams_pivot.get(eval_canon, {}),
                                       f"{eval_label} (`{eval_canon}`)"))

    # Flash pivots
    lines.append("## OR-Flash (text) — per eval  [comparator]")
    lines.append("")
    lines.append("Flash n is expected to be 2233 (ROG gold/ASR) or 434 (2s) once the "
                 "post-patch re-ingest lands. n=3 rows below are pre-fix TEST batches "
                 "— rerun collector_02_ingest after rsync to refresh.")
    lines.append("")
    for eval_canon, eval_label in EVALS:
        lines.extend(render_eval_pivot(flash_pivot.get(eval_canon, {}),
                                       f"{eval_label} (`{eval_canon}`)"))

    # Shipped XLM-R
    lines.extend(render_shipped(metrics_rows, models_by_id))

    # Diagnostics
    lines.extend(render_diagnostics(gams_pivot, batch_metas_by_cell))

    out_path.write_text("\n".join(lines) + "\n")
    rel = out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path
    print(f"wrote {rel}", file=sys.stderr)


if __name__ == "__main__":
    main()

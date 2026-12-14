#!/usr/bin/env python3
"""Compute per-(model_id, eval) metrics from a merged collected/ tree.

Writes two files:

    metrics.jsonl    one row per (model_id, eval) with all metrics
    metrics.md       one markdown table per eval, models ranked by ρ_3

Metrics per row:
    n            instances scored
    rho_3        Spearman ρ on the 3-class ordinal (0=neg, 1=neu, 2=pos)
    macro_f1_3   macro F1 across {negative, neutral, positive}
    rho_6        Spearman ρ on the 6-class ordinal (0..5)   — where applicable
    macro_f1_6   macro F1 across the 6 raw class names       — where applicable
    rho_scalar   Spearman ρ on the raw predicted scalar vs gold scalar
                 (local-FT rows only — OR probe rows don't emit a scalar)
    ordinal_mae  mean |round(pred) − round(gold)|            — scalar rows only

"Where applicable" = the rows carry a gold_6cls / pred_6cls label. OR
probes run with `--class-scheme 3cls` only emit 3-class predictions, so
rho_6 / F1_6 stay null for those models.

Ordering & grouping: this script writes ALL models x ALL evals. It does
NOT bucket models into "sweep / backbone grid / final" tables — that is
the job of a downstream render script that filters metrics.jsonl by the
task you want.

Usage:
    python scripts/collector_05_metrics.py \\
        --collected collected/collected_merged \\
        [--include-aux] [--md-top-n 50]
"""
import argparse
import json
import os
import sys
import warnings
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collector_common import EVAL_FILES  # noqa: E402

try:
    from scipy.stats import spearmanr, ConstantInputWarning
    from sklearn.metrics import f1_score
except ImportError as e:
    sys.exit(f"needs scipy + scikit-learn: {e}")

# Degenerate collapse (all-neutral predictions) is expected for broken probes;
# spearmanr's ConstantInputWarning is noise. We already guard against the NaN
# result in _spearman_safe.
warnings.filterwarnings("ignore", category=ConstantInputWarning)


# ---- label canon

_6_TO_3 = {0: "negative", 1: "negative", 2: "neutral",
           3: "neutral",  4: "positive", 5: "positive"}
_6CLS_NAMES = ["Negative", "mixedNegative", "neutralNegative",
               "neutralPositive", "mixedPositive", "Positive"]
_3CLS_ORDER = ["negative", "neutral", "positive"]

# OR probe class-scheme=3cls writes gold_sent3 as "negative"|"neutral"|"positive"
# but some older dumps may use uppercase; be permissive.
_STR3_ALIASES = {"negative": "negative", "neg": "negative",
                 "neutral": "neutral", "neu": "neutral",
                 "positive": "positive", "pos": "positive"}


def _norm_str3(v):
    if v is None:
        return None
    if isinstance(v, str):
        return _STR3_ALIASES.get(v.strip().lower())
    return None


def _to_int6(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(round(max(0.0, min(5.0, float(v)))))
    if isinstance(v, str) and v in _6CLS_NAMES:
        return _6CLS_NAMES.index(v)
    return None


def _to_int3(v6=None, s3=None):
    """Prefer a direct 3-class string if we have it; else collapse from 6-class int."""
    s = _norm_str3(s3)
    if s:
        return _3CLS_ORDER.index(s)
    i6 = _to_int6(v6)
    if i6 is not None:
        return _3CLS_ORDER.index(_6_TO_3[i6])
    return None


def _spearman_safe(a, b):
    if len(a) < 3:
        return None
    rho, _ = spearmanr(a, b)
    return float(rho) if rho == rho else None   # NaN guard


# ---- the metric computation --------------------------------------------------

def compute_metrics(rows):
    gold_s, pred_s = [], []
    gold_i6, pred_i6 = [], []
    gold_i3, pred_i3 = [], []
    gold_str6, pred_str6 = [], []
    gold_str3, pred_str3 = [], []

    for r in rows:
        gs, ps = r.get("gold_scalar"), r.get("pred_scalar")
        if gs is not None and ps is not None:
            try:
                gold_s.append(float(gs)); pred_s.append(float(ps))
            except (TypeError, ValueError):
                pass

        g6_str, p6_str = r.get("gold_6cls"), r.get("pred_6cls")
        if g6_str in _6CLS_NAMES and p6_str in _6CLS_NAMES:
            gold_str6.append(g6_str); pred_str6.append(p6_str)
        gi6 = _to_int6(gs if gs is not None else g6_str)
        pi6 = _to_int6(ps if ps is not None else p6_str)
        if gi6 is not None and pi6 is not None:
            gold_i6.append(gi6); pred_i6.append(pi6)

        g3_str, p3_str = r.get("gold_3cls"), r.get("pred_3cls")
        gs3 = _norm_str3(g3_str)
        ps3 = _norm_str3(p3_str)
        if gs3 and ps3:
            gold_str3.append(gs3); pred_str3.append(ps3)
        gi3 = _to_int3(v6=(gs if gs is not None else g6_str), s3=g3_str)
        pi3 = _to_int3(v6=(ps if ps is not None else p6_str), s3=p3_str)
        if gi3 is not None and pi3 is not None:
            gold_i3.append(gi3); pred_i3.append(pi3)

    out = {"n": max(len(gold_str3), len(gold_i3), len(gold_s), 0)}
    if gold_str3:
        out["macro_f1_3"] = float(f1_score(gold_str3, pred_str3, average="macro",
                                           labels=_3CLS_ORDER, zero_division=0))
    if gold_str6:
        out["macro_f1_6"] = float(f1_score(gold_str6, pred_str6, average="macro",
                                           labels=_6CLS_NAMES, zero_division=0))
    out["rho_3"] = _spearman_safe(gold_i3, pred_i3) if gold_i3 else None
    out["rho_6"] = _spearman_safe(gold_i6, pred_i6) if gold_i6 else None
    if gold_s and pred_s:
        out["rho_scalar"] = _spearman_safe(gold_s, pred_s)
        out["ordinal_mae"] = sum(abs(round(g) - round(p))
                                 for g, p in zip(gold_s, pred_s)) / len(gold_s)
    return out


# ---- main --------------------------------------------------------------------

def _fmt(v, d=3, dash="—"):
    return f"{v:.{d}f}" if v is not None else dash


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collected", default="collected/collected_merged")
    ap.add_argument("--out-jsonl", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--include-aux", action="store_true",
                    help="also compute metrics for _aux files (big)")
    ap.add_argument("--md-top-n", type=int, default=0,
                    help="truncate each eval's markdown table to top-N by ρ_3 "
                         "(default 0 = no truncation)")
    ap.add_argument("--keep-all", action="store_true",
                    help="emit rows with n=0 too (crashed / stub / stopped "
                         "runs). Default is to drop them from metrics.md and "
                         "metrics.jsonl; totals are still logged.")
    args = ap.parse_args()

    out_jsonl = args.out_jsonl or os.path.join(args.collected, "metrics.jsonl")
    out_md    = args.out_md    or os.path.join(args.collected, "metrics.md")

    # Load models (for later annotation in md — family / seed / chapter)
    models = {}
    with open(os.path.join(args.collected, "models.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                m = json.loads(line)
                models[m["model_id"]] = m

    rows_out = []

    with open(out_md, "w", encoding="utf-8") as md:
        md.write("# Collected metrics\n\n")
        md.write(f"Source: `{args.collected}`\n\n")
        md.write(
            "Columns: **n** = instances scored, **ρ_3** = Spearman ρ on the "
            "3-class ordinal, **F1_3** = macro F1 across {neg, neu, pos}, "
            "**ρ_6** = Spearman ρ on the 6-class ordinal, **F1_6** = macro F1 "
            "across the 6 raw class names, **MAE_ord** = mean "
            "|round(gold) − round(pred)|. ρ_6 / F1_6 blank when the model only "
            "produced 3-class predictions (e.g. OR probes run with "
            "`--class-scheme 3cls`).\n\n"
        )
        md.write("Models ranked by ρ_3 (ties broken by F1_3, then n).\n\n")

        for canon, rel in EVAL_FILES.items():
            if not args.include_aux and rel.startswith("collected/_aux"):
                continue
            path = os.path.join(args.collected, os.path.relpath(rel, "collected"))
            if not os.path.exists(path):
                continue

            by_model = defaultdict(list)
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    mid = r.get("model_id")
                    if mid:
                        by_model[mid].append(r)

            table = []
            n_total = n_empty = 0
            for mid, rows in by_model.items():
                metrics = compute_metrics(rows)
                row = {"model_id": mid, "eval": canon, **metrics}
                n_total += 1
                if (row.get("n") or 0) == 0:
                    n_empty += 1
                    if not args.keep_all:
                        continue
                rows_out.append(row)
                table.append(row)
            by_model.clear()

            table.sort(key=lambda r: (
                -(r.get("rho_3") if r.get("rho_3") is not None else -2),
                -(r.get("macro_f1_3") or 0.0),
                -(r.get("n") or 0),
            ))

            truncated = args.md_top_n and len(table) > args.md_top_n
            shown = table[:args.md_top_n] if truncated else table

            drop_note = (f" (dropped {n_empty} empty)"
                         if n_empty and not args.keep_all else "")
            print(f"  {canon}: {n_total} models total, {n_empty} empty"
                  f"{'' if args.keep_all else ' → dropped'}", file=sys.stderr)

            md.write(f"## `{canon}` — {len(table)} models")
            if truncated:
                md.write(f"  (showing top {args.md_top_n})")
            if drop_note:
                md.write(f"  ·  {n_empty}/{n_total} with n=0 hidden "
                         f"(pass `--keep-all` to show)")
            md.write("\n\n")
            md.write("| rank | model_id | chapter | n | ρ_3 | F1_3 | ρ_6 | F1_6 | MAE_ord |\n")
            md.write("|---:|---|---|---:|---:|---:|---:|---:|---:|\n")
            for i, r in enumerate(shown, 1):
                mm = models.get(r["model_id"], {})
                ch = mm.get("chapter") or "—"
                md.write(f"| {i} | `{r['model_id']}` | {ch} | {r['n']} | "
                         f"{_fmt(r.get('rho_3'))} | {_fmt(r.get('macro_f1_3'))} | "
                         f"{_fmt(r.get('rho_6'))} | {_fmt(r.get('macro_f1_6'))} | "
                         f"{_fmt(r.get('ordinal_mae'))} |\n")
            md.write("\n")

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, default=str) + "\n")

    print(f"wrote {out_md}        ({sum(1 for _ in open(out_md))} lines)", file=sys.stderr)
    print(f"wrote {out_jsonl}  ({len(rows_out)} (model, eval) rows)", file=sys.stderr)


if __name__ == "__main__":
    main()

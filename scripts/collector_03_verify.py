#!/usr/bin/env python3
"""Sanity-check the collected JSONLs.

Reloads `collected/models.jsonl` + each `collected/results_<eval>.jsonl`,
recomputes macro_F1_3 and Spearman ρ per (model_id, eval), and diffs
against the metric the original `summary.json` / `batch_results.json`
claimed. Any non-zero diff indicates either a bug in the collector or
drift between original run metadata and current prediction content —
both worth knowing before we nuke the source folders.

Output:
    collected/_verify_report.csv   (one row per (model, eval, metric))
    collected/_verify_issues.csv   (subset: rows with |diff| > tol)

Non-zero exit code if any issue found.

Usage:
    python scripts/collector_03_verify.py [--tol 0.001]
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collector_common import EVAL_FILES, MODELS_FILE  # noqa: E402

try:
    from scipy.stats import spearmanr
    import numpy as np
    from sklearn.metrics import f1_score
except ImportError as e:
    sys.exit(f"needs scipy / numpy / scikit-learn: {e}")

_6_TO_3 = {0: "negative", 1: "negative", 2: "neutral",
           3: "neutral", 4: "positive", 5: "positive"}


def _collapse_3(scalar):
    if scalar is None:
        return None
    cls6 = max(0, min(5, int(round(float(scalar)))))
    return _6_TO_3[cls6]


def _metrics(rows):
    """Compute macro_F1_3 and spearman from a list of (gold_scalar, pred_scalar) rows.
    Falls back to gold_3cls / pred_3cls when scalar is absent."""
    gold3, pred3, gs, ps = [], [], [], []
    for r in rows:
        g = r.get("gold_scalar")
        p = r.get("pred_scalar")
        if g is not None and p is not None:
            gs.append(float(g))
            ps.append(float(p))
            gold3.append(_collapse_3(g))
            pred3.append(_collapse_3(p))
        else:
            g3 = r.get("gold_3cls")
            p3 = r.get("pred_3cls")
            if g3 and p3:
                gold3.append(g3)
                pred3.append(p3)
    out = {"n": len(gold3)}
    if gold3 and pred3:
        out["macro_f1_3"] = float(f1_score(
            gold3, pred3, average="macro",
            labels=["negative", "neutral", "positive"],
            zero_division=0,
        ))
    if len(gs) >= 3:
        rho, _ = spearmanr(gs, ps)
        out["spearman"] = float(rho) if rho == rho else None  # NaN guard
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collected", default="collected")
    ap.add_argument("--tol", type=float, default=0.001)
    ap.add_argument("--include-aux", action="store_true",
                    help="also verify the _aux/ files (big: parlaspeech_si_full is ~11M rows)")
    args = ap.parse_args()

    models_path = os.path.join(args.collected, os.path.basename(MODELS_FILE))
    with open(models_path, encoding="utf-8") as f:
        models = {json.loads(l)["model_id"]: json.loads(l) for l in f if l.strip()}

    out_rows = []
    issues = []

    # Process one eval file at a time — accumulate per-model rows in a local
    # dict, compute metrics, drop the dict before moving to the next eval.
    # Keeps peak memory bounded to the biggest *single* eval file.
    for canon, rel in EVAL_FILES.items():
        if not args.include_aux and rel.startswith("collected/_aux"):
            continue
        path = os.path.join(args.collected, os.path.relpath(rel, "collected"))
        if not os.path.exists(path):
            continue

        by_model = defaultdict(list)
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                mid = r.get("model_id")
                if not mid:
                    continue
                by_model[mid].append(r)

        print(f"  {canon}: {len(by_model)} models, {sum(len(v) for v in by_model.values())} rows",
              file=sys.stderr)

        for mid, rows in by_model.items():
            claim = (models.get(mid, {}).get("metric_claim") or {}).get(canon) or {}
            computed = _metrics(rows)
            for metric in ("macro_f1_3", "spearman"):
                v_claim = claim.get(metric)
                v_comp = computed.get(metric)
                diff = None
                if v_claim is not None and v_comp is not None:
                    diff = v_comp - v_claim
                row = {
                    "model_id": mid,
                    "eval":     canon,
                    "metric":   metric,
                    "n_claim":  claim.get("n"),
                    "n_comp":   computed.get("n"),
                    "v_claim":  v_claim,
                    "v_comp":   v_comp,
                    "diff":     diff,
                }
                out_rows.append(row)
                if diff is not None and abs(diff) > args.tol:
                    issues.append(row)

        by_model.clear()  # free memory before next eval

    report_path = os.path.join(args.collected, "_verify_report.csv")
    issues_path = os.path.join(args.collected, "_verify_issues.csv")
    fields = ["model_id", "eval", "metric", "n_claim", "n_comp", "v_claim", "v_comp", "diff"]
    for path, rows in [(report_path, out_rows), (issues_path, issues)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    print(f"wrote {report_path}  ({len(out_rows)} rows)", file=sys.stderr)
    print(f"wrote {issues_path}  ({len(issues)} issues over tol={args.tol})",
          file=sys.stderr)
    sys.exit(1 if issues else 0)


if __name__ == "__main__":
    main()

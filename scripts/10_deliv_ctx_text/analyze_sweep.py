#!/usr/bin/env python3
"""Condense a runs_10/sweep_<stamp>/ into a summary comparing the SEP-context
cells against the W=0 baseline and the [SPK*] W>0 cells from the 8_deliv sweep 3.

Input:  runs_10/sweep_<stamp>/
          07_parlasent_GOLD_ctxw10_sep_e4_lr8e-6_s42/summary.json
          07_parlasent_GOLD_ctxw20_sep_e4_lr8e-6_s42/summary.json
          07_parlasent_GOLD_ctxw30_sep_e4_lr8e-6_s42/summary.json

Optional comparison inputs:
  --baseline-dir  runs_8/sweep_<stamp>/04_parlasent_GOLD_e4_lr8e-6_s42
                  (W=0 champion from 8_deliv sweep 2)
  --spk-sweep-dir runs_8/sweep_<stamp>                 (8_deliv sweep 3 root)

Output: runs_10/sweep_<stamp>/_report/
          summary.md               verdict + table + what-to-do-next
          matrix_long.csv          one row per cell × eval set × metric
          matrix_f1_3_pivot.csv    rows=cell, cols=eval set, F1_3 only
          matrix_spearman_pivot.csv  same, Spearman only

Usage:
  python3 scripts/10_deliv_ctx_text/analyze_sweep.py runs_10/sweep_20261208_120000
  python3 scripts/10_deliv_ctx_text/analyze_sweep.py <dir> \\
      --baseline-dir runs_8/sweep_20261201_133407/04_parlasent_GOLD_e4_lr8e-6_s42 \\
      --spk-sweep-dir runs_8/sweep_20261204_104200
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

EVAL_SETS_ORDER = [
    "rog_dia_full", "rog_dia_2s", "rog_dia_full_asr",
    "parlasent_sl", "parlaspeech_matched",
]
EVAL_SET_SHORT = {
    "rog_dia_full":        "ROG-gold-full",
    "rog_dia_2s":          "ROG-gold-2s",
    "rog_dia_full_asr":    "ROG-asr-full",
    "parlasent_sl":        "ParlaSent-test",
    "parlaspeech_matched": "ParlaSpeech-matched",
}
METRICS = ["macro_f1_3cls", "spearman"]
METRIC_SHORT = {"macro_f1_3cls": "F1_3", "spearman": "ρ"}


def _load_summary(d: Path):
    s = d / "summary.json"
    if not s.exists():
        return None
    try:
        return json.loads(s.read_text())
    except Exception as e:
        print(f"  [warn] {s}: unparseable ({e!r})", file=sys.stderr)
        return None


def _scan_cells(sweep_dir: Path, name_filter=None):
    cells = []
    if not sweep_dir.exists():
        return cells
    for d in sorted(sweep_dir.iterdir()):
        if not d.is_dir():
            continue
        if name_filter and not name_filter(d.name):
            continue
        summary = _load_summary(d)
        if summary is None:
            continue
        cells.append({"dir": d, "tag": summary.get("run_tag") or d.name, "summary": summary})
    return cells


def _resolved_alias(summary):
    """Map display source name -> actual key in summary.metrics_by_test.

    CTX_EVAL_OVERRIDES swaps e.g. `rog_dia_full` -> `rog_dia_full_ctxw20_sep`
    at eval time, so the metrics are stored under the resolved name while the
    report wants the display name. Pair cfg.eval_sources with resolved_eval_sources
    to recover the mapping. Pre-override summaries (no resolved_eval_sources
    field) fall through to identity."""
    cfg_sources = summary.get("config", {}).get("eval_sources", []) or []
    resolved = summary.get("resolved_eval_sources") or cfg_sources
    if len(cfg_sources) == len(resolved):
        return dict(zip(cfg_sources, resolved))
    return {}


def _metric(summary, src, metric):
    alias = _resolved_alias(summary)
    actual = alias.get(src, src)
    return summary.get("metrics_by_test", {}).get(actual, {}).get(metric)


def _fmt(v):
    return "—" if v is None else f"{v:.3f}"


def _fmt_delta(v, base):
    if v is None or base is None:
        return "—"
    return f"{v - base:+.3f}"


def _cells_to_rows(cells, kind):
    out = []
    for c in cells:
        for src in EVAL_SETS_ORDER:
            for m in METRICS:
                out.append({
                    "kind": kind,
                    "tag": c["tag"],
                    "eval_set": src,
                    "metric": m,
                    "value": _metric(c["summary"], src, m),
                })
    return out


def _write_long_csv(path, long_rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "tag", "eval_set", "metric", "value"])
        w.writeheader()
        for r in long_rows:
            w.writerow(r)


def _write_pivot_csv(path, cells_in_order, metric):
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["cell"] + [EVAL_SET_SHORT[s] for s in EVAL_SETS_ORDER]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for kind, tag, summary in cells_in_order:
            row = [f"{kind}:{tag}"]
            for src in EVAL_SETS_ORDER:
                v = _metric(summary, src, metric)
                row.append("" if v is None else f"{v:.4f}")
            w.writerow(row)


def _verdict(sep_cells, baseline_summary):
    """Return (verdict_text, hypothesis_confirmed_bool)."""
    if baseline_summary is None:
        return ("No W=0 baseline provided (`--baseline-dir`); cannot auto-check "
                "the handover criteria. Inspect the F1_3 and ρ table manually."), False

    base_f1_asr = _metric(baseline_summary, "rog_dia_full_asr", "macro_f1_3cls")
    base_rho_parla = _metric(baseline_summary, "parlasent_sl", "spearman")

    # Criterion A: F1_3 on ROG-asr-full stops decreasing with W.
    asr_series = [(c["tag"], _metric(c["summary"], "rog_dia_full_asr", "macro_f1_3cls"))
                  for c in sep_cells]
    asr_ok = any(v is not None and base_f1_asr is not None and v >= base_f1_asr
                 for _, v in asr_series)

    # Criterion B: ρ on ParlaSent lift survives.
    rho_series = [(c["tag"], _metric(c["summary"], "parlasent_sl", "spearman"))
                  for c in sep_cells]
    rho_ok = any(v is not None and base_rho_parla is not None and v > base_rho_parla
                 for _, v in rho_series)

    parts = []
    parts.append(f"W=0 baseline: F1_3 on ROG-asr-full = {_fmt(base_f1_asr)}, "
                 f"ρ on ParlaSent = {_fmt(base_rho_parla)}.")
    parts.append("Criterion A (F1_3 on ROG-asr-full ≥ baseline for ≥1 W): "
                 f"{'PASS' if asr_ok else 'FAIL'}.")
    parts.append("Criterion B (ρ on ParlaSent > baseline for ≥1 W):           "
                 f"{'PASS' if rho_ok else 'FAIL'}.")

    confirmed = asr_ok and rho_ok
    if confirmed:
        parts.append("Hypothesis CONFIRMED — the [SPK*]/[TARGET] markers were the "
                     "problem. Pick the best W, noise-bar across seeds, publish a "
                     "CTX checkpoint alongside the headline W=0 model.")
    elif asr_ok or rho_ok:
        parts.append("Hypothesis PARTIALLY confirmed — one criterion passed. Inspect "
                     "per-cell numbers; if the lift is small the context direction may "
                     "still be dead for this data scale.")
    else:
        parts.append("Hypothesis REJECTED — SEP rendering did not rescue F1_3 or ρ. "
                     "Close out the context direction; W=0 is the headline.")
    return "\n".join(parts), confirmed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sweep_dir", help="runs_10/sweep_<stamp>/ containing the SEP cells.")
    ap.add_argument("--baseline-dir", default=None,
                    help="W=0 baseline summary.json dir "
                         "(e.g. runs_8/sweep_<stamp>/04_parlasent_GOLD_e4_lr8e-6_s42).")
    ap.add_argument("--spk-sweep-dir", default=None,
                    help="8_deliv sweep 3 root for the [SPK*] W>0 comparison cells.")
    args = ap.parse_args()

    sweep_dir = Path(args.sweep_dir).resolve()
    if not sweep_dir.exists():
        raise SystemExit(f"missing sweep dir: {sweep_dir}")

    sep_cells = _scan_cells(sweep_dir, name_filter=lambda n: "_sep_" in n)
    if not sep_cells:
        raise SystemExit(f"no SEP cells found under {sweep_dir}")

    baseline_summary = None
    if args.baseline_dir:
        baseline_summary = _load_summary(Path(args.baseline_dir).resolve())
        if baseline_summary is None:
            print(f"[warn] could not load baseline summary from {args.baseline_dir}",
                  file=sys.stderr)

    spk_cells = []
    if args.spk_sweep_dir:
        spk_cells = _scan_cells(Path(args.spk_sweep_dir).resolve(),
                                name_filter=lambda n: n.startswith("06_") and "_ctxw" in n)

    # Long CSV.
    report = sweep_dir / "_report"
    report.mkdir(parents=True, exist_ok=True)
    long_rows = []
    long_rows.extend(_cells_to_rows(sep_cells, "SEP"))
    if baseline_summary is not None:
        long_rows.extend([{
            "kind": "BASELINE_W0", "tag": baseline_summary.get("run_tag", "W=0"),
            "eval_set": src, "metric": m,
            "value": _metric(baseline_summary, src, m),
        } for src in EVAL_SETS_ORDER for m in METRICS])
    long_rows.extend(_cells_to_rows(spk_cells, "SPK"))
    _write_long_csv(report / "matrix_long.csv", long_rows)

    cells_in_order = []
    if baseline_summary is not None:
        cells_in_order.append(("BASELINE_W0", baseline_summary.get("run_tag", "W=0"),
                               baseline_summary))
    for c in spk_cells:
        cells_in_order.append(("SPK", c["tag"], c["summary"]))
    for c in sep_cells:
        cells_in_order.append(("SEP", c["tag"], c["summary"]))

    _write_pivot_csv(report / "matrix_f1_3_pivot.csv", cells_in_order, "macro_f1_3cls")
    _write_pivot_csv(report / "matrix_spearman_pivot.csv", cells_in_order, "spearman")

    # summary.md
    lines = []
    lines.append(f"# SEP-context sweep report — `{sweep_dir.name}`")
    lines.append("")
    verdict_text, _ = _verdict(sep_cells, baseline_summary)
    lines.append("## Verdict")
    lines.append("")
    lines.append(verdict_text)
    lines.append("")

    lines.append("## F1_3 (macro, 3-class)")
    lines.append("")
    lines.append("| cell | " + " | ".join(EVAL_SET_SHORT[s] for s in EVAL_SETS_ORDER) + " |")
    lines.append("|---" * (len(EVAL_SETS_ORDER) + 1) + "|")
    for kind, tag, summary in cells_in_order:
        cells_row = []
        for src in EVAL_SETS_ORDER:
            v = _metric(summary, src, "macro_f1_3cls")
            base_v = _metric(baseline_summary, src, "macro_f1_3cls") if baseline_summary else None
            delta = "" if kind == "BASELINE_W0" or baseline_summary is None \
                else f" ({_fmt_delta(v, base_v)})"
            cells_row.append(_fmt(v) + delta)
        lines.append(f"| `{kind}` {tag} | " + " | ".join(cells_row) + " |")
    lines.append("")

    lines.append("## Spearman ρ")
    lines.append("")
    lines.append("| cell | " + " | ".join(EVAL_SET_SHORT[s] for s in EVAL_SETS_ORDER) + " |")
    lines.append("|---" * (len(EVAL_SETS_ORDER) + 1) + "|")
    for kind, tag, summary in cells_in_order:
        cells_row = []
        for src in EVAL_SETS_ORDER:
            v = _metric(summary, src, "spearman")
            base_v = _metric(baseline_summary, src, "spearman") if baseline_summary else None
            delta = "" if kind == "BASELINE_W0" or baseline_summary is None \
                else f" ({_fmt_delta(v, base_v)})"
            cells_row.append(_fmt(v) + delta)
        lines.append(f"| `{kind}` {tag} | " + " | ".join(cells_row) + " |")
    lines.append("")

    lines.append("## Next steps")
    lines.append("")
    lines.append("- If confirmed: pick champion W → noise-bar across seeds (1337, 2024) "
                 "→ `--keep-model` run → publish as `xlm-r-rogsent-si-ctx` under "
                 "`published_models/` using the same card template.")
    lines.append("- If rejected: update `published_models/xlm-r-rogsent-si/README.md` "
                 "context-ablation section with the SEP numbers (negative result), "
                 "close the context direction, and move on.")

    (report / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {report.relative_to(sweep_dir.parent.parent)}/summary.md")
    print(f"wrote {report.relative_to(sweep_dir.parent.parent)}/matrix_long.csv")
    print(f"wrote {report.relative_to(sweep_dir.parent.parent)}/matrix_f1_3_pivot.csv")
    print(f"wrote {report.relative_to(sweep_dir.parent.parent)}/matrix_spearman_pivot.csv")


if __name__ == "__main__":
    main()

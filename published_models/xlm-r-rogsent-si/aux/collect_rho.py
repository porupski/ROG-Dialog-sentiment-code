#!/usr/bin/env python3
"""Pull Spearman ρ for every cell the model card references.

Runs against the on-disk `runs_8/` tree on the remote. Reads per-cell
`summary.json` files, emits one flat `rho_patch.md` that mirrors the card's
ρ-table shapes with real numbers, ready to paste over the `_ρ-TBD_`
placeholders.

Usage (on remote, from repo root):
  python3 published_models/xlm-r-rogsent-si/aux/collect_rho.py \
      --runs-root runs_8 \
      --out       published_models/xlm-r-rogsent-si/aux/rho_patch.md

Then rsync `published_models/xlm-r-rogsent-si/aux/rho_patch.md` back to the
local checkout; the local Claude patch run finds the `_ρ-TBD_` placeholders
in `README.md` and replaces them.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import OrderedDict
from statistics import mean, stdev


EVAL_SETS = [
    ("rog_dia_full",      "ROG-gold-full"),
    ("rog_dia_2s",        "ROG-gold-2s"),
    ("rog_dia_full_asr",  "ROG-asr-full"),
    ("parlasent_sl",      "ParlaSent-test"),
    ("parlaspeech_si",    "ParlaSpeech-matched"),
]


def load_summary(p: pathlib.Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def rho_by_eval(summary: dict) -> dict[str, float]:
    out = {}
    for key, _ in EVAL_SETS:
        m = summary.get("metrics_by_test", {}).get(key)
        if m is None:
            continue
        rho = m.get("spearman")
        if rho is not None and not math.isnan(rho):
            out[key] = float(rho)
    return out


def mean_sigma(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return (float("nan"), float("nan"))
    if len(vals) == 1:
        return (vals[0], 0.0)
    return (mean(vals), stdev(vals))


def fmt(x: float) -> str:
    return "–" if (x is None or math.isnan(x)) else f"{x:.3f}"


def fmt_pair(m: float, s: float) -> str:
    return "–" if math.isnan(m) else f"{m:.3f} ± {s:.3f}"


def collect_headline(runs_root: pathlib.Path) -> dict:
    """Noise-bar seeds from final_20261202_114458/noisebar_s{42,7,99,1337,2024}."""
    base = runs_root / "final_20261202_114458"
    seeds = {"42": None, "7": None, "99": None, "1337": None, "2024": None}
    for seed in seeds:
        cand = list(base.glob(f"noisebar_s{seed}*/summary.json"))
        if not cand:
            cand = list(base.glob(f"*s{seed}*/summary.json"))
        seeds[seed] = load_summary(cand[0]) if cand else None
    # Per eval set, collect per-seed ρ.
    per_set = OrderedDict()
    for key, _ in EVAL_SETS:
        vals = []
        s42 = None
        for seed, sm in seeds.items():
            if sm is None:
                continue
            r = rho_by_eval(sm).get(key)
            if r is None:
                continue
            vals.append(r)
            if seed == "42":
                s42 = r
        per_set[key] = {"mean_sigma": mean_sigma(vals), "s42": s42, "n": len(vals)}
    return per_set


def collect_reference(runs_root: pathlib.Path) -> dict:
    """ParlaSent 0-shot + XLM-R-L fine-tune — both from sweep_20261130_152454."""
    base = runs_root / "sweep_20261130_152454"
    out = {"zshot": {}, "xlmrl": {}}
    zshot = list(base.glob("*zshot*parlasent*/summary.json")) + \
            list(base.glob("*parlasent*zshot*/summary.json"))
    xlmrl = list(base.glob("*xlmrl*GA*e8*lr4e-6*/summary.json")) + \
            list(base.glob("*xlm-roberta-large*GA*e8*lr4e-6*/summary.json"))
    if zshot:
        out["zshot"] = rho_by_eval(load_summary(zshot[0]) or {})
    if xlmrl:
        out["xlmrl"] = rho_by_eval(load_summary(xlmrl[0]) or {})
    return out


def collect_context(runs_root: pathlib.Path) -> dict:
    """GOLD_CTXW{10,20,30} from sweep_20261201_231332."""
    base = runs_root / "sweep_20261201_231332"
    out = OrderedDict()
    for w in (10, 20, 30):
        cand = list(base.glob(f"*GOLD_ctxw{w}*e4*lr8e-6*/summary.json"))
        if not cand:
            cand = list(base.glob(f"*ctxw{w}*/summary.json"))
        out[f"W{w}"] = rho_by_eval(load_summary(cand[0]) or {}) if cand else {}
    return out


def render_md(headline, reference, context) -> str:
    lines = []
    lines.append("# ρ patch for `xlm-r-rogsent-si` README")
    lines.append("")
    lines.append("Paste these values over the `_ρ-TBD_` placeholders in `README.md`.")
    lines.append("")

    lines.append("## Headline (champion recipe) — ρ table")
    lines.append("")
    lines.append("| Eval set              | ρ mean ± σ (n) | ρ (s42) |")
    lines.append("|-----------------------|---------------:|--------:|")
    for key, pretty in EVAL_SETS:
        d = headline.get(key, {})
        m, s = d.get("mean_sigma", (math.nan, math.nan))
        n = d.get("n", 0)
        s42 = d.get("s42")
        lines.append(f"| {pretty:21} | {fmt_pair(m,s)} (n={n}) | {fmt(s42)} |")
    lines.append("")

    lines.append("## Reference rows — ρ")
    lines.append("")
    lines.append("| Model | " + " | ".join(p for _, p in EVAL_SETS) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(EVAL_SETS)) + "|")
    for tag, row_name in (
        ("zshot", "`classla/xlm-r-parlasent` (0-shot)"),
        ("xlmrl", "XLM-R-Large fine-tuned (GA, e8/lr4e-6, seed 42)"),
    ):
        d = reference.get(tag, {})
        cells = [fmt(d.get(k)) for k, _ in EVAL_SETS]
        lines.append(f"| {row_name} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Context window — ρ")
    lines.append("")
    lines.append("| Train input   | " + " | ".join(p for _, p in EVAL_SETS) + " |")
    lines.append("|---------------|" + "|".join(["---:"] * len(EVAL_SETS)) + "|")
    for w in (10, 20, 30):
        d = context.get(f"W{w}", {})
        cells = [fmt(d.get(k)) for k, _ in EVAL_SETS]
        lines.append(f"| GOLD_CTXW{w}   | " + " | ".join(cells) + " |")
    lines.append("")

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", required=True, type=pathlib.Path,
                    help="Path to runs_8/ on remote.")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    if not args.runs_root.exists():
        sys.exit(f"missing: {args.runs_root}")

    headline = collect_headline(args.runs_root)
    reference = collect_reference(args.runs_root)
    context = collect_context(args.runs_root)

    md = render_md(headline, reference, context)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

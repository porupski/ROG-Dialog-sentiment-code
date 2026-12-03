#!/usr/bin/env python3
"""Resolve ParlaSpeech-SI matched audio paths against the ssp sharded layout.

Reads data/parlaspeech_v4_si_matched_to_rog.jsonl (which carries `audio` as a
short <file_id>/<basename> handle), looks each basename up in the ssp-produced
audio index, and writes data/parlaspeech_v4_si_matched_to_rog_audio.jsonl with
an absolute `audio_path` field pointing at the flac on the remote mount.

Only runs on the remote where /cache/ivanp/projects/slavic-speech-pipeline/
exists. Produces a flat JSONL the finetune engine can read directly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent  # repo root
SSP_ROOT = Path("/cache/ivanp/projects/slavic-speech-pipeline")

SRC_JSONL = ROOT / "data" / "parlaspeech_v4_si_matched_to_rog.jsonl"
OUT_JSONL = ROOT / "data" / "parlaspeech_v4_si_matched_to_rog_audio.jsonl"
INDEX_JSON = SSP_ROOT / "data" / "processed_jsonl" / "parlaspeech_v4_si_audio_index.json"


def main():
    if not SSP_ROOT.exists():
        sys.exit(f"ssp mount missing: {SSP_ROOT} — run this on the remote.")
    if not SRC_JSONL.exists():
        sys.exit(f"missing source jsonl: {SRC_JSONL}")
    if not INDEX_JSON.exists():
        sys.exit(f"missing ssp audio index: {INDEX_JSON}")

    print(f"loading audio index: {INDEX_JSON}")
    index = json.loads(INDEX_JSON.read_text())
    print(f"  {len(index)} basenames indexed")

    n_in = n_out = n_missing = 0
    missing_examples = []
    with open(SRC_JSONL) as f_in, open(OUT_JSONL, "w") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            n_in += 1
            row = json.loads(line)
            handle = row.get("audio")  # "<file_id>/<basename>.flac"
            if not handle:
                n_missing += 1
                continue
            basename = handle.rsplit("/", 1)[-1]
            rel = index.get(basename)
            if rel is None:
                n_missing += 1
                if len(missing_examples) < 5:
                    missing_examples.append(basename)
                continue
            abs_path = (SSP_ROOT / rel).resolve()
            out = dict(row)
            out["audio_path"] = str(abs_path)
            out["audio_basename"] = basename
            f_out.write(json.dumps(out, ensure_ascii=False) + "\n")
            n_out += 1

    print(f"read   {n_in} rows")
    print(f"wrote  {n_out} rows → {OUT_JSONL.relative_to(ROOT)}")
    print(f"missed {n_missing} rows (basename not in index)")
    if missing_examples:
        print("  first missing basenames:")
        for b in missing_examples:
            print(f"    - {b}")


if __name__ == "__main__":
    main()

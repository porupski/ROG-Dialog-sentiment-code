#!/usr/bin/env bash
# Local-only collector wrapper: rebuild the merged metrics tree and refresh the
# GaMS sweep analysis from whatever's already on disk. NO network, NO ssh, NO
# rsync. Move files between machines yourself — this script just processes what
# it finds locally.
#
# Expected inputs (you put them here manually):
#   runs/                        local OR / fine-tune batches
#   runs_gams/                   GaMS sweep batches moved in from the compute host
#   collected/collected_remote/  pre-ingested remote tree (models.jsonl +
#                                results_*.jsonl), moved in from the compute host
#
# Phases:
#   1. discover + ingest LOCAL runs              → collected/collected_local/
#   2. merge  (collected_local, collected_remote) → collected/collected_merged/
#   3. verify merged tree                         → _verify_issues.csv
#   4. compute metrics                            → metrics.{md,jsonl}
#   5. analyze GaMS sweep                         → runs_gams/_analysis_<stamp>.md
#
# Env knobs:
#   KEEP_ALL=1   pass --keep-all to collector_05_metrics (include n=0 rows)
#
# Usage:
#   bash scripts/run_full_collect.sh

set -uo pipefail
cd "$(dirname "$0")/.."

KEEP_ALL_FLAG=""
[[ "${KEEP_ALL:-0}" == "1" ]] && KEEP_ALL_FLAG="--keep-all"

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
fail() { log "ERROR: $*"; exit 1; }

PY=${PY:-python}
command -v "$PY" >/dev/null 2>&1 || fail "no '$PY' on PATH"

if ! "$PY" -c "import scipy, sklearn" 2>/dev/null; then
  fail "missing scipy / scikit-learn. Install: pip install scipy scikit-learn"
fi

[[ -d collected/collected_remote ]] \
  || log "note: collected/collected_remote/ absent — merge will use local only"

# ---------------------------------------------------------------- phase 1
log "phase 1: discover + ingest LOCAL runs → collected/collected_local/"
mkdir -p collected/collected_local
"$PY" scripts/collector_01_discover.py \
    --root . --host local -o collected/_discovered_local.csv \
    || fail "collector_01_discover (local)"

"$PY" scripts/collector_02_ingest.py \
    --discovery collected/_discovered_local.csv \
    --out-root  collected/collected_local \
    || fail "collector_02_ingest (local)"

# ---------------------------------------------------------------- phase 2
log "phase 2: merge collected_local + collected_remote → collected/collected_merged/ (2-3 min)"
MERGE_INPUTS=(--input collected/collected_local)
[[ -d collected/collected_remote ]] && MERGE_INPUTS+=(--input collected/collected_remote)
"$PY" scripts/collector_04_merge.py \
    "${MERGE_INPUTS[@]}" \
    --out collected/collected_merged \
    || fail "collector_04_merge"

# ---------------------------------------------------------------- phase 3
log "phase 3: verify merged tree"
if ! "$PY" scripts/collector_03_verify.py --collected collected/collected_merged; then
  N_ISSUES=$(( $(wc -l < collected/collected_merged/_verify_issues.csv) - 1 ))
  log "VERIFY: ${N_ISSUES} issue(s) over tolerance — see collected/collected_merged/_verify_issues.csv"
else
  log "VERIFY: clean"
fi

# ---------------------------------------------------------------- phase 4
log "phase 4: compute metrics ${KEEP_ALL_FLAG:+(with --keep-all)}"
"$PY" scripts/collector_05_metrics.py \
    --collected collected/collected_merged $KEEP_ALL_FLAG \
    || fail "collector_05_metrics"

# ---------------------------------------------------------------- phase 5
log "phase 5: GaMS sweep analysis"
"$PY" scripts/11_gams_text/02_analyze_gams.py \
    --collected collected/collected_merged \
    || fail "02_analyze_gams"

# ---------------------------------------------------------------- summary
log ""
log "DONE. Key outputs:"
log "  collected/collected_merged/metrics.md       (ranked tables per eval)"
log "  collected/collected_merged/metrics.jsonl    (one row per (model, eval))"
log "  collected/collected_merged/_verify_issues.csv  (empty = clean)"
latest_gams=$(ls -1t runs_gams/_analysis_*.md 2>/dev/null | head -1)
if [[ -n "$latest_gams" ]]; then
  log "  $latest_gams"
fi

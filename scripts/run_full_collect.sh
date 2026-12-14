#!/usr/bin/env bash
# One-shot idempotent collector: pull remote run artifacts, rebuild the merged
# metrics tree, and refresh the GaMS sweep analysis.
#
# Phases (each is safe to re-run; nothing is destructive):
#   1. rsync  runs/, runs_gams/, collected/collected_remote/  from REMOTE_HOST
#   2. discover + ingest LOCAL runs           → collected/collected_local/
#   3. merge  (collected_local, collected_remote) → collected/collected_merged/
#   4. verify merged tree                      → _verify_issues.csv
#   5. compute metrics                         → metrics.{md,jsonl}
#   6. analyze GaMS sweep                      → runs_gams/_analysis_<stamp>.md
#
# Assumes the remote has already run collector_01_discover + collector_02_ingest
# (with --out-root collected/collected_remote) on its side — we only pull its
# output tree. Ingest on the remote is lightweight (pure Python, no GPU); kick
# it off from the handoff pane before running this wrapper.
#
# Env knobs:
#   REMOTE_HOST       ssh alias                      (default: gpu2)
#   REMOTE_ROOT       repo path on remote            (default: /cache/ivanp/projects/ROG-Dialog-sentiment-code)
#   SKIP_RSYNC=1      skip phase 1 (use what's on local disk already)
#   SKIP_REMOTE=1     skip phases that reach the remote (same as SKIP_RSYNC)
#   KEEP_ALL=1        pass --keep-all to collector_05_metrics (include n=0 rows)
#
# Usage:
#   bash scripts/run_full_collect.sh
#   SKIP_RSYNC=1 bash scripts/run_full_collect.sh   # re-ingest only, no network

set -uo pipefail
cd "$(dirname "$0")/.."

REMOTE_HOST="${REMOTE_HOST:-gpu2}"
REMOTE_ROOT="${REMOTE_ROOT:-/cache/ivanp/projects/ROG-Dialog-sentiment-code}"
SKIP_RSYNC="${SKIP_RSYNC:-${SKIP_REMOTE:-0}}"
KEEP_ALL_FLAG=""
[[ "${KEEP_ALL:-0}" == "1" ]] && KEEP_ALL_FLAG="--keep-all"

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
fail() { log "ERROR: $*"; exit 1; }

PY=${PY:-python}
command -v "$PY" >/dev/null 2>&1 || fail "no '$PY' on PATH"

# sklearn + scipy are needed by collector_03_verify / collector_05_metrics.
if ! "$PY" -c "import scipy, sklearn" 2>/dev/null; then
  fail "missing scipy / scikit-learn. Install: pip install scipy scikit-learn"
fi

# ---------------------------------------------------------------- phase 1
if [[ "$SKIP_RSYNC" != "1" ]]; then
  log "phase 1: rsync runs/ runs_gams/ collected/collected_remote/ from ${REMOTE_HOST}:${REMOTE_ROOT}"
  mkdir -p runs runs_gams collected/collected_remote
  # --info=progress2 keeps stderr quieter than the per-file log; -a preserves
  # mtimes so re-runs are incremental. --delete is intentionally OMITTED:
  # anything that disappears remotely (e.g. a cell retried in place) we still
  # want on local for history / debugging.
  rsync -a --info=progress2 "${REMOTE_HOST}:${REMOTE_ROOT}/runs/"             runs/             || fail "rsync runs/"
  rsync -a --info=progress2 "${REMOTE_HOST}:${REMOTE_ROOT}/runs_gams/"        runs_gams/        || log  "runs_gams/ not present on remote yet — skipping"
  rsync -a --info=progress2 "${REMOTE_HOST}:${REMOTE_ROOT}/collected/collected_remote/" collected/collected_remote/ \
      || fail "rsync collected_remote/ — did you run collector_02_ingest on the remote with --out-root collected/collected_remote?"
else
  log "phase 1: SKIP_RSYNC=1 — using whatever's already on disk"
fi

# ---------------------------------------------------------------- phase 2
log "phase 2: discover + ingest LOCAL runs → collected/collected_local/"
mkdir -p collected/collected_local
"$PY" scripts/collector_01_discover.py \
    --root . --host local -o collected/_discovered_local.csv \
    || fail "collector_01_discover (local)"

"$PY" scripts/collector_02_ingest.py \
    --discovery collected/_discovered_local.csv \
    --out-root  collected/collected_local \
    || fail "collector_02_ingest (local)"

# ---------------------------------------------------------------- phase 3
# Merge takes 2-3 min on the full set; run in foreground so user sees per-eval
# progress lines rather than a silent block.
log "phase 3: merge collected_local + collected_remote → collected/collected_merged/ (2-3 min)"
"$PY" scripts/collector_04_merge.py \
    --input collected/collected_local \
    --input collected/collected_remote \
    --out   collected/collected_merged \
    || fail "collector_04_merge"

# ---------------------------------------------------------------- phase 4
log "phase 4: verify merged tree"
if ! "$PY" scripts/collector_03_verify.py --collected collected/collected_merged; then
  N_ISSUES=$(( $(wc -l < collected/collected_merged/_verify_issues.csv) - 1 ))
  log "VERIFY: ${N_ISSUES} issue(s) over tolerance — see collected/collected_merged/_verify_issues.csv"
else
  log "VERIFY: clean"
fi

# ---------------------------------------------------------------- phase 5
log "phase 5: compute metrics ${KEEP_ALL_FLAG:+(with --keep-all)}"
"$PY" scripts/collector_05_metrics.py \
    --collected collected/collected_merged $KEEP_ALL_FLAG \
    || fail "collector_05_metrics"

# ---------------------------------------------------------------- phase 6
log "phase 6: GaMS sweep analysis"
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

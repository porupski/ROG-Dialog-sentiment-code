#!/usr/bin/env bash
# Overnight GaMS3-12B sweep across the Flash-equivalent matrix.
#
#   evals:   rog_dia gold-full (n=2233), 2s subset (n=434), ASR-full (n=2233)
#   context: iso (W=0), symmetric W={10,20,30,40}, causal prev-only W=40
#   schemes: 3cls, 6cls
#   shots:   0shot (always), fshot (iso + CTXW40 prev-only — the comparator cells)
#
# Two A100s are used in parallel: GPU0 (pass --gpu-a N on invoke) owns the 3cls
# half of each (eval × context) cell, GPU1 owns the 6cls half. Each cell is one
# vLLM load (~30-60s) + ~5-40s of generation per 2.2k-prompt batch; ~5-8 h total
# wall-clock per GPU.
#
# Usage (from repo root; the two GPUs you reported free are n=4 and n=5):
#     bash scripts/11_gams_text/run_gams_full_sweep.sh 4 5
# or just launch one half to spot-check:
#     bash scripts/11_gams_text/run_gams_full_sweep.sh 4 ""
#
# Non-zero exit if any cell fails; the pane stays visible under tmux.

set -uo pipefail
cd "$(dirname "$0")/../.."

GPU_A="${1:-}"
GPU_B="${2:-}"
if [[ -z "$GPU_A" && -z "$GPU_B" ]]; then
  echo "usage: $0 <gpu_A_id> <gpu_B_id>   (set either to '' to skip that half)" >&2
  exit 2
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOGDIR="runs/_sweep_logs/gams3_12b_${STAMP}"
mkdir -p "$LOGDIR" runs_gams
MASTER="${LOGDIR}/_master.log"

SCRIPT="scripts/11_gams_text/01_run_gams_text.py"
MODEL_KEY="gams3-12b"

log() { echo "[$(date -Iseconds)] $*" | tee -a "$MASTER"; }

log "SWEEP START  log dir: $LOGDIR"
log "GPU_A=$GPU_A (3cls half)   GPU_B=$GPU_B (6cls half)"
log "Model: $MODEL_KEY   Evals: FULLROG gold + 2S + ASR   Contexts: iso/W10/20/30/40 + W40_prev"

# -------------------------------------------------------------------- half
# Run every (eval × context) cell for ONE class scheme on ONE GPU.
# One process = one script invocation = one vLLM load; we loop over configs
# inside the invocation ONLY when they share the same (eval, context). So
# each cell is its own invocation (fresh batch_id), which is what the
# collector expects.
#
# Args: $1=cuda_device  $2=scheme  $3=label-prefix
run_half() {
  local DEV="$1"
  local SCHEME="$2"
  local LBL="$3"

  if [[ -z "$DEV" ]]; then
    log "$LBL: no GPU assigned; skipping"
    return 0
  fi

  # -------- iso (W=0): three evals × {0shot, fshot}
  for EVAL_KEY in gold asr 2s; do
    case "$EVAL_KEY" in
      gold) EVAL_SET="data/subset_rog_test_full.jsonl";     CORPUS="data/rog_dialog_v2_instance.jsonl";     ETAG="FULLROG";     EXTRA="" ;;
      asr)  EVAL_SET="data/subset_rog_test_full_ASR.jsonl"; CORPUS="data/rog_dialog_v2_instance_ASR.jsonl"; ETAG="FULLROG_ASR"; EXTRA="" ;;
      2s)   EVAL_SET="data/subset_rog_test_full.jsonl";     CORPUS="data/rog_dialog_v2_instance.jsonl";     ETAG="FULLROG_2S";  EXTRA="--min-duration 2.0" ;;
    esac

    for SHOT in 0shot fshot; do
      cell="${LBL}_${EVAL_KEY}_iso_${SHOT}_${SCHEME}"
      logf="${LOGDIR}/${cell}.log"
      log ">> START cell=${cell}  GPU=${DEV}"
      if CUDA_VISIBLE_DEVICES="$DEV" python "$SCRIPT" --out runs_gams \
            --models "$MODEL_KEY" --shots "$SHOT" --schemes "$SCHEME" \
            --context-words 0 \
            --eval-set "$EVAL_SET" --eval-tag "$ETAG" $EXTRA \
            > "$logf" 2>&1; then
        log "<< OK    cell=${cell}"
      else
        log "<< FAIL  cell=${cell}  log: $logf"
        FAILED+=("$cell")
      fi
    done

    # -------- symmetric CTXW10/20/30/40 — 0shot only
    for W in 10 20 30 40; do
      cell="${LBL}_${EVAL_KEY}_ctxw${W}_0shot_${SCHEME}"
      logf="${LOGDIR}/${cell}.log"
      log ">> START cell=${cell}  GPU=${DEV}"
      if CUDA_VISIBLE_DEVICES="$DEV" python "$SCRIPT" --out runs_gams \
            --models "$MODEL_KEY" --shots 0shot --schemes "$SCHEME" \
            --context-words "$W" \
            --eval-set "$EVAL_SET" --corpus "$CORPUS" --eval-tag "$ETAG" $EXTRA \
            > "$logf" 2>&1; then
        log "<< OK    cell=${cell}"
      else
        log "<< FAIL  cell=${cell}  log: $logf"
        FAILED+=("$cell")
      fi
    done

    # -------- causal CTXW40 PREV-ONLY — both 0shot and fshot (direct xlm-r-rogsent-ctx-si comparator)
    for SHOT in 0shot fshot; do
      cell="${LBL}_${EVAL_KEY}_ctxw40_prev_${SHOT}_${SCHEME}"
      logf="${LOGDIR}/${cell}.log"
      log ">> START cell=${cell}  GPU=${DEV}"
      if CUDA_VISIBLE_DEVICES="$DEV" python "$SCRIPT" --out runs_gams \
            --models "$MODEL_KEY" --shots "$SHOT" --schemes "$SCHEME" \
            --context-words 40 --prev-only \
            --eval-set "$EVAL_SET" --corpus "$CORPUS" --eval-tag "$ETAG" $EXTRA \
            > "$logf" 2>&1; then
        log "<< OK    cell=${cell}"
      else
        log "<< FAIL  cell=${cell}  log: $logf"
        FAILED+=("$cell")
      fi
    done
  done
}

FAILED=()

# Launch the two halves in parallel. Each fans out across the three evals
# sequentially on its own GPU — one vLLM load per cell, independent processes.
if [[ -n "$GPU_A" ]]; then
  ( run_half "$GPU_A" 3cls "A_3cls" ) &
  PID_A=$!
fi
if [[ -n "$GPU_B" ]]; then
  ( run_half "$GPU_B" 6cls "B_6cls" ) &
  PID_B=$!
fi

[[ -n "${PID_A:-}" ]] && wait "$PID_A"; RC_A=$?
[[ -n "${PID_B:-}" ]] && wait "$PID_B"; RC_B=$?

log "SWEEP END  halves rc: A=${RC_A:-NA}  B=${RC_B:-NA}   cells failed: ${#FAILED[@]}"
if ((${#FAILED[@]})); then
  log "Failed cells: ${FAILED[*]}"
  exit 1
fi

log "Next: results land as runs/batch_FULLROG_{,_2S,_ASR}_{,CTXW<W>,_PREV}_GAMS_<stamp>/"
log "After pulling back to local, rerun: collector_02_ingest → _04_merge → _03_verify → _05_metrics"

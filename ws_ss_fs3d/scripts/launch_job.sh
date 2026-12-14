#!/usr/bin/env bash
# Standard single-GPU isolated job launcher with clean pre-flight removal,
# exact exit-code recording, PID-reuse-safe process marker, and manifest logging.
#
# Usage:
#   launch_job.sh <manifest_tsv> <name> <cvd> <log_path> <json_path_or_dash> <stall_sec> -- <cmd...>
set -euo pipefail

if [ "$#" -lt 8 ]; then
  echo "Usage: $0 <manifest_tsv> <name> <cvd> <log_path> <json_path_or_dash> <stall_sec> -- <cmd...>" >&2
  exit 2
fi

MANIFEST="$1"
NAME="$2"
CVD="$3"
LOG_PATH="$4"
JSON_PATH="$5"
STALL_SEC="$6"
SEP="$7"
shift 7

if [ "$SEP" != "--" ]; then
  echo "ERROR: 7th argument must be '--'" >&2
  exit 2
fi

EXIT_PATH="${LOG_PATH%.log}.exit"
MATCH_KEY="batch_job_${NAME}"

mkdir -p "$(dirname "$MANIFEST")" "$(dirname "$LOG_PATH")"
if [ "$JSON_PATH" != "-" ]; then
  mkdir -p "$(dirname "$JSON_PATH")"
  rm -f "$JSON_PATH"
fi
rm -f "$LOG_PATH" "$EXIT_PATH"

nohup env \
  CUDA_VISIBLE_DEVICES="$CVD" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" \
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" \
  EXIT_FILE="$EXIT_PATH" \
  bash -c '
    "$@"
    rc=$?
    printf "%d %d\n" "$rc" "$(date +%s)" > "$EXIT_FILE"
    exit "$rc"
  ' "$MATCH_KEY" "$@" > "$LOG_PATH" 2>&1 < /dev/null &

PID=$!
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
  "$NAME" "$PID" "$MATCH_KEY" "$LOG_PATH" "$JSON_PATH" "$EXIT_PATH" "$STALL_SEC" >> "$MANIFEST"
echo "LAUNCHED $NAME pid=$PID cvd=$CVD log=$LOG_PATH"

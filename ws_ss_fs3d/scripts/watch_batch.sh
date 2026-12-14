#!/usr/bin/env bash
# Airtight remote batch gate & 4-dimensional fail-fast watcher.
#
# Manifest TSV format (7 tab-separated columns, no header):
#   name  pid  match_key  log_path  json_path_or_dash  exit_path  stall_sec
#
# Modes:
#   1) Startup health gate (wait until ALL jobs print [FIRST_STEP_OK]):
#        bash watch_batch.sh --gate <manifest.tsv> [timeout_sec=180] [poll_sec=5]
#   2) Full run fail-fast watch (wait until ALL jobs exit 0 with valid non-empty JSON):
#        bash watch_batch.sh <manifest.tsv> [poll_sec=20]
#
# Exit codes:
#   0  = GATE_OK / ALL_OK
#   10 = FAIL_EXIT       (job exited non-zero, killed without .exit, or missing/invalid JSON)
#   11 = RUNTIME_ERR     (fatal error / NaN / OOM / CUDA error / disk full detected in log)
#   12 = STALL_DETECTED  (alive job log idle longer than stall_sec)
#   13 = GATE_TIMEOUT    (job failed to emit [FIRST_STEP_OK] within gate timeout)
#   2  = usage / manifest error
set -u

MODE="watch"
if [ "${1:-}" = "--gate" ]; then
  MODE="gate"
  shift
fi

MANIFEST="${1:-}"
if [ -z "$MANIFEST" ] || [ ! -f "$MANIFEST" ]; then
  echo "ERROR: manifest file not found: $MANIFEST" >&2
  exit 2
fi

if [ "$MODE" = "gate" ]; then
  GATE_TIMEOUT="${2:-180}"
  POLL_SEC="${3:-5}"
else
  GATE_TIMEOUT=0
  POLL_SEC="${2:-20}"
fi

ERR_PATTERN='Traceback \(most recent call last\)|CUDA error:|CUDA out of memory|OutOfMemoryError|RuntimeError:|No space left on device|loss=nan|loss=inf|loss=-inf|Segmentation fault|Aborted \(core dumped\)'

is_pid_alive() {
  local pid="$1" key="$2"
  [ -r "/proc/${pid}/cmdline" ] || return 1
  if [ -n "$key" ] && [ "$key" != "-" ]; then
    tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null | grep -Fq "$key" || return 1
  fi
  return 0
}

is_valid_json() {
  local jp="$1"
  [ "$jp" = "-" ] && return 0
  [ -s "$jp" ] || return 1
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert isinstance(d, (dict, list)) and len(d) > 0' "$jp" >/dev/null 2>&1
}

dump_tail() {
  local lp="$1" n="${2:-15}"
  if [ -f "$lp" ]; then
    echo "--- tail -n $n $lp ---"
    tail -n "$n" "$lp"
  else
    echo "--- log missing: $lp ---"
  fi
}

# Load manifest rows into arrays
NAMES=() PIDS=() KEYS=() LOGS=() JSONS=() EXITS=() STALLS=()
while IFS=$'\t' read -r nm pid key lp jp ep st || [ -n "${nm:-}" ]; do
  nm=$(printf "%s" "${nm:-}" | tr -d '\r')
  [ -z "$nm" ] && continue
  case "$nm" in \#*) continue ;; esac
  NAMES+=("$nm")
  PIDS+=("$(printf "%s" "$pid" | tr -d '\r')")
  KEYS+=("$(printf "%s" "$key" | tr -d '\r')")
  LOGS+=("$(printf "%s" "$lp" | tr -d '\r')")
  JSONS+=("$(printf "%s" "$jp" | tr -d '\r')")
  EXITS+=("$(printf "%s" "$ep" | tr -d '\r')")
  STALLS+=("$(printf "%s" "$st" | tr -d '\r')")
done < "$MANIFEST"

N="${#NAMES[@]}"
if [ "$N" -eq 0 ]; then
  echo "ERROR: empty manifest $MANIFEST" >&2
  exit 2
fi

START_TS=$(date +%s)

while true; do
  NOW=$(date +%s)
  done_cnt=0
  gate_ok_cnt=0

  for ((i=0; i<N; i++)); do
    nm="${NAMES[$i]}"
    pid="${PIDS[$i]}"
    key="${KEYS[$i]}"
    lp="${LOGS[$i]}"
    jp="${JSONS[$i]}"
    ep="${EXITS[$i]}"
    st="${STALLS[$i]}"

    exited=0
    rc=""
    if [ -f "$ep" ]; then
      exited=1
      rc=$(awk '{print $1}' "$ep" 2>/dev/null | head -n 1)
    elif ! is_pid_alive "$pid" "$key"; then
      # Brief 1s grace in case wrapper is just flushing .exit
      sleep 1
      if [ -f "$ep" ]; then
        exited=1
        rc=$(awk '{print $1}' "$ep" 2>/dev/null | head -n 1)
      else
        exited=1
        rc="NO_EXIT_FILE"
      fi
    fi

    if [ "$exited" -eq 1 ]; then
      if [ "$rc" = "0" ] && is_valid_json "$jp"; then
        done_cnt=$((done_cnt + 1))
        gate_ok_cnt=$((gate_ok_cnt + 1))
        continue
      fi
      echo "FAIL_EXIT name=$nm pid=$pid rc=$rc json=$jp"
      dump_tail "$lp" 15
      exit 10
    fi

    # Process is alive: scan recent log lines for fatal runtime errors / NaN
    if [ -f "$lp" ]; then
      hit=$(tail -n 50 "$lp" | grep -E "$ERR_PATTERN" | head -n 3 || true)
      if [ -n "$hit" ]; then
        echo "RUNTIME_ERR name=$nm pid=$pid"
        echo "$hit"
        dump_tail "$lp" 15
        exit 11
      fi
    fi

    if [ "$MODE" = "gate" ]; then
      if [ -f "$lp" ] && grep -Fq "[FIRST_STEP_OK]" "$lp"; then
        gate_ok_cnt=$((gate_ok_cnt + 1))
      fi
    else
      # Stall detection for alive jobs
      if [ -n "$st" ] && [ "$st" -gt 0 ] 2>/dev/null; then
        if [ -f "$lp" ]; then
          mtime=$(stat -c %Y "$lp" 2>/dev/null || echo "$NOW")
        else
          mtime="$START_TS"
        fi
        idle=$((NOW - mtime))
        if [ "$idle" -gt "$st" ]; then
          echo "STALL_DETECTED name=$nm pid=$pid idle_sec=$idle limit_sec=$st"
          ps -o pid,etime,pcpu,pmem,stat,cmd -p "$pid" 2>/dev/null || true
          dump_tail "$lp" 10
          exit 12
        fi
      fi
    fi
  done

  if [ "$MODE" = "gate" ]; then
    if [ "$gate_ok_cnt" -eq "$N" ]; then
      echo "GATE_OK passed=$gate_ok_cnt/$N elapsed=$((NOW - START_TS))s"
      exit 0
    fi
    if [ $((NOW - START_TS)) -ge "$GATE_TIMEOUT" ]; then
      pending=""
      for ((i=0; i<N; i++)); do
        if ! grep -Fq "[FIRST_STEP_OK]" "${LOGS[$i]}" 2>/dev/null; then
          pending="$pending ${NAMES[$i]}"
        fi
      done
      echo "GATE_TIMEOUT passed=$gate_ok_cnt/$N pending=$pending"
      for ((i=0; i<N; i++)); do
        if ! grep -Fq "[FIRST_STEP_OK]" "${LOGS[$i]}" 2>/dev/null; then
          dump_tail "${LOGS[$i]}" 10
        fi
      done
      exit 13
    fi
  else
    if [ "$done_cnt" -eq "$N" ]; then
      echo "ALL_OK done=$done_cnt/$N elapsed=$((NOW - START_TS))s"
      exit 0
    fi
  fi

  sleep "$POLL_SEC"
done

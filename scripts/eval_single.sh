#!/usr/bin/env bash
# Evaluate one merged model or FSDP actor checkpoint on every listed task.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help || $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: bash scripts/eval_single.sh CHECKPOINT_PATH [TASKS_FILE]'
  exit $(( $# == 0 || $# > 2 ))
fi
checkpoint=$(realpath -e "$1")
EVAL_SINGLE_CHECKPOINT=$checkpoint exec bash "$root/scripts/eval_checkpoints.sh" "$checkpoint" "${2:-$root/configs/eval_tasks.txt}"

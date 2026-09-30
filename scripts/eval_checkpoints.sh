#!/usr/bin/env bash
# Evaluate every saved continual checkpoint on the paper's ten VQA tasks.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help ]]; then
  echo 'Usage: bash scripts/eval_checkpoints.sh CHECKPOINT_ROOT [TASKS_FILE]'
  exit 0
fi
if (( $# < 1 || $# > 2 )); then
  echo 'Usage: bash scripts/eval_checkpoints.sh CHECKPOINT_ROOT [TASKS_FILE]' >&2
  exit 2
fi
[[ -d $1 ]] || { echo "Missing checkpoints: $1" >&2; exit 1; }
checkpoints=$(realpath -e "$1")
tasks_file=$(realpath -e "${2:-$root/configs/eval_tasks.txt}")
cd "$root"
results=$root/outputs/evals/$(basename "$(dirname "$checkpoints")")/$(basename "$checkpoints")
merged_root=$checkpoints/merged_eval_hf
if [[ -n ${EVAL_SINGLE_CHECKPOINT:-} ]]; then
  single=$(realpath -e "$EVAL_SINGLE_CHECKPOINT")
  [[ -d $single ]] || { echo "Missing checkpoint: $single" >&2; exit 1; }
  key=$(printf '%s' "$single" | sha256sum | cut -c1-8)
  if [[ -d $single/actor ]]; then single=$single/actor; fi
  if [[ $(basename "$single") == actor ]]; then
    id=$(basename "$(dirname "$(dirname "$single")")")-$(basename "$(dirname "$single")")
  else
    id=$(basename "$single")
  fi
  id=$id-$key
  results=$root/outputs/evals/single
  merged_root=$root/outputs/checkpoints/merged_eval_hf
fi
[[ -f $tasks_file ]] || { echo "Missing task list: $tasks_file" >&2; exit 1; }
mkdir -p "$merged_root" "$results/logs"
export UV_PROJECT_ENVIRONMENT="$root/.venv-train"
export LMMS_EVAL_USE_VERO_PROMPT=true VLLM_WORKER_MULTIPROC_METHOD=spawn
export NCCL_BLOCKING_WAIT=1 NCCL_TIMEOUT=18000000
train_ready=0

# The training pipeline merges stage-end checkpoints. Merge saved intermediate
# FSDP actor checkpoints here before evaluation.
declare -A models=()
merge_actor() {
  local id=$1 actor=$2 merged=$merged_root/$1
  if [[ ! -f $merged/config.json ]]; then
    [[ ! -e $merged ]] || { echo "Incomplete merge: $merged" >&2; exit 1; }
    if [[ ${DRY_RUN:-0} != 1 && $train_ready == 0 ]]; then
      uv sync --locked --python 3.12 --group train
      train_ready=1
    fi
    local cmd=(uv run --locked --no-sync --python 3.12 --group train python -m verl.model_merger merge
      --backend fsdp --local_dir "$actor" --target_dir "$merged" --trust-remote-code)
    if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
  fi
  models[$id]=$merged
}
if [[ -n ${EVAL_SINGLE_CHECKPOINT:-} ]]; then
  if [[ -f $single/config.json ]]; then
    models[$id]=$single
  elif [[ $(basename "$single") == actor && $(basename "$(dirname "$single")") == global_step_* ]]; then
    merge_actor "$id" "$single"
  else
    echo "Expected a merged model with config.json or a global_step_*/actor checkpoint: $single" >&2
    exit 1
  fi
else
  while IFS= read -r actor; do
    [[ -n $actor ]] || continue
    id=$(basename "$(dirname "$(dirname "$actor")")")-$(basename "$(dirname "$actor")")
    merge_actor "$id" "$actor"
  done < <(find "$checkpoints" -type d -path '*/global_step_*/actor' -print | sort -V)
  for merged in "$merged_root"/*; do
    [[ -f $merged/config.json ]] || continue
    models[$(basename "$merged")]=$merged
  done
  if (( ${#models[@]} == 0 )); then
    for merged in "$checkpoints"/merged_hf/*; do
      [[ -f $merged/config.json ]] || continue
      models[$(basename "$merged")]=$merged
    done
  fi
fi
(( ${#models[@]} > 0 )) || { echo "No merged checkpoints under $checkpoints" >&2; exit 1; }
export UV_PROJECT_ENVIRONMENT="$root/.venv-eval"
if [[ ${DRY_RUN:-0} != 1 ]]; then uv sync --locked --python 3.12 --group eval; fi
mapfile -t ids < <(printf '%s\n' "${!models[@]}" | sort -V)
IFS=',' read -r -a tasks <<< "$(tr -d '[:space:]' < "$tasks_file")"
(( ${#tasks[@]} > 0 )) || { echo "Empty task list: $tasks_file" >&2; exit 1; }

if [[ -n ${EVAL_GPUS:-${CUDA_VISIBLE_DEVICES:-}} ]]; then
  gpu_csv=${EVAL_GPUS:-$CUDA_VISIBLE_DEVICES}
else
  gpu_csv=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F, '$2+0 <= 1024 {gsub(/ /,"",$1); print $1}' | paste -sd,)
fi
[[ -n $gpu_csv ]] || { echo 'No free GPUs; set EVAL_GPUS to choose devices' >&2; exit 1; }
IFS=',' read -r -a gpus <<< "$gpu_csv"
if [[ ${DRY_RUN:-0} != 1 ]]; then
  uv run --locked --no-sync --python 3.12 --group eval python - "${tasks[@]}" <<'PYCODE'
import sys
from loguru import logger
from lmms_eval.tasks import TaskManager

logger.disable("lmms_eval")
missing = sorted(set(sys.argv[1:]) - set(TaskManager().all_tasks))
if missing:
    raise SystemExit(f"Tasks not registered in moe-lmms-eval: {', '.join(missing)}")
PYCODE
fi

run_job() {
  local gpu=$1 id=$2 task=$3 model=${models[$2]}
  local output=$results/$id/$task log=$results/logs/${id}__${task}.log
  if [[ -d $output ]] && find "$output" -name '*results.json' -print -quit | grep -q .; then
    echo "skip $id $task"
    return
  fi
  local model_args="model=$model,tokenizer=Qwen/Qwen3-VL-30B-A3B-Instruct,tensor_parallel_size=1,data_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=32768,max_num_batched_tokens=4096,max_num_seqs=1,limit_mm_per_prompt={\"image\":10},mm_processor_kwargs={\"max_pixels\":401408},max_pixels=401408,disable_log_stats=true,seed=27"
  local gen_kwargs='max_new_tokens=4096,do_sample=true,temperature=0.7,top_p=0.8,top_k=20,repetition_penalty=1.0,presence_penalty=1.5,seed=27'
  local cmd=(uv run --locked --no-sync --python 3.12 --group eval python -m lmms_eval
    --model vllm --model_args "$model_args" --tasks "$task"
    --batch_size 128 --output_path "$output" --gen_kwargs "$gen_kwargs" --log_samples)
  [[ -z ${LIMIT:-} ]] || cmd+=(--limit "$LIMIT")
  if [[ ${DRY_RUN:-0} == 1 ]]; then printf 'GPU=%s ' "$gpu"; printf '%q ' "${cmd[@]}"; echo; return; fi
  mkdir -p "$output"
  echo "start $id $task GPU $gpu"
  if CUDA_VISIBLE_DEVICES=$gpu "${cmd[@]}" >"$log" 2>&1 &&
    find "$output" -name '*results.json' -print -quit | grep -q .; then
    echo "done $id $task"
  else
    echo "failed $id $task: $log" >&2
    tail -n 30 "$log" >&2
    return 1
  fi
}

pids=()
for worker in "${!gpus[@]}"; do
  (
    failures=0 index=0
    for id in "${ids[@]}"; do
      for task in "${tasks[@]}"; do
        if (( index % ${#gpus[@]} == worker )); then
          run_job "${gpus[$worker]}" "$id" "$task" || failures=1
        fi
        index=$((index + 1))
      done
    done
    exit "$failures"
  ) &
  pids+=($!)
done
failures=0
for pid in "${pids[@]}"; do wait "$pid" || failures=1; done
exit "$failures"

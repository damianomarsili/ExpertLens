#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: bash scripts/classify_experts.sh TARGET_MODEL CLASSIFIER_MODEL [SYSTEM_PROMPT] [USER_PROMPT]

TARGET_MODEL:
  Qwen/Qwen3-VL-30B-A3B-Instruct
  moonshotai/Kimi-VL-A3B-Instruct
CLASSIFIER_MODEL:
  Qwen/Qwen3-VL-30B-A3B-Instruct

Prompt paths default to src/prompts/system.txt and src/prompts/user.txt.
HELP
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 2 || $# > 4 )); then usage >&2; exit 2; fi

target=$1
classifier=$2
case "$target" in
  Qwen/Qwen3-VL-30B-A3B-Instruct) family=qwen ;;
  moonshotai/Kimi-VL-A3B-Instruct) family=kimi ;;
  *) echo "Unsupported target model: $target" >&2; exit 2 ;;
esac
if [[ $classifier != Qwen/Qwen3-VL-30B-A3B-Instruct ]]; then
  echo "Unsupported classifier model: $classifier" >&2
  exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
invocation_dir=$PWD
system_prompt=${3:-$repo_root/src/prompts/system.txt}
user_prompt=${4:-$repo_root/src/prompts/user.txt}
[[ $system_prompt == /* ]] || system_prompt="$invocation_dir/$system_prompt"
[[ $user_prompt == /* ]] || user_prompt="$invocation_dir/$user_prompt"
cd "$repo_root"
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
[[ -f $system_prompt ]] || { echo "Missing system prompt: $system_prompt" >&2; exit 2; }
[[ -f $user_prompt ]] || { echo "Missing user prompt: $user_prompt" >&2; exit 2; }
out_dir="$repo_root/outputs/classification/$family"
mkdir -p "$out_dir"

UV_PROJECT_ENVIRONMENT="$repo_root/.venv-$family" \
  uv run --locked --python 3.12 --group "$family" python -m expertlens.harvest \
  --model "$target" --output "$out_dir/harvest.json"

UV_PROJECT_ENVIRONMENT="$repo_root/.venv-qwen" \
  uv run --locked --python 3.12 --group qwen python -m expertlens.classify \
  --harvest "$out_dir/harvest.json" --classifier "$classifier" \
  --system-prompt "$system_prompt" --user-prompt "$user_prompt" \
  --output-dir "$out_dir"

echo "Classification: $out_dir"

#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/plot_tsne.sh MODEL_ID LAYER

MODEL_ID must be one of:
  Qwen/Qwen3-VL-30B-A3B-Instruct
  moonshotai/Kimi-VL-A3B-Instruct
  google/gemma-4-26B-A4B-it

LAYER is one nonnegative decoder layer index. Figures are saved under
outputs/figures/<family>/layer_<number>/.
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -ne 2 ]]; then usage >&2; exit 2; fi

model_id=$1
layer=$2
case "$model_id" in
  Qwen/Qwen3-VL-30B-A3B-Instruct) family=qwen ;;
  moonshotai/Kimi-VL-A3B-Instruct) family=kimi ;;
  google/gemma-4-26B-A4B-it) family=gemma ;;
  *) echo "Unsupported model ID: $model_id" >&2; usage >&2; exit 2 ;;
esac
if [[ ! $layer =~ ^[0-9]+$ ]]; then
  echo "LAYER must be a nonnegative integer: $layer" >&2
  exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export UV_PROJECT_ENVIRONMENT="$repo_root/.venv-$family"
# t-SNE runs on the CPU; large hosts can exceed OpenBLAS's thread limit.
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
out_dir="$repo_root/outputs/figures/$family/layer_$layer"
mkdir -p "$out_dir"

uv run --locked --python 3.12 --group "$family" python -m tsne_plot \
  --model-id "$model_id" --layer "$layer" --out-dir "$out_dir"

echo "Figure: $out_dir/modality_joint_tsne_special_L${layer}.png"

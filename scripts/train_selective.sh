#!/usr/bin/env bash
# Continual GSPO: math -> medicine -> remotesensing; train nonexperts and selected experts.
set -euo pipefail

invocation_dir=$PWD
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ ${1:-} == --help ]]; then
  echo 'Usage: bash scripts/train_selective.sh MODEL MANIFEST_ROOT RUN_ID'
  exit 0
fi
if (( $# != 3 )); then
  echo 'Usage: bash scripts/train_selective.sh MODEL MANIFEST_ROOT RUN_ID' >&2
  exit 2
fi
base_model=$1
case $base_model in
  Qwen/Qwen3-VL-30B-A3B-Instruct)
    external_lib=null; torch_compile=True
    temperature=1.0; top_k=-1; presence_penalty=1.5
    stop_token_ids='[151645,151643]'
    ;;
  moonshotai/Kimi-VL-A3B-Instruct)
    external_lib=verl.utils.kimi_transformers_compat; torch_compile=False
    temperature=0.2; top_k=50; presence_penalty=0.0
    stop_token_ids='[163586,163585]'
    ;;
  *) echo "Unsupported model: $base_model" >&2; exit 2 ;;
esac
manifest_root=$2
[[ $manifest_root == /* ]] || manifest_root=$invocation_dir/$manifest_root
[[ -d $manifest_root ]] || { echo "Missing manifest directory: $manifest_root" >&2; exit 1; }
manifest_root=$(realpath -e -- "$manifest_root")
run_id=$3
data_repo=${TRAIN_DATA_REPO:-dmarsili/ExpertLens-Training-Data}
data_revision=${TRAIN_DATA_REVISION:-287cd263ec53324822f9594acc35815a1117ca9c}
steps=${STAGE_STEPS:-200}
seed=${TRAIN_SEED:-22}
project=${PROJECT_NAME:-expertlens_training}
logger=${TRAIN_LOGGER:-'["console"]'}
checkpoint_root=$root/outputs/checkpoints/$project/$run_id
merged_root=$checkpoint_root/merged_hf
export UV_PROJECT_ENVIRONMENT="$root/.venv-train"
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray-${USER:-expertlens}}
stages=(math med remotesensing)
manifests=(math medicine remotesensing)
subsets=(math medical remote-sensing)
for domain in "${manifests[@]}"; do
  manifest=$manifest_root/$domain.json
  [[ -f $manifest ]] || { echo "Missing ExpertLens manifest: $manifest" >&2; exit 1; }
done
mkdir -p "$RAY_TMPDIR" "$merged_root"

if [[ ${DRY_RUN:-0} != 1 ]]; then
  uv sync --locked --python 3.12 --group train
fi

model=$base_model
for i in "${!stages[@]}"; do
  stage=${stages[$i]}
  id=$(printf '%02d' "$((i + 1))")-$stage
  manifest=$manifest_root/${manifests[$i]}.json
  checkpoint=$checkpoint_root/$id
  actor=$checkpoint/global_step_${steps}/actor
  merged=$merged_root/step$(((i + 1) * steps))-$stage

  if [[ ! -f $merged/config.json ]]; then
    if [[ ! -d $actor || $(cat "$checkpoint/latest_checkpointed_iteration.txt" 2>/dev/null || true) != "$steps" ]]; then
      subset=${subsets[$i]}
      if [[ ${DRY_RUN:-0} == 1 ]]; then
        parquet="<HF cache: $data_repo/data/$subset/train.parquet>"
      else
        parquet=$(uv run --locked --no-sync --python 3.12 --group train python - "$data_repo" "$data_revision" "$subset" <<'PYCODE'
import sys
from huggingface_hub import hf_hub_download

repo, revision, subset = sys.argv[1:]
print(hf_hub_download(
    repo_id=repo, repo_type="dataset", revision=revision,
    filename=f"data/{subset}/train.parquet",
))
PYCODE
)
      fi
      cmd=(uv run --locked --no-sync --python 3.12 --group train python -m verl.trainer.main_ppo
        algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False
        algorithm.norm_adv_by_std_in_grpo=True
        data.train_files="$parquet" data.val_files="$parquet"
        data.train_batch_size=${TRAIN_BATCH_SIZE:-32} data.shuffle=True data.seed="$seed"
        data.max_prompt_length=1024 data.max_response_length=2000
        data.filter_overlong_prompts=True data.truncation=error data.image_key=images
        data.trust_remote_code=True
        actor_rollout_ref.model.path="$model"
        actor_rollout_ref.model.external_lib="$external_lib"
        actor_rollout_ref.model.trust_remote_code=True
        actor_rollout_ref.model.use_remove_padding=True
        actor_rollout_ref.model.enable_gradient_checkpointing=False
        actor_rollout_ref.model.enable_activation_offload=False
        +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2
        actor_rollout_ref.actor.strategy=fsdp
        actor_rollout_ref.actor.use_torch_compile="$torch_compile"
        actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-1e-5}
        actor_rollout_ref.actor.optim.weight_decay=0
        actor_rollout_ref.actor.optim.lr_scheduler_type=constant
        actor_rollout_ref.actor.optim.override_optimizer_config='{foreach: True}'
        actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-32}
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
        actor_rollout_ref.actor.use_dynamic_bsz=False
        actor_rollout_ref.actor.shuffle=False
        actor_rollout_ref.actor.data_loader_seed="$seed"
        actor_rollout_ref.actor.freeze_vision_tower=True
        actor_rollout_ref.actor.loss_agg_mode=token-mean
        actor_rollout_ref.actor.policy_loss.loss_mode=gspo
        actor_rollout_ref.actor.clip_ratio_low=0.2
        actor_rollout_ref.actor.clip_ratio_high=0.28
        actor_rollout_ref.actor.use_kl_loss=False
        actor_rollout_ref.actor.entropy_coeff=0
        actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
        actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
        actor_rollout_ref.actor.fsdp_config.use_orig_params=True
        actor_rollout_ref.actor.fsdp_config.use_torch_compile="$torch_compile"
        actor_rollout_ref.actor.fsdp_config.param_offload=True
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
        actor_rollout_ref.actor.fsdp_config.selective_expert_manifest_path="$manifest"
        +actor_rollout_ref.actor.fsdp_config.selective_expert_freeze_unselected_only=True
        +actor_rollout_ref.actor.fsdp_config.selective_expert_train_router=False
        +actor_rollout_ref.actor.fsdp_config.selective_expert_train_attention=False
        actor_rollout_ref.actor.fsdp_config.selective_expert_log_path="$checkpoint/selective_experts_applied.json"
        actor_rollout_ref.rollout.name=vllm
        actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP:-2}
        actor_rollout_ref.rollout.gpu_memory_utilization=0.7
        actor_rollout_ref.rollout.load_format=dummy
        actor_rollout_ref.rollout.layered_summon=False
        actor_rollout_ref.rollout.n=${ROLLOUT_N:-5}
        actor_rollout_ref.rollout.do_sample=True
        actor_rollout_ref.rollout.temperature="$temperature"
        actor_rollout_ref.rollout.top_p=1.0
        actor_rollout_ref.rollout.top_k="$top_k"
        +actor_rollout_ref.rollout.presence_penalty="$presence_penalty"
        actor_rollout_ref.rollout.seed="$seed"
        actor_rollout_ref.rollout.stop_token_ids="$stop_token_ids"
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
        +actor_rollout_ref.ref.ref_model_path="$base_model"
        actor_rollout_ref.ref.strategy=fsdp
        actor_rollout_ref.ref.use_torch_compile="$torch_compile"
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
        actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
        actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
        actor_rollout_ref.ref.fsdp_config.dtype=bfloat16
        actor_rollout_ref.ref.fsdp_config.use_torch_compile="$torch_compile"
        actor_rollout_ref.ref.fsdp_config.param_offload=True
        reward.reward_manager.name=dapo
        +reward.reward_kwargs.overlong_buffer_cfg.enable=True
        +reward.reward_kwargs.overlong_buffer_cfg.len=500
        +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0
        +reward.reward_kwargs.overlong_buffer_cfg.log=True
        +reward.reward_kwargs.max_resp_len=2000
        trainer.balance_batch=True
        trainer.logger="$logger"
        trainer.project_name="$project" trainer.experiment_name="$run_id-$id"
        trainer.default_local_dir="$checkpoint"
        trainer.n_gpus_per_node=${NGPUS_PER_NODE:-8} trainer.nnodes=${NNODES:-1}
        trainer.save_freq=${SAVE_FREQ:-40} trainer.test_freq=500
        trainer.val_before_train=False trainer.total_epochs="$steps"
        trainer.total_training_steps="$steps" trainer.resume_mode=auto
        trainer.rollout_data_dir="$root/outputs/rollouts/$run_id/$id"
        trainer.rollout_samples_to_dump=32
        +ray_kwargs.ray_init._temp_dir="$RAY_TMPDIR"
        +ray_kwargs.ray_init.runtime_env.working_dir="$root"
      )
      if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; else "${cmd[@]}"; fi
    fi
    merge=(uv run --locked --no-sync --python 3.12 --group train python -m verl.model_merger merge
      --backend fsdp --local_dir "$actor" --target_dir "$merged" --trust-remote-code)
    if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${merge[@]}"; echo; else "${merge[@]}"; fi
  fi
  model=$merged
  echo "$id -> $model"
done

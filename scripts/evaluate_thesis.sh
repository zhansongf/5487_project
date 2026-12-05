#!/usr/bin/env bash
# Run one thesis configuration with the same benchmark settings in each mode.
set -eo pipefail
if [[ -f /etc/network_turbo ]]; then
  source /etc/network_turbo >/dev/null 2>&1
fi
set -u
if (( $# < 3 )); then
  echo 'Usage: evaluate_thesis.sh MODE GAMMA RUN_DIR [additional flags]' >&2
  exit 2
fi
mode=$1
gamma=$2
run_dir=$3
shift 3
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
root=${AUTODL_ROOT:-/root/autodl-tmp}
export OMP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$root/lerobot-env-records/libero-config}
"${PYTHON_BIN:-$root/envs/lerobot/bin/python}" "$script_dir/eval_thesis.py" \
  --mode "$mode" --gamma "$gamma" --trace-dir "$run_dir/actions" \
  --seed=1000 --env.type=libero --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --eval.batch_size=1 --eval.n_episodes=10 --env.max_parallel_tasks=1 \
  --policy.path="${MODEL_DIR:-$root/models/pi0_libero_finetuned_v044}" \
  --policy.n_action_steps=10 --policy.device=cuda --policy.compile_model=false \
  --output_dir="$run_dir/eval" "$@"

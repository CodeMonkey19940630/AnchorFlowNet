#!/bin/bash
#SBATCH --job-name=geohard_sensitivity_eval
#SBATCH --output=/users/dwdh0363/Projects/AnchorFlowNet/geohard_sensitivity/slurm_logs/%x_%j.out
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G

# Evaluates CD/HD/P2F for one Table 8 GeoHard-sensitivity config.
#
# Must run under SLURM, not directly on a login node: an earlier attempt to
# eval directly on login3 (outside sbatch) was silently killed partway
# through by the login node's process policy, with no error/traceback in its
# own log - just stopped writing output. Full-test-set eval takes ~15 min,
# which is apparently past whatever a login node tolerates for a GPU job.
#
# Required env vars (set by geohard_sensitivity/submit_all_eval.py):
#   CONFIG_NAME, TEST_PKL_PATH, DFMR_WEIGHT_PATH, SAVE_DIR, PLSC_WEIGHT_PATH

set -euo pipefail

cd /users/dwdh0363/Projects/AnchorFlowNet

module load miniforge/24.7.1
conda activate AnchorFlowNet
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

: "${CONFIG_NAME:?CONFIG_NAME must be set}"
: "${TEST_PKL_PATH:?TEST_PKL_PATH must be set}"
: "${DFMR_WEIGHT_PATH:?DFMR_WEIGHT_PATH must be set}"
: "${SAVE_DIR:?SAVE_DIR must be set}"
: "${PLSC_WEIGHT_PATH:?PLSC_WEIGHT_PATH must be set}"

for f in "${TEST_PKL_PATH}" "${DFMR_WEIGHT_PATH}" "${PLSC_WEIGHT_PATH}"; do
  if [[ ! -f "${f}" ]]; then
    echo "Required file not found: ${f}" >&2
    exit 1
  fi
done

echo "=== GeoHard sensitivity eval: ${CONFIG_NAME} ==="

python -u eval_anchorflownet.py \
  --test_pkl_path "${TEST_PKL_PATH}" \
  --weight_path "${DFMR_WEIGHT_PATH}" \
  --run_names "${CONFIG_NAME}" \
  --save_dir "${SAVE_DIR}" \
  --up_rate 8 \
  --plsc_weight_path "${PLSC_WEIGHT_PATH}" \
  --plsc_max_up_rate 8 \
  --plsc_num_neighbors 16 \
  --plsc_hidden_dim 128 \
  --plsc_residual_scale 0.05 \
  --plsc_slot_attention_temperature 1.0 \
  --plsc_transformer_depth 3 \
  --plsc_num_heads 4 \
  --plsc_context_mask_ratio 0.20 \
  --plsc_completion_scale 0.35 \
  --plsc_preserve_anchor_slot true \
  --plsc_dropout 0.0 \
  --dfmr_sa1_npoint 1024 \
  --dfmr_sa2_npoint 256 \
  --dfmr_sa3_npoint 64 \
  --dfmr_sa4_npoint 16

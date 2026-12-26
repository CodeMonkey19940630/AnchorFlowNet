#!/bin/bash
#SBATCH --job-name=geohard_sensitivity
#SBATCH --output=/users/dwdh0363/Projects/AnchorFlowNet/geohard_sensitivity/slurm_logs/%x_%j.out
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G

# Trains the DFMR refinement stage for one Table 8 GeoHard-sensitivity config
# (gamma, r_h, r_d), reusing the frozen PLSC checkpoint shared by the
# whole sweep. Across the 6 new configs trained by this script, the GeoHard
# config is the only thing that varies.
#
# The hyperparameters below mirror the ones used for the existing
# default-config (gamma=1.0, r_h=0.25, r_d=0.08) baseline checkpoint, but that
# baseline was NOT trained by this script: it is the curriculum checkpoint,
# trained on a mix of FPS ShapeNet and GeoHard batches, while each job here
# trains on its own GeoHard split only (see the note in configs.py).
#
# Required env vars (set by geohard_sensitivity/submit_all_training.py):
#   CONFIG_NAME, TRAIN_PKL_PATH, VALID_PKL_PATH, OUT_PATH, PLSC_WEIGHT_PATH

set -euo pipefail

cd /users/dwdh0363/Projects/AnchorFlowNet

module load miniforge/24.7.1
conda activate AnchorFlowNet
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

: "${CONFIG_NAME:?CONFIG_NAME must be set}"
: "${TRAIN_PKL_PATH:?TRAIN_PKL_PATH must be set}"
: "${VALID_PKL_PATH:?VALID_PKL_PATH must be set}"
: "${OUT_PATH:?OUT_PATH must be set}"
: "${PLSC_WEIGHT_PATH:?PLSC_WEIGHT_PATH must be set}"

BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"

for f in "${TRAIN_PKL_PATH}" "${VALID_PKL_PATH}" "${PLSC_WEIGHT_PATH}"; do
  if [[ ! -f "${f}" ]]; then
    echo "Required file not found: ${f}" >&2
    exit 1
  fi
done

echo "=== GeoHard sensitivity training: ${CONFIG_NAME} ==="
echo "train_pkl=${TRAIN_PKL_PATH}"
echo "valid_pkl=${VALID_PKL_PATH}"
echo "out_path=${OUT_PATH}"

python -u train_dfmr.py \
  --seed 21 \
  --train_pkl_path "${TRAIN_PKL_PATH}" \
  --valid_pkl_path "${VALID_PKL_PATH}" \
  --valid_normalize true \
  --up_rate 8 \
  --epochs 32 \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --lr 0.0001 \
  --lr_step_size 4 \
  --lr_gamma 0.5 \
  --plsc_weight_path "${PLSC_WEIGHT_PATH}" \
  --valid_steps 5 \
  --valid_every 1 \
  --max_valid_samples 0 \
  --max_train_batches 0 \
  --min_refine_improvement 0.0 \
  --cd_loss_weight 100000.0 \
  --cd_loss_sample_num 0 \
  --refine_objective flow_cd \
  --flow_loss_weight 1.0 \
  --train_unroll_steps 5 \
  --train_unroll_clamp true \
  --identity_loss_weight 0.0 \
  --no_worse_loss_weight 0.0 \
  --alignment_distance_metric chamfer \
  --alignment_lambda_dir 0.10 \
  --alignment_distance_weight 1.0 \
  --alignment_chamfer_squared true \
  --alignment_normalize_distance false \
  --alignment_match_batch_size 1 \
  --alignment_sinkhorn_temperature 0.05 \
  --alignment_sinkhorn_iterations 30 \
  --alignment_mode hard \
  --alignment_warmup_epochs 1 \
  --alignment_ramp_epochs 4 \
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
  --dfmr_sa4_npoint 16 \
  --out_path "${OUT_PATH}"

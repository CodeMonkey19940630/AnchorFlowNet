#!/bin/bash
#SBATCH --job-name=plsc_256_2048_x8
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G

# Trains the Stage-I PLSC network from scratch for 256 -> 2048 (x8) upsampling
# on the standard (FPS-input) ShapeNet split.
#
# The defaults reproduce the settings stored in
# weight/shapenet_256_to_2048_x8/best_valid_plsc.pth: 32 epochs, batch size 16,
# LR halved every 8 epochs, 16 neighbors, no repulsion loss. Every value can be
# overridden through an environment variable.
#
# FPS_CYCLE_WEIGHT defaults to 0 here: the arguments stored in that checkpoint
# contain no FPS-cycle entry, so it is assumed to have been trained without the
# FPS-cycle consistency loss (train_plsc.py itself defaults to 0.005).

cd /users/dwdh0363/Projects/AnchorFlowNet

module load miniforge/24.7.1
conda activate AnchorFlowNet
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"

PKL_DIR="${PKL_DIR:-/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data}"
TRAIN_PKL_PATH="${TRAIN_PKL_PATH:-${PKL_DIR}/shapenet_train.pkl}"
VALID_PKL_PATH="${VALID_PKL_PATH:-${PKL_DIR}/shapenet_valid.pkl}"

UP_RATE="${UP_RATE:-8}"
MAX_UP_RATE="${MAX_UP_RATE:-${UP_RATE}}"
NUM_NEIGHBORS="${NUM_NEIGHBORS:-16}"
COMPLETION_SCALE="${COMPLETION_SCALE:-0.35}"
PRESERVE_ANCHOR_SLOT="${PRESERVE_ANCHOR_SLOT:-true}"

EPOCHS="${EPOCHS:-32}"
LR="${LR:-0.0001}"
LR_STEP_SIZE="${LR_STEP_SIZE:-8}"
LR_GAMMA="${LR_GAMMA:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAIN_CD_SAMPLE_NUM="${TRAIN_CD_SAMPLE_NUM:-4096}"

REPULSION_WEIGHT="${REPULSION_WEIGHT:-0.0}"
REPULSION_SAMPLE_NUM="${REPULSION_SAMPLE_NUM:-1024}"
REPULSION_K="${REPULSION_K:-5}"
REPULSION_RADIUS="${REPULSION_RADIUS:-0.02}"
VALID_REPULSION_WEIGHT="${VALID_REPULSION_WEIGHT:-${REPULSION_WEIGHT}}"
VALID_REPULSION_SAMPLE_NUM="${VALID_REPULSION_SAMPLE_NUM:-256}"
FPS_CYCLE_WEIGHT="${FPS_CYCLE_WEIGHT:-0.0}"

OUT_PATH="${OUT_PATH:-./output/train_plsc_shapenet_256_to_2048_x8}"

for pkl_path in "${TRAIN_PKL_PATH}" "${VALID_PKL_PATH}"; do
  if [[ ! -f "${pkl_path}" ]]; then
    echo "PKL not found: ${pkl_path}" >&2
    exit 1
  fi
done

python -u train_plsc.py \
  --seed 21 \
  --train_pkl_path "${TRAIN_PKL_PATH}" \
  --valid_pkl_path "${VALID_PKL_PATH}" \
  --valid_normalize true \
  --up_rate "${UP_RATE}" \
  --max_up_rate "${MAX_UP_RATE}" \
  --num_neighbors "${NUM_NEIGHBORS}" \
  --hidden_dim 128 \
  --residual_scale 0.05 \
  --slot_attention_temperature 1.0 \
  --transformer_depth 3 \
  --num_heads 4 \
  --context_mask_ratio 0.20 \
  --completion_scale "${COMPLETION_SCALE}" \
  --preserve_anchor_slot "${PRESERVE_ANCHOR_SLOT}" \
  --dropout 0.0 \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --lr "${LR}" \
  --lr_step_size "${LR_STEP_SIZE}" \
  --lr_gamma "${LR_GAMMA}" \
  --train_cd_sample_num "${TRAIN_CD_SAMPLE_NUM}" \
  --chunk_size 1024 \
  --residual_reg_weight 0.1 \
  --repulsion_weight "${REPULSION_WEIGHT}" \
  --repulsion_sample_num "${REPULSION_SAMPLE_NUM}" \
  --repulsion_k "${REPULSION_K}" \
  --repulsion_radius "${REPULSION_RADIUS}" \
  --valid_repulsion_weight "${VALID_REPULSION_WEIGHT}" \
  --valid_repulsion_sample_num "${VALID_REPULSION_SAMPLE_NUM}" \
  --fps_cycle_weight "${FPS_CYCLE_WEIGHT}" \
  --fps_cycle_source all \
  --valid_every 1 \
  --max_valid_samples 0 \
  --out_path "${OUT_PATH}"

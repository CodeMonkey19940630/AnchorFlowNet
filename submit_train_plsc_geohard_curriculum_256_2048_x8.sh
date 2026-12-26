#!/bin/bash
#SBATCH --job-name=plsc_geohard_curriculum_256_2048
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G

cd /users/dwdh0363/Projects/AnchorFlowNet

module load miniforge/24.7.1
conda activate AnchorFlowNet
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"

SIMPLE_PKL_DIR="${SIMPLE_PKL_DIR:-/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data}"
HARD_PKL_DIR="${HARD_PKL_DIR:-/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data_cndhard_256_2048}"
SIMPLE_TRAIN_PKL_PATH="${SIMPLE_TRAIN_PKL_PATH:-${SIMPLE_PKL_DIR}/shapenet_train.pkl}"
SIMPLE_VALID_PKL_PATH="${SIMPLE_VALID_PKL_PATH:-${SIMPLE_PKL_DIR}/shapenet_valid.pkl}"
HARD_TRAIN_PKL_PATH="${HARD_TRAIN_PKL_PATH:-${HARD_PKL_DIR}/shapenet_train.pkl}"
HARD_VALID_PKL_PATH="${HARD_VALID_PKL_PATH:-${HARD_PKL_DIR}/shapenet_valid.pkl}"

UP_RATE="${UP_RATE:-8}"
MAX_UP_RATE="${MAX_UP_RATE:-${UP_RATE}}"
NUM_NEIGHBORS="${NUM_NEIGHBORS:-16}"
COMPLETION_SCALE="${COMPLETION_SCALE:-0.35}"
PRESERVE_ANCHOR_SLOT="${PRESERVE_ANCHOR_SLOT:-true}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAIN_CD_SAMPLE_NUM="${TRAIN_CD_SAMPLE_NUM:-2048}"

HARD_RATIO_START="${HARD_RATIO_START:-0.10}"
HARD_RATIO_END="${HARD_RATIO_END:-0.50}"
HARD_RATIO_WARMUP_EPOCHS="${HARD_RATIO_WARMUP_EPOCHS:-32}"
HARD_RATIO_SCHEDULE="${HARD_RATIO_SCHEDULE:-linear}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-0}"

REPULSION_WEIGHT="${REPULSION_WEIGHT:-0.05}"
REPULSION_SAMPLE_NUM="${REPULSION_SAMPLE_NUM:-512}"
REPULSION_K="${REPULSION_K:-5}"
REPULSION_RADIUS="${REPULSION_RADIUS:-0.02}"
VALID_REPULSION_WEIGHT="${VALID_REPULSION_WEIGHT:-${REPULSION_WEIGHT}}"
VALID_REPULSION_SAMPLE_NUM="${VALID_REPULSION_SAMPLE_NUM:-256}"

PLSC_WEIGHT_PATH="${PLSC_WEIGHT_PATH:-/users/dwdh0363/Projects/AnchorFlowNet/weight/shapenet_256_to_2048_x8/best_valid_plsc.pth}"
SIMPLE_BASELINE_CD="${SIMPLE_BASELINE_CD:-0.00010174276011678298}"
SIMPLE_CD_TOLERANCE="${SIMPLE_CD_TOLERANCE:-0.02}"
OUT_PATH="${OUT_PATH:-./output/train_plsc_shapenet_geohard_curriculum_256_to_2048_x8}"

for pkl_path in \
  "${SIMPLE_TRAIN_PKL_PATH}" \
  "${SIMPLE_VALID_PKL_PATH}" \
  "${HARD_TRAIN_PKL_PATH}" \
  "${HARD_VALID_PKL_PATH}"; do
  if [[ ! -f "${pkl_path}" ]]; then
    echo "PKL not found: ${pkl_path}" >&2
    exit 1
  fi
done

if [[ -n "${PLSC_WEIGHT_PATH}" && ! -f "${PLSC_WEIGHT_PATH}" ]]; then
  echo "Initial checkpoint not found: ${PLSC_WEIGHT_PATH}" >&2
  exit 1
fi

python -u train_plsc_geohard_curriculum.py \
  --seed 21 \
  --simple_train_pkl_path "${SIMPLE_TRAIN_PKL_PATH}" \
  --hard_train_pkl_path "${HARD_TRAIN_PKL_PATH}" \
  --simple_valid_pkl_path "${SIMPLE_VALID_PKL_PATH}" \
  --hard_valid_pkl_path "${HARD_VALID_PKL_PATH}" \
  --valid_normalize true \
  --up_rate "${UP_RATE}" \
  --hard_ratio_start "${HARD_RATIO_START}" \
  --hard_ratio_end "${HARD_RATIO_END}" \
  --hard_ratio_warmup_epochs "${HARD_RATIO_WARMUP_EPOCHS}" \
  --hard_ratio_schedule "${HARD_RATIO_SCHEDULE}" \
  --steps_per_epoch "${STEPS_PER_EPOCH}" \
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
  --epochs 64 \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --lr 0.0001 \
  --lr_step_size 8 \
  --lr_gamma 0.5 \
  --weight_path "${PLSC_WEIGHT_PATH}" \
  --train_cd_sample_num "${TRAIN_CD_SAMPLE_NUM}" \
  --chunk_size 1024 \
  --residual_reg_weight 0.1 \
  --repulsion_weight "${REPULSION_WEIGHT}" \
  --repulsion_sample_num "${REPULSION_SAMPLE_NUM}" \
  --repulsion_k "${REPULSION_K}" \
  --repulsion_radius "${REPULSION_RADIUS}" \
  --valid_repulsion_weight "${VALID_REPULSION_WEIGHT}" \
  --valid_repulsion_sample_num "${VALID_REPULSION_SAMPLE_NUM}" \
  --fps_cycle_weight 0.005 \
  --fps_cycle_source all \
  --valid_every 1 \
  --max_valid_samples 0 \
  --simple_baseline_cd "${SIMPLE_BASELINE_CD}" \
  --simple_cd_tolerance "${SIMPLE_CD_TOLERANCE}" \
  --out_path "${OUT_PATH}"

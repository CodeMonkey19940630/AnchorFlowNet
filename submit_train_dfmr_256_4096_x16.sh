#!/bin/bash
#SBATCH --job-name=dfmr_256_4096_x16
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G

cd /users/dwdh0363/Projects/AnchorFlowNet

module load miniforge/24.7.1
conda activate AnchorFlowNet
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH}"

PLSC_WEIGHT_PATH="${PLSC_WEIGHT_PATH:-/users/dwdh0363/Projects/AnchorFlowNet/weight/shapenet_256_to_4096_x16/best_valid_plsc.pth}"
if [[ ! -f "${PLSC_WEIGHT_PATH}" ]]; then
  echo "PLSC checkpoint not found: ${PLSC_WEIGHT_PATH}" >&2
  echo "Set PLSC_WEIGHT_PATH to a x16 best_valid_plsc.pth checkpoint." >&2
  exit 1
fi

python -u train_dfmr.py \
  --seed 21 \
  --train_pkl_path /mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data_256_4096/shapenet_train.pkl \
  --valid_pkl_path /mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data_256_4096/shapenet_valid.pkl \
  --valid_normalize true \
  --up_rate 16 \
  --epochs 32 \
  --batch_size 4 \
  --num_workers 4 \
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
  --cd_loss_sample_num 2048 \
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
  --plsc_max_up_rate 16 \
  --plsc_num_neighbors 48 \
  --plsc_hidden_dim 128 \
  --plsc_residual_scale 0.05 \
  --plsc_slot_attention_temperature 1.0 \
  --plsc_transformer_depth 3 \
  --plsc_num_heads 4 \
  --plsc_context_mask_ratio 0.20 \
  --plsc_completion_scale 0.35 \
  --plsc_preserve_anchor_slot true \
  --plsc_dropout 0.0 \
  --dfmr_sa1_npoint 2048 \
  --dfmr_sa2_npoint 256 \
  --dfmr_sa3_npoint 64 \
  --dfmr_sa4_npoint 16 \
  --out_path ./output/train_dfmr_shapenet_256_to_4096_x16

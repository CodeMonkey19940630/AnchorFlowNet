# AnchorFlowNet

**AnchorFlowNet: Extreme Point Cloud Upsampling via Point-Anchored Completion and Distribution-Aware Flow Matching**

Guowei Fu<sup>1</sup>, Wenhao Rao<sup>1</sup>, Zhengyezi Wang<sup>1</sup>, Dening Lu<sup>2</sup>, Honghua Chen<sup>3</sup>, Qian Xie<sup>1,*</sup>

<sup>1</sup>University of Leeds &nbsp; <sup>2</sup>University of Calgary &nbsp; <sup>3</sup>Lingnan University &nbsp; <sup>*</sup>Corresponding author

Accepted at AAAI-27. [[Paper on arXiv]](https://arxiv.org/abs/2612.12213)

This is the official PyTorch implementation. It contains the training, inference and evaluation code for 8× (256 → 2,048 points) and 16× (256 → 4,096 points) upsampling, the GeoHard tool that builds difficulty-aware sparse inputs, and trained checkpoints.

## What AnchorFlowNet does

Most upsampling networks interpolate between input points, so they need every point to have a reliable local neighbourhood. *Extreme Point Cloud Upsampling* (EPU) is the regime where this fails: the input has very few points (256 here), and the support around thin structures and sharp edges is largely missing.

AnchorFlowNet treats every input point as an anchor and works in two stages, `P_in → P0 → P_out`:

- **Stage I: PLSC, point-anchored local support completion** ([models/plsc.py](models/plsc.py)). The K nearest neighbours of each anchor are encoded into one patch token. A Transformer models the context across anchors, with a fraction of the tokens masked during training. Each anchor then owns `r` support slots: slot 0 keeps the input point unchanged, and the other `r − 1` slots predict offsets by attending to the tokens of neighbouring anchors. The output `P0` is a dense cloud that still contains every input point.
- **Stage II: DFMR, distribution-aware flow matching refinement** ([models/dfmr.py](models/dfmr.py), [models/distribution_aware_alignment.py](models/distribution_aware_alignment.py)). PLSC is frozen. During training, `P0` is matched to the ground truth by Sinkhorn alignment, with a cost that combines point distance and agreement with the descent direction of the Chamfer distance. The matched pairs define straight transport paths, and a time-conditioned velocity field is trained on them by flow matching. At inference the field is integrated with five Euler steps. This stage is meant to make the point distribution more even while largely keeping the geometry recovered by PLSC.
- **GeoHard** ([data_tools/generate_geohard.py](data_tools/generate_geohard.py)). An offline protocol that builds harder sparse inputs for training and evaluation. It scores every ground-truth point by curvature, normal variation and local density, and removes points from high-score regions first. A coarse set of anchors is protected to keep global coverage, and a few detail anchors are protected inside the hard regions. The result is still an exact 256-point subset of the target. GeoHard changes only the data: the network and the inference procedure stay the same.

## Repository layout

```
AnchorFlowNet/
├── models/
│   ├── plsc.py                              # Stage I network (PLSC)
│   ├── dfmr.py                              # Stage II velocity field (DFMR)
│   ├── distribution_aware_alignment.py      # Sinkhorn alignment that builds the flow-matching targets
│   ├── chamfer_distance.py, fps.py          # Chamfer distance and farthest point sampling in plain PyTorch
│   └── interpolation.py, modules.py         # midpoint-interpolation baseline, PointNet++-style building blocks
├── dataset/dataset.py                       # pkl-based dataset, normalisation, augmentation
├── data_tools/
│   ├── raw_data_process.py                  # raw point clouds -> nested-FPS pairs and train/valid/test pkl files
│   ├── raw_data_verify.py                   # sanity checks on a generated pkl
│   ├── generate_geohard.py                  # GeoHard sparse-input construction
│   └── example_generation.py                # copies a few test pairs into example/
├── train_plsc.py                            # Stage I training
├── train_dfmr.py                            # Stage II training (PLSC frozen)
├── train_plsc_geohard_curriculum.py         # GeoHard-aware fine-tuning of PLSC
├── infer_anchorflownet.py                   # upsamples one ShapeNet sample and saves PLY files
├── infer_anchorflownet_scanobjectnn.py      # zero-shot upsampling of ScanObjectNN scans
├── eval_anchorflownet.py                    # CD / HD / P2F / U@p of PLSC and PLSC + DFMR
├── eval_plsc.py                             # the same metrics for Stage I alone, plus a midpoint baseline
├── eval_dfmr_worst10_uniformity.py          # DFMR ablation on all patches and on the worst 10% (Table 3)
├── geohard_sensitivity/                     # GeoHard parameter sweep (Table 8)
├── emd_assignment/                          # third-party EMD approximation module by Minghua Liu; not used by the scripts above
├── submit_train_*.sh                        # the Slurm scripts we used for training
├── weight/                                  # released checkpoints
├── data/                                    # empty; a place for your datasets (it can serve as $DATA_ROOT)
├── example/                                 # empty; default output folder of the inference scripts
└── output/                                  # empty; default output folder of training and evaluation
```

## Installation

```bash
git clone https://github.com/CodeMonkey19940630/AnchorFlowNet.git
cd AnchorFlowNet

conda create -n AnchorFlowNet python=3.12 -y
conda activate AnchorFlowNet

# PyTorch: choose the build for your CUDA version (https://pytorch.org). We used:
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install numpy scipy tqdm einops plyfile transforms3d tensorboard h5py open3d
```

The code was developed with Python 3.12, PyTorch 2.11 and CUDA 12.6. Nothing has to be compiled: Chamfer distance, farthest point sampling and k-NN are written in plain PyTorch. `open3d` is needed only by `data_tools/raw_data_process.py`, `scipy` only by `data_tools/generate_geohard.py`, and `h5py` only for ScanObjectNN.

Run every command below from the repository root.

> **Paths.** Several scripts still carry default data paths from our own cluster. Pass your data paths explicitly, as the commands below do. Checkpoint options default to files in `weight/`.

## Data preparation

Choose a data root. All commands below use it:

```bash
export DATA_ROOT=/path/to/data
```

### ShapeNet pairs

`data_tools/raw_data_process.py` expects this raw layout:

```
$DATA_ROOT/raw_data/ShapeNet/
├── ShapeNet_PCS/<synset_id>/<model_id>/model_normalized.ply
└── Cap3D_automated_ShapeNet.csv
```

- The shapes come from [ShapeNetCore](https://shapenet.org) (55 categories; our copy has 52,472 shapes). `<synset_id>` and `<model_id>` are the ShapeNetCore folder names.
- Each `model_normalized.ply` is a point cloud sampled from one shape, with the fields `x y z nx ny nz`. Ours have 8,192 points per shape. A cloud needs at least as many points as the dense target.
- `Cap3D_automated_ShapeNet.csv` is the ShapeNet caption file of the [Cap3D dataset](https://huggingface.co/datasets/tiange/Cap3D). It has no header and one row per shape: `<synset_id>_<model_id>,<caption>`. Only shapes listed in it are processed. The captions are copied into the data records but the networks do not use them.

Build the two settings:

```bash
# 256 -> 2048 (8x)
python data_tools/raw_data_process.py --data-root $DATA_ROOT --input-pts-num 256 --up-rate 8

# 256 -> 4096 (16x)
python data_tools/raw_data_process.py --data-root $DATA_ROOT --input-pts-num 256 --up-rate 16 \
    --processed-ply-dir $DATA_ROOT/processed_data/ShapeNet_PCS_256_4096 \
    --output-dir $DATA_ROOT/pkl_of_data_256_4096
```

For each shape, farthest point sampling (FPS) first picks the dense target and then picks the 256 input points from that target, so the input is an exact subset of the target. The shapes are split 95% / 2.5% / 2.5% into train / valid / test with seed 21. With our 52,472 shapes this gives 49,848 / 1,311 / 1,313, and both settings share the same split.

The commands write:

```
$DATA_ROOT/processed_data/ShapeNet_PCS/<synset_id>/<model_id>/{input.ply, GT.ply}      # 8x pairs
$DATA_ROOT/processed_data/ShapeNet_PCS_256_4096/...                                    # 16x pairs
$DATA_ROOT/pkl_of_data/shapenet_{train,valid,test}.pkl                                 # 8x splits
$DATA_ROOT/pkl_of_data_256_4096/shapenet_{train,valid,test}.pkl                        # 16x splits
```

Each pkl file is a list of records with the keys `input_path`, `gt_path`, `sample_name`, `input_points`, `gt_points`, `up_rate`, `text` and `text_label`. The paths are absolute, so regenerate the pkl files if you move the data.

When a sample is loaded, the pair is centred at the input centroid and scaled by the largest input radius. Training adds random scaling, rotation about the upright axis, mirroring and translation.

### GeoHard inputs

GeoHard replaces the 256 input points of an existing split and keeps the dense targets:

```bash
for split in train valid test; do
  python data_tools/generate_geohard.py \
      --input-pkl $DATA_ROOT/pkl_of_data/shapenet_${split}.pkl \
      --processed-root $DATA_ROOT/processed_data \
      --hard-dataset-root $DATA_ROOT/processed_data/ShapeNet_PCS_GeoHard_256_2048 \
      --pkl-output-dir $DATA_ROOT/pkl_of_data_geohard_256_2048 \
      --output-pkl-name shapenet_${split}.pkl \
      --no-copy-gt --overwrite
done
```

The default options are the settings of Table 6 in the paper: 24 neighbours, cue weights 0.50 / 0.30 / 0.20, `--gamma 1.0`, `--hard-region-ratio 0.25`, `--detail-anchor-ratio 0.08`. `--no-copy-gt` makes the new records point to the existing `GT.ply` files instead of copying them. `--save-meta` additionally writes per-shape diagnostics (score statistics and voxel-histogram divergences).

### ScanObjectNN

For the zero-shot test on real scans, put `test_objectdataset.h5` from [ScanObjectNN](https://hkust-vgd.github.io/scanobjectnn/) (581 scans of 2,048 points) in a folder of your choice. No preprocessing is needed.

## Released checkpoints

| Folder | Setting | Training inputs |
|---|---|---|
| `weight/shapenet_256_to_2048_x8/` | 8× (256 → 2,048) | standard FPS inputs |
| `weight/shapenet_256_to_4096_x16/` | 16× (256 → 4,096) | standard FPS inputs |
| `weight/shapenet_geohard_curriculum_256_to_2048_x8/` | 8× (256 → 2,048) | FPS and GeoHard inputs mixed (GeoHard-aware model) |

Each folder holds `best_valid_plsc.pth` (Stage I) and `best_valid_dfmr.pth` (Stage II).

The 8× and 16× networks differ in two settings, so the 16× checkpoints need extra options: the PLSC neighbourhood size is 16 for 8× and 48 for 16×, and the first DFMR sampling layer keeps 1,024 points for 8× and 2,048 for 16×.

## Inference

Upsample one test shape at 8×:

```bash
python infer_anchorflownet.py \
    --pkl_path $DATA_ROOT/pkl_of_data/shapenet_test.pkl --sample_index 0 \
    --plsc_weight_path weight/shapenet_256_to_2048_x8/best_valid_plsc.pth \
    --weight_path weight/shapenet_256_to_2048_x8/best_valid_dfmr.pth \
    --save_dir example
```

At 16×:

```bash
python infer_anchorflownet.py \
    --pkl_path $DATA_ROOT/pkl_of_data_256_4096/shapenet_test.pkl --sample_index 0 \
    --plsc_weight_path weight/shapenet_256_to_4096_x16/best_valid_plsc.pth \
    --weight_path weight/shapenet_256_to_4096_x16/best_valid_dfmr.pth \
    --plsc_max_up_rate 16 --plsc_num_neighbors 48 --dfmr_sa1_npoint 2048 \
    --save_dir example --dataset_output_name shapenet_test_x16
```

The script prints the Chamfer and Hausdorff distances of `P0` and `P_out`, and writes to `<save_dir>/<dataset name>/<synset_id>/<model_id>/`:

| File | Content |
|---|---|
| `input.ply` | the 256 input points |
| `p0_plsc.ply` | Stage I output |
| `p_out_anchorflownet.ply` | final output after DFMR |
| `gt.ply` | dense ground truth |
| `comparison_colored.ply` | all of the above in one colour-coded file |
| `metadata.json` | settings and per-sample metrics |

The dataset name defaults to the pkl file name; `--dataset_output_name` overrides it. `--random_sample true` picks a random record instead of `--sample_index`.

Zero-shot upsampling of ScanObjectNN scans (each scan is reduced from 2,048 to 256 points by FPS and then upsampled back to 2,048):

```bash
python infer_anchorflownet_scanobjectnn.py \
    --h5_dir /path/to/ScanObjectNN --split test --num_samples 5 \
    --plsc_weight_path weight/shapenet_geohard_curriculum_256_to_2048_x8/best_valid_plsc.pth \
    --weight_path weight/shapenet_geohard_curriculum_256_to_2048_x8/best_valid_dfmr.pth \
    --save_dir example/scanobjectnn
```

`--num_samples 0` processes every scan, and `--class_name chair` restricts the run to one category. This script is also the pattern to follow for your own point clouds without ground truth.

## Evaluation

### Full pipeline

8× on the standard test set:

```bash
python eval_anchorflownet.py \
    --test_pkl_path $DATA_ROOT/pkl_of_data/shapenet_test.pkl \
    --plsc_weight_path weight/shapenet_256_to_2048_x8/best_valid_plsc.pth \
    --weight_path weight/shapenet_256_to_2048_x8/best_valid_dfmr.pth \
    --save_dir output/eval_x8
```

16× on the standard test set:

```bash
python eval_anchorflownet.py \
    --test_pkl_path $DATA_ROOT/pkl_of_data_256_4096/shapenet_test.pkl \
    --plsc_weight_path weight/shapenet_256_to_4096_x16/best_valid_plsc.pth \
    --weight_path weight/shapenet_256_to_4096_x16/best_valid_dfmr.pth \
    --plsc_max_up_rate 16 --plsc_num_neighbors 48 \
    --save_dir output/eval_x16
```

To evaluate on GeoHard inputs, point `--test_pkl_path` to `$DATA_ROOT/pkl_of_data_geohard_256_2048/shapenet_test.pkl`. To evaluate the GeoHard-aware model, use the two files in `weight/shapenet_geohard_curriculum_256_to_2048_x8/`.

The script reports three blocks: `p0` (Stage I output), `p_out` (after DFMR) and their difference. It writes `evaluation.log` and `metrics_by_stage_and_patch_ratio.csv` to `--save_dir`. Useful options: `--max_test_samples 100` for a quick check, and `--eval_uniformity false --eval_nuc false` to compute only the geometric metrics, which is much faster.

### Units

The script prints raw values. The tables in the paper use these conversions:

| Metric | Printed value | Table value |
|---|---|---|
| CD | mean squared nearest-neighbour distance, averaged over both directions | `1e4 × CD` |
| HD | Hausdorff distance (not squared), averaged over shapes | `1e3 × HD²` |
| P2F | see the note below | `1e3 × P2F` |
| U@p | PU-GAN-style uniformity at patch ratio p ∈ {0.4, 0.6, 0.8, 1.0, 1.2}%, over 100 patches centred on FPS seeds of the ground truth | as printed |

All metrics are computed in the normalised frame of each shape, and lower is better.

> **P2F.** The processed data has oriented points but no meshes. `eval_anchorflownet.py` therefore reports a point-to-plane proxy: the distance from each predicted point to the tangent plane at its nearest ground-truth point. This is not the point-to-mesh distance behind the P2F columns of the paper, and the two are not comparable.

The script also prints NUC, the PU-Net-style normalised uniformity coefficient. The paper does not use it.

### Stage I alone

```bash
python eval_plsc.py \
    --test_pkl_path $DATA_ROOT/pkl_of_data/shapenet_test.pkl \
    --weight_path weight/shapenet_256_to_2048_x8/best_valid_plsc.pth \
    --save_dir output/eval_plsc_x8
```

The network settings are read from the checkpoint, so the same command works for the 16× checkpoint with the 16× test pkl. The script also evaluates midpoint interpolation on the same inputs as a reference.

### DFMR ablation (Table 3)

```bash
python eval_dfmr_worst10_uniformity.py \
    --test_pkl_path $DATA_ROOT/pkl_of_data/shapenet_test.pkl \
    --plsc_weight_path weight/shapenet_256_to_2048_x8/best_valid_plsc.pth \
    --weight_path weight/shapenet_256_to_2048_x8/best_valid_dfmr.pth \
    --output_dir output/eval_dfmr_worst10
```

For every shape and patch ratio, this script selects the 10% of patches where `P0` is least uniform, and evaluates `P0` and `P_out` on all patches and on those same worst patches. It writes a summary table (`dfmr_effect_summary.md`), aggregate and per-shape CSV files, and a log. `--output_dir` must be inside `output/`.

## Training

Training has two steps: train PLSC, then train DFMR on top of the frozen PLSC. Every run creates `<out_path>/<timestamp>/` with the checkpoints in `ckpt/` and a text log plus TensorBoard events in `log/`. The checkpoint with the best validation score is saved as `ckpt/best_valid_plsc.pth` or `ckpt/best_valid_dfmr.pth`.

All runs use Adam with learning rate 1e-4 and seed 21, which are the script defaults.

### 8× (256 → 2,048)

Stage I, 32 epochs, batch size 16, learning rate halved every 8 epochs:

```bash
python train_plsc.py \
    --train_pkl_path $DATA_ROOT/pkl_of_data/shapenet_train.pkl \
    --valid_pkl_path $DATA_ROOT/pkl_of_data/shapenet_valid.pkl \
    --up_rate 8 --max_up_rate 8 --num_neighbors 16 \
    --epochs 32 --batch_size 16 --lr_step_size 8 --fps_cycle_weight 0.0 \
    --out_path output/train_plsc_shapenet_256_to_2048_x8
```

Stage II, 32 epochs, batch size 64, learning rate halved every 4 epochs:

```bash
python train_dfmr.py \
    --train_pkl_path $DATA_ROOT/pkl_of_data/shapenet_train.pkl \
    --valid_pkl_path $DATA_ROOT/pkl_of_data/shapenet_valid.pkl \
    --plsc_weight_path output/train_plsc_shapenet_256_to_2048_x8/<timestamp>/ckpt/best_valid_plsc.pth \
    --epochs 32 --batch_size 64 --lr_step_size 4 \
    --cd_loss_weight 100000 --alignment_lambda_dir 0.1 \
    --out_path output/train_dfmr_shapenet_256_to_2048_x8
```

### 16× (256 → 4,096)

Stage I, as used for the released checkpoint: 128 epochs, batch size 8, learning rate halved every 16 epochs, with a repulsion loss on all 4,096 output points:

```bash
python train_plsc.py \
    --train_pkl_path $DATA_ROOT/pkl_of_data_256_4096/shapenet_train.pkl \
    --valid_pkl_path $DATA_ROOT/pkl_of_data_256_4096/shapenet_valid.pkl \
    --up_rate 16 --max_up_rate 16 --num_neighbors 48 \
    --epochs 128 --batch_size 8 --lr_step_size 16 \
    --repulsion_weight 1.0 --repulsion_sample_num 4096 \
    --valid_repulsion_weight 1.0 --valid_repulsion_sample_num 4096 \
    --out_path output/train_plsc_shapenet_256_to_4096_x16
```

The schedule described in the paper is shorter and has no repulsion loss: use `--epochs 64 --lr_step_size 8` and drop the four repulsion options.

Stage II, 32 epochs, batch size 4, learning rate halved every 4 epochs:

```bash
python train_dfmr.py \
    --train_pkl_path $DATA_ROOT/pkl_of_data_256_4096/shapenet_train.pkl \
    --valid_pkl_path $DATA_ROOT/pkl_of_data_256_4096/shapenet_valid.pkl \
    --plsc_weight_path output/train_plsc_shapenet_256_to_4096_x16/<timestamp>/ckpt/best_valid_plsc.pth \
    --up_rate 16 --plsc_max_up_rate 16 --plsc_num_neighbors 48 --dfmr_sa1_npoint 2048 \
    --epochs 32 --batch_size 4 --lr_step_size 4 \
    --cd_loss_weight 100000 --cd_loss_sample_num 2048 --alignment_lambda_dir 0.1 \
    --out_path output/train_dfmr_shapenet_256_to_4096_x16
```

On one NVIDIA L40S, the 16× runs took about 37 hours for Stage I and 35 hours for Stage II.

### GeoHard-aware fine-tuning (8×)

This step starts from the standard 8× PLSC and fine-tunes it for 64 epochs on a mix of standard and GeoHard batches. The share of GeoHard batches rises linearly from 0.1 to 0.5 over the first 32 epochs.

```bash
python train_plsc_geohard_curriculum.py \
    --simple_train_pkl_path $DATA_ROOT/pkl_of_data/shapenet_train.pkl \
    --simple_valid_pkl_path $DATA_ROOT/pkl_of_data/shapenet_valid.pkl \
    --hard_train_pkl_path $DATA_ROOT/pkl_of_data_geohard_256_2048/shapenet_train.pkl \
    --hard_valid_pkl_path $DATA_ROOT/pkl_of_data_geohard_256_2048/shapenet_valid.pkl \
    --weight_path weight/shapenet_256_to_2048_x8/best_valid_plsc.pth \
    --up_rate 8 --simple_baseline_cd 0.00010174276011678298 \
    --out_path output/train_plsc_shapenet_geohard_curriculum_256_to_2048_x8
```

`--simple_baseline_cd` is the validation CD of the starting checkpoint on the standard split. The script writes two checkpoints. `best_valid_plsc.pth` is the best model on the GeoHard validation set among the epochs whose CD on the standard validation set stays within 2% of that baseline. `best_geohard_plsc.pth` is the best model on the GeoHard validation set without this condition. The released GeoHard-aware PLSC is the first one.

### Notes on the training settings

- **Stage II loss.** The commands above train DFMR with the flow-matching loss plus a Chamfer term on the one-step estimate of the end point, `X_t + (1 − t)·v`, weighted by `--cd_loss_weight`. Set `--cd_loss_weight 0` to train with the flow-matching loss alone.
- **Direction term.** `--alignment_lambda_dir 0.1` is the final weight of the direction term in the Sinkhorn cost. It is 0 during the first epoch and rises linearly over the next four, which is the script default.
- **FPS-cycle term.** The 8× Stage I command disables the FPS-cycle consistency loss, because the arguments stored in the released 8× checkpoint contain no entry for it. The 16× and GeoHard-aware runs use the script default of 0.005.
- **Slurm.** The five `submit_train_*.sh` files are the Slurm scripts we used. They pass the same settings as the commands above. They contain lines specific to our cluster (`cd` into the project, `module load`, `conda activate`, and data paths), so adapt them before calling `sbatch`.

## GeoHard sensitivity sweep (Table 8)

[geohard_sensitivity/](geohard_sensitivity/) varies γ, r_h and r_d one at a time. For each setting it regenerates the GeoHard data, trains a new DFMR on top of the same frozen GeoHard-aware PLSC, and evaluates on the matching GeoHard test split. The default setting reuses the released GeoHard-aware checkpoints.

Before running it, set `DATA_ROOT` and `PROJECT_ROOT` at the top of `geohard_sensitivity/configs.py`, and adapt the cluster-specific lines of `submit_train.sh` and `submit_eval.sh` in the same folder.

```bash
python geohard_sensitivity/generate_data.py               # six GeoHard variants, three splits each
python geohard_sensitivity/submit_all_training.py --yes   # six Slurm training jobs
python geohard_sensitivity/submit_all_eval.py --yes       # seven Slurm evaluation jobs
python geohard_sensitivity/aggregate_results.py           # collects CD / HD / P2F into one CSV
```

Without `--yes`, the two submit scripts only print the `sbatch` commands they would run.

## Scope of this release

The following parts of the paper are not in this repository:

- the baseline methods compared in Tables 1 and 4;
- the code for the F-score and far-region recall of Table 2, the NNI and RipleyAUC diagnostics of Table 5, and the aggregated GeoHard statistics of Table 7;
- the ablated PLSC variants of Table 2;
- the mesh-based P2F evaluation (see the note under [Units](#units));
- the script that trained the Stage II checkpoint of the GeoHard-aware model. It applied the same curriculum of standard and GeoHard batches to DFMR. `train_dfmr.py` trains DFMR on one split at a time.

## Citation

```bibtex
@inproceedings{fu2027anchorflownet,
  title     = {AnchorFlowNet: Extreme Point Cloud Upsampling via Point-Anchored Completion and Distribution-Aware Flow Matching},
  author    = {Fu, Guowei and Rao, Wenhao and Wang, Zhengyezi and Lu, Dening and Chen, Honghua and Xie, Qian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {arXiv:2612.12213}
}
```

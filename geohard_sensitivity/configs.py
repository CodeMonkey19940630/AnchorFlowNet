"""Single source of truth for the GeoHard parameter-sensitivity sweep
(Table 8, Appendix A.4 of the paper): vary gamma, r_h, r_d one at a time under
the 8x (256 -> 2048) setting and report CD/HD/P2F.

Every other script in this directory imports config/paths from here so the
naming stays consistent and there is exactly one place to look up where a
given (gamma, r_h, r_d) row's data/checkpoints/eval results live.

Naming convention: g{gamma*100:03d}_rh{r_h*100:03d}_rd{r_d*100:03d}, e.g.
gamma=1.0, r_h=0.25, r_d=0.08 -> "g100_rh025_rd008". Table 8's 9 rows repeat
the default config once in each of the three 1-D sweeps, so there are only 7
unique configs; SWEEP_CONFIGS therefore has 7 entries, not 9.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DATA_ROOT = Path("/mnt/scratch/dwdh0363/PUDM_Data")
PROJECT_ROOT = Path("/users/dwdh0363/Projects/AnchorFlowNet")

INPUT_POINTS = 256
GT_POINTS = 2048
UP_RATE = 8
SPLITS = ("train", "valid", "test")

# The existing FPS base split (not a GeoHard set) that generate_geohard.py
# thins from; already has input_points=256, gt_points=2048, up_rate=8, so no
# new base dataset needs generating.
BASE_PKL_DIR = DATA_ROOT / "pkl_of_data"

# New, sweep-only locations. Never overlaps with pre-existing directories.
SWEEP_DATA_ROOT = DATA_ROOT / "processed_data" / "GeoHard_Sensitivity_256_2048"
SWEEP_PKL_ROOT = DATA_ROOT / "pkl_of_data_geohard_sensitivity_256_2048"
SWEEP_OUTPUT_ROOT = PROJECT_ROOT / "output" / "sensitivity_dfmr_geohard_gamma_rh_rd_256_to_2048_x8"

# Pre-existing artifacts for the default row. Reused read-only, never
# regenerated or overwritten by this sweep.
#
# NOTE: the default row is therefore NOT trained the same way as the 6 new
# configs. BASELINE_DFMR_WEIGHT is the GeoHard-aware curriculum checkpoint: it
# was trained by a separate curriculum trainer (not train_dfmr.py) on a mix of
# FPS ShapeNet batches and default-config GeoHard batches, with the hard-batch
# ratio rising linearly from 0.1 to 0.5, whereas submit_train.sh trains each
# new config on its own GeoHard split only. The remaining training
# hyperparameters are identical (see submit_train.sh).
BASELINE_PKL_DIR = DATA_ROOT / "pkl_of_data_cndhard_256_2048"
BASELINE_DFMR_WEIGHT = (
    PROJECT_ROOT
    / "weight/shapenet_geohard_curriculum_256_to_2048_x8/best_valid_dfmr.pth"
)

# Frozen PLSC (Stage-I) front end, reused unmodified by every config in
# the sweep (GeoHard difficulty only changes which points survive thinning,
# not local-neighborhood interpolation, so retraining it per config would
# not isolate the effect being measured).
PLSC_WEIGHT = (
    PROJECT_ROOT
    / "weight/shapenet_geohard_curriculum_256_to_2048_x8/best_valid_plsc.pth"
)

# Table 6 defaults (Appendix A.2), held fixed across every sweep config
# except for the one parameter being varied in a given row.
FIXED_HYPERPARAMS = {
    "k_neighbors": 24,
    "curvature_weight": 0.50,
    "normal_weight": 0.30,
    "density_weight": 0.20,
    "geometry_corr_threshold": 0.75,
    "min_detail_anchors": 8,
    "support_resolution": 8,
    "detail_resolution": 16,
    "smooth_lambda": 0.25,
    "seed": 20260530,
}

BASELINE_PARAMS = (1.0, 0.25, 0.08)  # (gamma, r_h, r_d)

# Table 8's 9 rows in paper order: (gamma, r_h, r_d). (The TABLE3_ROWS name
# predates the paper's final table numbering.)
TABLE3_ROWS = [
    (0.0, 0.25, 0.08),
    (0.5, 0.25, 0.08),
    (1.0, 0.25, 0.08),
    (1.0, 0.15, 0.08),
    (1.0, 0.25, 0.08),
    (1.0, 0.35, 0.08),
    (1.0, 0.25, 0.04),
    (1.0, 0.25, 0.08),
    (1.0, 0.25, 0.12),
]


def config_name(gamma: float, hard_region_ratio: float, detail_anchor_ratio: float) -> str:
    return (
        f"g{round(gamma * 100):03d}"
        f"_rh{round(hard_region_ratio * 100):03d}"
        f"_rd{round(detail_anchor_ratio * 100):03d}"
    )


@dataclass(frozen=True)
class SweepConfig:
    name: str
    gamma: float
    hard_region_ratio: float
    detail_anchor_ratio: float
    is_baseline: bool

    @property
    def pkl_dir(self) -> Path:
        return BASELINE_PKL_DIR if self.is_baseline else SWEEP_PKL_ROOT / self.name

    def pkl_path(self, split: str) -> Path:
        return self.pkl_dir / f"shapenet_{split}.pkl"

    @property
    def hard_dataset_root(self) -> Path:
        return SWEEP_DATA_ROOT / self.name

    @property
    def train_out_path(self) -> Path:
        return SWEEP_OUTPUT_ROOT / self.name / "train"

    @property
    def eval_save_dir(self) -> Path:
        return SWEEP_OUTPUT_ROOT / self.name / "eval"

    @property
    def dfmr_weight_path(self) -> Path:
        """Resolve the trained checkpoint (or the reused baseline's).

        train_dfmr.py nests output under an auto-generated timestamp
        experiment_id: <train_out_path>/<experiment_id>/ckpt/best_valid_dfmr.pth.
        Timestamp experiment_ids sort lexicographically, so the last glob
        match is the most recent training run for this config.
        """
        if self.is_baseline:
            return BASELINE_DFMR_WEIGHT
        candidates = sorted(self.train_out_path.glob("*/ckpt/best_valid_dfmr.pth"))
        if not candidates:
            raise FileNotFoundError(
                f"No trained checkpoint under {self.train_out_path}; run training for '{self.name}' first."
            )
        return candidates[-1]


def _build_sweep_configs() -> dict[str, SweepConfig]:
    configs: dict[str, SweepConfig] = {}
    for gamma, hard_region_ratio, detail_anchor_ratio in TABLE3_ROWS:
        name = config_name(gamma, hard_region_ratio, detail_anchor_ratio)
        if name in configs:
            continue
        configs[name] = SweepConfig(
            name=name,
            gamma=gamma,
            hard_region_ratio=hard_region_ratio,
            detail_anchor_ratio=detail_anchor_ratio,
            is_baseline=(gamma, hard_region_ratio, detail_anchor_ratio) == BASELINE_PARAMS,
        )
    return configs


SWEEP_CONFIGS = _build_sweep_configs()  # name -> SweepConfig, 7 entries


if __name__ == "__main__":
    for cfg in SWEEP_CONFIGS.values():
        tag = "baseline (reused)" if cfg.is_baseline else "new"
        print(f"{cfg.name:20s} gamma={cfg.gamma} r_h={cfg.hard_region_ratio} r_d={cfg.detail_anchor_ratio}  [{tag}]")

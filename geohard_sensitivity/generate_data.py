#!/usr/bin/env python3
"""Generate the 6 new GeoHard sensitivity datasets for Table 8 (Appendix A.4).

Shells out to data_tools/generate_geohard.py (unmodified) once per
(config, split), pointing --input-pkl at the existing FPS base split
(pkl_of_data/shapenet_{split}.pkl) and writing to this sweep's dedicated,
never-shared output roots (see configs.py). The pre-existing default-config
(gamma=1.0, r_h=0.25, r_d=0.08) dataset is never touched.

Usage:
    python geohard_sensitivity/generate_data.py [--configs NAME ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from geohard_sensitivity.configs import (  # noqa: E402
    BASE_PKL_DIR,
    FIXED_HYPERPARAMS,
    INPUT_POINTS,
    SPLITS,
    SWEEP_CONFIGS,
    SweepConfig,
)

HARD_DATA_SCRIPT = PROJECT_ROOT / "data_tools" / "generate_geohard.py"


def build_command(cfg: SweepConfig, split: str) -> list[str]:
    return [
        sys.executable,
        str(HARD_DATA_SCRIPT),
        "--input-pkl", str(BASE_PKL_DIR / f"shapenet_{split}.pkl"),
        "--hard-dataset-root", str(cfg.hard_dataset_root),
        "--pkl-output-dir", str(cfg.pkl_dir),
        "--output-pkl-name", f"shapenet_{split}.pkl",
        "--target-points", str(INPUT_POINTS),
        "--gamma", str(cfg.gamma),
        "--hard-region-ratio", str(cfg.hard_region_ratio),
        "--detail-anchor-ratio", str(cfg.detail_anchor_ratio),
        "--k-neighbors", str(FIXED_HYPERPARAMS["k_neighbors"]),
        "--curvature-weight", str(FIXED_HYPERPARAMS["curvature_weight"]),
        "--normal-weight", str(FIXED_HYPERPARAMS["normal_weight"]),
        "--density-weight", str(FIXED_HYPERPARAMS["density_weight"]),
        "--geometry-corr-threshold", str(FIXED_HYPERPARAMS["geometry_corr_threshold"]),
        "--min-detail-anchors", str(FIXED_HYPERPARAMS["min_detail_anchors"]),
        "--support-resolution", str(FIXED_HYPERPARAMS["support_resolution"]),
        "--detail-resolution", str(FIXED_HYPERPARAMS["detail_resolution"]),
        "--smooth-lambda", str(FIXED_HYPERPARAMS["smooth_lambda"]),
        "--seed", str(FIXED_HYPERPARAMS["seed"]),
        # train/valid/test share one hard_dataset_root (disjoint per-sample
        # subdirs, one per split), so the script's "root already has files"
        # guard trips on the 2nd and 3rd split of a config even though
        # nothing would actually be clobbered.
        "--overwrite",
        # Every config shares the same dense GT; copying it per-config and
        # writing per-sample metadata tripled the file count (input.ply +
        # GT.ply + metadata.json per sample) and blew the cluster's 1.5M-file
        # inode quota after only 3 of 6 configs. GT.ply already exists once
        # in the shared source tree (ShapeNet_PCS/<synset>/<model>/GT.ply) -
        # point there instead of copying it. The per-sample metadata json is
        # skipped by not passing --save-meta (not needed for Table 8, only
        # nice-to-have for Table 7).
        "--no-copy-gt",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs", nargs="*", default=None,
        help="subset of config names to generate (default: all non-baseline configs)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args()

    targets = [cfg for cfg in SWEEP_CONFIGS.values() if not cfg.is_baseline]
    if args.configs:
        wanted = set(args.configs)
        targets = [cfg for cfg in targets if cfg.name in wanted]
        missing = wanted - {cfg.name for cfg in targets}
        if missing:
            print(f"Unknown or baseline config name(s): {sorted(missing)}", file=sys.stderr)
            return 2

    print(f"Generating {len(targets)} config(s) x {len(SPLITS)} split(s) = {len(targets) * len(SPLITS)} runs")
    failed = []
    for cfg in targets:
        for split in SPLITS:
            out_pkl = cfg.pkl_path(split)
            if out_pkl.is_file():
                print(f"\n=== {cfg.name} / {split} === already done, skipping ({out_pkl})")
                continue

            command = build_command(cfg, split)
            print(f"\n=== {cfg.name} / {split} ===")
            print(" ".join(command))
            if args.dry_run:
                continue
            started = time.monotonic()
            result = subprocess.run(command)
            elapsed = time.monotonic() - started
            if result.returncode != 0:
                print(f"FAILED: {cfg.name}/{split} after {elapsed:.1f}s", file=sys.stderr)
                failed.append(f"{cfg.name}/{split}")
                continue
            print(f"OK: {cfg.name}/{split} in {elapsed:.1f}s")

    if failed:
        print(f"\n{len(failed)} run(s) failed: {failed}", file=sys.stderr)
        return 1
    print("\nAll requested datasets generated." if not args.dry_run else "\nDry run complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

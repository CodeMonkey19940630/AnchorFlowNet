#!/usr/bin/env python3
"""Submit the 6 new-config DFMR training jobs for the Table 8 sensitivity sweep.

Each job is submitted via geohard_sensitivity/submit_train.sh (unmodified
existing SLURM setup pattern, not the existing submit_train_dfmr*.sh
scripts) with per-config env vars derived from configs.py. The default-config
(gamma=1.0, r_h=0.25, r_d=0.08) baseline is skipped: its checkpoint already
exists and is reused as-is. That checkpoint is the curriculum one and was
trained differently from these 6 jobs; see the note in configs.py.

Submitting SLURM jobs consumes shared GPU resources, so this script prints
the commands it would run and does nothing else unless --yes is passed.

Usage:
    python geohard_sensitivity/submit_all_training.py            # dry run
    python geohard_sensitivity/submit_all_training.py --yes       # actually submit
    python geohard_sensitivity/submit_all_training.py --yes --configs g000_rh025_rd008
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from geohard_sensitivity.configs import PLSC_WEIGHT, SWEEP_CONFIGS, SweepConfig  # noqa: E402

SUBMIT_SCRIPT = Path(__file__).resolve().parent / "submit_train.sh"
SLURM_LOG_DIR = Path(__file__).resolve().parent / "slurm_logs"


def build_sbatch_command(cfg: SweepConfig) -> list[str]:
    env_exports = ",".join([
        # NONE (not ALL): the job must not inherit whatever conda/env state
        # the submitting shell happens to be in - submit_train.sh does its
        # own module load + conda activate. Inheriting the submitter's shell
        # env caused a "No module named numpy" failure when submitted from a
        # shell without AnchorFlowNet active (its state silently overrode the
        # script's own activation).
        "NONE",
        f"CONFIG_NAME={cfg.name}",
        f"TRAIN_PKL_PATH={cfg.pkl_path('train')}",
        f"VALID_PKL_PATH={cfg.pkl_path('valid')}",
        f"OUT_PATH={cfg.train_out_path}",
        f"PLSC_WEIGHT_PATH={PLSC_WEIGHT}",
    ])
    return [
        "sbatch",
        f"--job-name=geohard_{cfg.name}",
        f"--export={env_exports}",
        str(SUBMIT_SCRIPT),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="*", default=None, help="subset of config names to submit")
    parser.add_argument("--yes", action="store_true", help="actually call sbatch (default: print only)")
    args = parser.parse_args()

    targets = [cfg for cfg in SWEEP_CONFIGS.values() if not cfg.is_baseline]
    if args.configs:
        wanted = set(args.configs)
        targets = [cfg for cfg in targets if cfg.name in wanted]

    SLURM_LOG_DIR.mkdir(parents=True, exist_ok=True)

    for cfg in targets:
        missing_splits = [s for s in ("train", "valid") if not cfg.pkl_path(s).is_file()]
        if missing_splits:
            print(f"SKIP {cfg.name}: missing pkl split(s) {missing_splits} - run generate_data.py first", file=sys.stderr)
            continue

        command = build_sbatch_command(cfg)
        print(f"=== {cfg.name} ===")
        print(" ".join(command))
        if args.yes:
            result = subprocess.run(command)
            if result.returncode != 0:
                print(f"sbatch failed for {cfg.name}", file=sys.stderr)
                return result.returncode

    if not args.yes:
        print("\nDry run only; no jobs submitted. Re-run with --yes to submit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

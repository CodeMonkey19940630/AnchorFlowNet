#!/usr/bin/env python3
"""Submit Table 8 sensitivity eval jobs via SLURM (geohard_sensitivity/submit_eval.sh).

Must go through sbatch, not direct execution on a login node: a direct
login-node run of the baseline eval was silently killed partway through (see
submit_eval.sh for details). A config is skipped if its checkpoint doesn't
exist yet, so this can be re-run as training jobs finish.

Usage:
    python geohard_sensitivity/submit_all_eval.py             # dry run
    python geohard_sensitivity/submit_all_eval.py --yes        # actually submit
    python geohard_sensitivity/submit_all_eval.py --yes --configs g100_rh025_rd008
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

SUBMIT_SCRIPT = Path(__file__).resolve().parent / "submit_eval.sh"
SLURM_LOG_DIR = Path(__file__).resolve().parent / "slurm_logs"


def build_sbatch_command(cfg: SweepConfig, weight_path: Path) -> list[str]:
    env_exports = ",".join([
        # NONE (not ALL): see submit_all_training.py for why - don't inherit
        # the submitting shell's possibly-conflicting conda/env state.
        "NONE",
        f"CONFIG_NAME={cfg.name}",
        f"TEST_PKL_PATH={cfg.pkl_path('test')}",
        f"DFMR_WEIGHT_PATH={weight_path}",
        f"SAVE_DIR={cfg.eval_save_dir}",
        f"PLSC_WEIGHT_PATH={PLSC_WEIGHT}",
    ])
    return [
        "sbatch",
        f"--job-name=geohard_eval_{cfg.name}",
        f"--export={env_exports}",
        str(SUBMIT_SCRIPT),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="*", default=None, help="subset of config names to evaluate")
    parser.add_argument("--yes", action="store_true", help="actually call sbatch (default: print only)")
    args = parser.parse_args()

    targets = list(SWEEP_CONFIGS.values())
    if args.configs:
        wanted = set(args.configs)
        targets = [cfg for cfg in targets if cfg.name in wanted]

    SLURM_LOG_DIR.mkdir(parents=True, exist_ok=True)

    for cfg in targets:
        try:
            weight_path = cfg.dfmr_weight_path
        except FileNotFoundError as exc:
            print(f"SKIP {cfg.name}: {exc}", file=sys.stderr)
            continue
        if not cfg.pkl_path("test").is_file():
            print(f"SKIP {cfg.name}: missing test pkl {cfg.pkl_path('test')}", file=sys.stderr)
            continue

        command = build_sbatch_command(cfg, weight_path)
        print(f"=== {cfg.name} (weight={weight_path}) ===")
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

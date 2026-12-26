#!/usr/bin/env python3
"""Evaluate CD/HD/P2F for the Table 8 GeoHard sensitivity sweep.

Shells out to eval_anchorflownet.py (unmodified) once per config, against that
config's own test split, writing to this sweep's dedicated output roots. The
baseline (gamma=1.0, r_h=0.25, r_d=0.08) row reuses the existing trained
checkpoint but still gets a *fresh* eval run here: the pre-existing eval at
output/eval_anchorflownet_curriculum_256_to_2048_x8/geohard_valid used the valid split and predates the P2F
metric, so it isn't directly comparable to the other 6 rows.

A config is skipped (not treated as an error) if its checkpoint doesn't
exist yet, so this can be re-run as training jobs finish.

WARNING: a full-test-set eval run (~15 min) was observed to be silently
killed partway through when run directly on the login node (no error, no
traceback - it just stops). Use submit_all_eval.py (SLURM) for real runs;
only use this script directly for --dry-run or quick smoke tests on a
handful of samples.

Usage:
    python geohard_sensitivity/run_eval.py [--configs NAME ...] [--dry-run]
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

EVAL_SCRIPT = PROJECT_ROOT / "eval_anchorflownet.py"


def build_command(cfg: SweepConfig, weight_path: Path) -> list[str]:
    return [
        sys.executable,
        str(EVAL_SCRIPT),
        "--test_pkl_path", str(cfg.pkl_path("test")),
        "--weight_path", str(weight_path),
        "--run_names", cfg.name,
        "--save_dir", str(cfg.eval_save_dir),
        "--up_rate", "8",
        "--plsc_weight_path", str(PLSC_WEIGHT),
        "--plsc_max_up_rate", "8",
        "--plsc_num_neighbors", "16",
        "--plsc_hidden_dim", "128",
        "--plsc_residual_scale", "0.05",
        "--plsc_slot_attention_temperature", "1.0",
        "--plsc_transformer_depth", "3",
        "--plsc_num_heads", "4",
        "--plsc_context_mask_ratio", "0.20",
        "--plsc_completion_scale", "0.35",
        "--plsc_preserve_anchor_slot", "true",
        "--plsc_dropout", "0.0",
        "--dfmr_sa1_npoint", "1024",
        "--dfmr_sa2_npoint", "256",
        "--dfmr_sa3_npoint", "64",
        "--dfmr_sa4_npoint", "16",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="*", default=None, help="subset of config names to evaluate")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args()

    targets = list(SWEEP_CONFIGS.values())
    if args.configs:
        wanted = set(args.configs)
        targets = [cfg for cfg in targets if cfg.name in wanted]

    for cfg in targets:
        try:
            weight_path = cfg.dfmr_weight_path
        except FileNotFoundError as exc:
            print(f"SKIP {cfg.name}: {exc}", file=sys.stderr)
            continue
        if not cfg.pkl_path("test").is_file():
            print(f"SKIP {cfg.name}: missing test pkl {cfg.pkl_path('test')}", file=sys.stderr)
            continue

        command = build_command(cfg, weight_path)
        print(f"\n=== eval {cfg.name} (weight={weight_path}) ===")
        print(" ".join(command))
        if args.dry_run:
            continue
        result = subprocess.run(command)
        if result.returncode != 0:
            print(f"FAILED: eval {cfg.name}", file=sys.stderr)
            return result.returncode
        print(f"OK: eval {cfg.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

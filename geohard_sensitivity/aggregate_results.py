#!/usr/bin/env python3
"""Aggregate the sweep's per-config metrics_by_stage_and_patch_ratio.csv files into the
rows of Table 8: 9 rows of (gamma, r_h, r_d) -> CD, HD, P2F (P_out stage).

The values are written exactly as eval_anchorflownet.py reports them, i.e. not
yet in the paper's units. To obtain the numbers printed in Table 8:
    CD  = 1e4 * cd
    HD  = 1e3 * hd**2   (hd here is the mean unsquared Hausdorff distance)
    P2F = 1e3 * p2f

Usage:
    python geohard_sensitivity/aggregate_results.py [--out PATH.csv]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from geohard_sensitivity.configs import SWEEP_OUTPUT_ROOT, TABLE3_ROWS, config_name  # noqa: E402

DEFAULT_OUT = SWEEP_OUTPUT_ROOT / "sensitivity_table3_metrics.csv"


def read_p_out_mean_row(eval_save_dir: Path) -> dict[str, str] | None:
    csv_path = eval_save_dir / "metrics_by_stage_and_patch_ratio.csv"
    if not csv_path.is_file():
        return None
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["stage"] == "p_out" and row["percentage"] == "mean":
                return row
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output CSV path")
    args = parser.parse_args()

    rows_out = []
    missing = []
    for gamma, hard_region_ratio, detail_anchor_ratio in TABLE3_ROWS:
        name = config_name(gamma, hard_region_ratio, detail_anchor_ratio)
        eval_save_dir = SWEEP_OUTPUT_ROOT / name / "eval"
        metrics = read_p_out_mean_row(eval_save_dir)
        if metrics is None:
            missing.append(name)
            rows_out.append({"gamma": gamma, "r_h": hard_region_ratio, "r_d": detail_anchor_ratio, "config": name, "cd": "", "hd": "", "p2f": ""})
            continue
        rows_out.append({
            "gamma": gamma,
            "r_h": hard_region_ratio,
            "r_d": detail_anchor_ratio,
            "config": name,
            "cd": metrics["cd"],
            "hd": metrics["hd"],
            "p2f": metrics["p2f"],
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["gamma", "r_h", "r_d", "config", "cd", "hd", "p2f"])
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Wrote {args.out}")
    for row in rows_out:
        print(f"  gamma={row['gamma']:<4} r_h={row['r_h']:<5} r_d={row['r_d']:<5} "
              f"CD={row['cd'] or 'MISSING':<14} HD={row['hd'] or 'MISSING':<14} P2F={row['p2f'] or 'MISSING'}")

    if missing:
        print(f"\n{len(missing)} config(s) still missing eval results: {sorted(set(missing))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

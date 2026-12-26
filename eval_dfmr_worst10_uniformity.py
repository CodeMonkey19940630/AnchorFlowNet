#!/usr/bin/env python3
"""Evaluate DFMR on all patches and the P0-selected worst 10% patches.

This is a standalone evaluation entry point for the 256 -> 2048 (8x)
ShapeNet experiment.  It imports the existing AnchorFlowNet models and dataset code but
does not require any changes to them.  Every runtime artifact is written below
``output/eval_dfmr_worst10_p0_selected_shapenet_test_256_to_2048_x8`` by default.

For every shape and every configured patch ratio, the script:

1. constructs one set of deterministic GT-FPS patch centers and GT radii;
2. computes the patch-wise PU-GAN-style U@p values for P0 and Pout;
3. selects the ten highest-scoring P0 patches (10% of 100 seeds); and
4. evaluates both P0 and Pout on those same patch indices.

The all-patch and worst-10% values are first averaged per shape and scale,
then averaged equally across shapes and finally across the five scales.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset import DatasetTest  # noqa: E402
from eval_anchorflownet import (  # noqa: E402
    accumulate_geometric_metrics,
    build_plsc,
    finalize_stage_summary,
    load_dfmr,
    make_stage_totals,
    nearest_neighbor_spacing,
    parse_percentages,
    integrate_dfmr,
    resolve_batch_up_rate,
)
from models.fps import fps  # noqa: E402
from models.plsc import square_distance  # noqa: E402


STAGES = ("p0", "p_out")
DEFAULT_TEST_PKL = Path(
    "/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_test.pkl"
)
DEFAULT_PLSC_WEIGHT = PROJECT_ROOT / "weight/shapenet_256_to_2048_x8/best_valid_plsc.pth"
DEFAULT_DFMR_WEIGHT = PROJECT_ROOT / "weight/shapenet_256_to_2048_x8/best_valid_dfmr.pth"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "output/eval_dfmr_worst10_p0_selected_shapenet_test_256_to_2048_x8"
)
DEFAULT_PERCENTAGES = "0.004,0.006,0.008,0.010,0.012"


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_pkl_path", type=Path, default=DEFAULT_TEST_PKL)
    parser.add_argument("--plsc_weight_path", type=Path, default=DEFAULT_PLSC_WEIGHT)
    parser.add_argument("--weight_path", type=Path, default=DEFAULT_DFMR_WEIGHT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_test_samples", type=int, default=0)
    parser.add_argument("--test_normalize", type=str2bool, default=True)
    parser.add_argument("--up_rate", type=int, default=8)
    parser.add_argument("--num_steps", type=int, default=5)
    parser.add_argument("--clamp_refined", type=str2bool, default=True)
    parser.add_argument("--percentages", type=str, default=DEFAULT_PERCENTAGES)
    parser.add_argument("--num_seeds", type=int, default=100)
    parser.add_argument("--worst_fraction", type=float, default=0.10)

    # Exact architecture used by the original 256 -> 2048 experiment.
    parser.add_argument("--plsc_max_up_rate", type=int, default=8)
    parser.add_argument("--plsc_num_neighbors", type=int, default=16)
    parser.add_argument("--plsc_hidden_dim", type=int, default=128)
    parser.add_argument("--plsc_residual_scale", type=float, default=0.05)
    parser.add_argument("--plsc_slot_attention_temperature", type=float, default=1.0)
    parser.add_argument("--plsc_transformer_depth", type=int, default=3)
    parser.add_argument("--plsc_num_heads", type=int, default=4)
    parser.add_argument("--plsc_context_mask_ratio", type=float, default=0.20)
    parser.add_argument("--plsc_completion_scale", type=float, default=0.35)
    parser.add_argument("--plsc_preserve_anchor_slot", type=str2bool, default=True)
    parser.add_argument("--plsc_dropout", type=float, default=0.0)
    parser.add_argument("--dfmr_sa1_npoint", type=int, default=1024)
    parser.add_argument("--dfmr_sa2_npoint", type=int, default=256)
    parser.add_argument("--dfmr_sa3_npoint", type=int, default=64)
    parser.add_argument("--dfmr_sa4_npoint", type=int, default=16)

    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch_size must be positive")
    if args.num_workers < 0:
        parser.error("--num_workers must be non-negative")
    if args.num_steps <= 0:
        parser.error("--num_steps must be positive")
    if args.num_seeds <= 0:
        parser.error("--num_seeds must be positive")
    if not 0.0 < args.worst_fraction <= 1.0:
        parser.error("--worst_fraction must lie in (0, 1]")
    parse_percentages(args.percentages)
    return args


def ensure_output_location(output_dir: Path) -> Path:
    output_root = (PROJECT_ROOT / "output").resolve()
    resolved = output_dir.expanduser().resolve()
    try:
        resolved.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(
            f"All experiment artifacts must be under {output_root}, got {resolved}"
        ) from exc
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def make_logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("dfmr_worst10_uniformity")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s::%(levelname)s] %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(output_dir / "evaluation.log", mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_inputs(args) -> None:
    for label, path in (
        ("test pkl", args.test_pkl_path),
        ("plsc checkpoint", args.plsc_weight_path),
        ("DFMR checkpoint", args.weight_path),
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if args.up_rate != 8:
        raise ValueError(
            f"This Table 3 experiment is fixed to 256 -> 2048 (8x), got up_rate={args.up_rate}"
        )
    if args.num_seeds != 100 or not math.isclose(args.worst_fraction, 0.10):
        raise ValueError(
            "The fixed protocol uses 100 seeds and the P0-selected worst 10%"
        )


def build_gt_patch_definition(gt_points, percentages, num_seeds, eps=1e-12):
    """Return shared GT seed points and one radius-squared vector per scale."""
    num_gt = int(gt_points.shape[0])
    seed_count = min(int(num_seeds), num_gt)
    seed_points, _ = fps(gt_points.unsqueeze(0).contiguous(), seed_count)
    seed_points = seed_points.squeeze(0)
    gt_dist2 = square_distance(
        seed_points.unsqueeze(0), gt_points.unsqueeze(0)
    ).squeeze(0)

    radius2_by_percentage = {}
    for percentage in percentages:
        patch_size = min(max(int(round(num_gt * percentage)), 2), num_gt)
        radius2_by_percentage[percentage] = torch.topk(
            gt_dist2,
            k=patch_size,
            dim=1,
            largest=False,
            sorted=True,
        ).values[:, -1].clamp_min(eps)
    return seed_points, radius2_by_percentage


def patchwise_uniformity(
    pred_points,
    seed_points,
    radius2_by_percentage,
    percentages,
    eps=1e-12,
):
    """Compute one U value per shared GT-defined patch and scale."""
    num_pred = int(pred_points.shape[0])
    pred_dist2 = square_distance(
        seed_points.unsqueeze(0), pred_points.unsqueeze(0)
    ).squeeze(0)
    results = {}

    for percentage in percentages:
        expected_count = max(float(num_pred) * percentage, eps)
        radius2 = radius2_by_percentage[percentage]
        terms = []
        for seed_idx in range(seed_points.shape[0]):
            patch_points = pred_points[pred_dist2[seed_idx] <= radius2[seed_idx]]
            patch_count = float(patch_points.shape[0])
            imbalance = (patch_count - expected_count) ** 2 / expected_count

            nn_dist = nearest_neighbor_spacing(patch_points)
            if nn_dist is None:
                clutter = pred_points.new_tensor(1.0)
            else:
                patch_radius = torch.sqrt(radius2[seed_idx])
                ideal_spacing = torch.sqrt(
                    2.0
                    * math.pi
                    * patch_radius
                    * patch_radius
                    / (max(patch_count, 1.0) * math.sqrt(3.0))
                ).clamp_min(eps)
                clutter = torch.mean(((nn_dist - ideal_spacing) / ideal_spacing) ** 2)

            terms.append(pred_points.new_tensor(imbalance) * clutter)
        results[percentage] = torch.stack(terms)
    return results


def get_sample_name(batch, sample_idx, fallback_idx):
    names = batch.get("sample_name")
    if isinstance(names, (list, tuple)) and sample_idx < len(names):
        return str(names[sample_idx])
    if isinstance(names, str):
        return names
    return f"sample_{fallback_idx:06d}"


def make_distribution_totals(percentages):
    return {
        stage: {
            percentage: {"all": 0.0, "worst10": 0.0}
            for percentage in percentages
        }
        for stage in STAGES
    }


def finalize_distribution_totals(totals, percentages, shape_count):
    if shape_count <= 0:
        raise ValueError("No shapes were evaluated")
    summary = {stage: {} for stage in STAGES}
    for stage in STAGES:
        for percentage in percentages:
            summary[stage][percentage] = {
                key: totals[stage][percentage][key] / shape_count
                for key in ("all", "worst10")
            }
        summary[stage]["mean"] = {
            key: sum(summary[stage][p][key] for p in percentages)
            / len(percentages)
            for key in ("all", "worst10")
        }
    return summary


def write_config(output_dir, args, percentages, dataset_size, device):
    config = {
        "protocol": "P0-selected worst 10% paired U@p",
        "test_pkl_path": str(Path(args.test_pkl_path).resolve()),
        "dataset_size": dataset_size,
        "input_points": 256,
        "output_points": 2048,
        "up_rate": args.up_rate,
        "plsc_weight_path": str(Path(args.plsc_weight_path).resolve()),
        "dfmr_weight_path": str(Path(args.weight_path).resolve()),
        "device": str(device),
        "seed": args.seed,
        "num_steps": args.num_steps,
        "clamp_refined": args.clamp_refined,
        "percentages": percentages,
        "num_seeds": args.num_seeds,
        "worst_fraction": args.worst_fraction,
        "plsc": {
            "max_up_rate": args.plsc_max_up_rate,
            "num_neighbors": args.plsc_num_neighbors,
            "hidden_dim": args.plsc_hidden_dim,
            "residual_scale": args.plsc_residual_scale,
            "slot_attention_temperature": args.plsc_slot_attention_temperature,
            "transformer_depth": args.plsc_transformer_depth,
            "num_heads": args.plsc_num_heads,
            "context_mask_ratio": args.plsc_context_mask_ratio,
            "completion_scale": args.plsc_completion_scale,
            "preserve_anchor_slot": args.plsc_preserve_anchor_slot,
            "dropout": args.plsc_dropout,
        },
        "dfmr_sa_npoints": [
            args.dfmr_sa1_npoint,
            args.dfmr_sa2_npoint,
            args.dfmr_sa3_npoint,
            args.dfmr_sa4_npoint,
        ],
    }
    with (output_dir / "config.json").open("w") as handle:
        json.dump(config, handle, indent=2)


def write_summary_csv(output_dir, percentages, geometric, distribution):
    path = output_dir / "aggregate_metrics.csv"
    fieldnames = [
        "stage",
        "percentage",
        "cd",
        "hd",
        "p2f_proxy",
        "uniformity_all",
        "uniformity_worst10",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for stage in STAGES:
            for percentage in list(percentages) + ["mean"]:
                writer.writerow(
                    {
                        "stage": stage,
                        "percentage": (
                            percentage
                            if percentage == "mean"
                            else f"{percentage:.6f}"
                        ),
                        "cd": f"{geometric[stage]['cd']:.10E}",
                        "hd": f"{geometric[stage]['hd']:.10E}",
                        "p2f_proxy": f"{geometric[stage]['p2f']:.10E}",
                        "uniformity_all": f"{distribution[stage][percentage]['all']:.10E}",
                        "uniformity_worst10": f"{distribution[stage][percentage]['worst10']:.10E}",
                    }
                )
    return path


def write_markdown_table(output_dir, geometric, distribution, shape_count):
    path = output_dir / "dfmr_effect_summary.md"
    lines = [
        "# Table 3: Effect of DFMR on geometric fidelity and locally degraded regions",
        "",
        "| Output | CD ↓ | HD ↓ | Mean U@p (All) ↓ | Mean U@p (Worst 10%) ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {"p0": "$P_0$ w/o DFMR", "p_out": "$P_{out}$ w/ DFMR"}
    for stage in STAGES:
        lines.append(
            "| {label} | {cd:.6E} | {hd:.6E} | {all_u:.6E} | {tail_u:.6E} |".format(
                label=labels[stage],
                cd=geometric[stage]["cd"],
                hd=geometric[stage]["hd"],
                all_u=distribution[stage]["mean"]["all"],
                tail_u=distribution[stage]["mean"]["worst10"],
            )
        )
    lines.extend(
        [
            "",
            f"Results are averaged over {shape_count} test shapes and patch ratios "
            "$p\\in\\{0.4,0.6,0.8,1.0,1.2\\}\\%$.",
            "Worst 10% patches are selected independently at each scale using $P_0$ only; "
            "the identical GT-defined patches are then used for $P_{out}$.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")
    return path


def run(args):
    output_dir = ensure_output_location(args.output_dir)
    logger = make_logger(output_dir)
    validate_inputs(args)
    set_seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(args.device)
    percentages = parse_percentages(args.percentages)

    dataset = DatasetTest(args)
    dataset_size = len(dataset)
    loader = torch.utils.data.DataLoader(
        dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    write_config(output_dir, args, percentages, dataset_size, device)

    logger.info("Output directory: %s", output_dir)
    logger.info("Dataset: %s (%d shapes)", args.test_pkl_path, dataset_size)
    logger.info("PLSC checkpoint: %s", args.plsc_weight_path)
    logger.info("DFMR checkpoint: %s", args.weight_path)
    logger.info(
        "Protocol: 256->2048, 8x, steps=%d, seeds=%d, worst_fraction=%.2f, p=%s",
        args.num_steps,
        args.num_seeds,
        args.worst_fraction,
        ",".join(f"{p:.3f}" for p in percentages),
    )

    plsc = build_plsc(args, device, logger)
    dfmr = load_dfmr(args.weight_path, device, args)

    geometric_totals = {
        stage: make_stage_totals(percentages, include_uniformity=False, include_nuc=False)
        for stage in STAGES
    }
    distribution_totals = make_distribution_totals(percentages)
    per_shape_path = output_dir / "per_shape_metrics_by_patch_ratio.csv"
    per_shape_fields = [
        "sample_index",
        "sample_name",
        "percentage",
        "tail_patch_count",
        "p0_uniformity_all",
        "p_out_uniformity_all",
        "p0_uniformity_worst10",
        "p_out_uniformity_worst10",
    ]

    processed = 0
    start_time = time.time()
    with per_shape_path.open("w", newline="") as per_shape_handle:
        per_shape_writer = csv.DictWriter(per_shape_handle, fieldnames=per_shape_fields)
        per_shape_writer.writeheader()

        with torch.no_grad():
            progress = tqdm(loader, desc="DFMR worst-10% evaluation")
            for batch in progress:
                input_pts = batch["input_points"].contiguous().float().to(device)
                gt_pts = batch["gt_points"].contiguous().float().to(device)
                gt_normals = batch["gt_normals"].contiguous().float().to(device)
                sample_radius = (
                    batch["sample_radius"].contiguous().float().to(device).view(-1, 1, 1)
                )
                current_up_rate = resolve_batch_up_rate(
                    args, batch["up_rate"], split_name="test batch"
                )

                if args.max_test_samples > 0:
                    remaining = args.max_test_samples - processed
                    if remaining <= 0:
                        break
                    if input_pts.shape[0] > remaining:
                        input_pts = input_pts[:remaining]
                        gt_pts = gt_pts[:remaining]
                        gt_normals = gt_normals[:remaining]
                        sample_radius = sample_radius[:remaining]

                p0 = plsc(input_pts, current_up_rate)
                p_out = integrate_dfmr(
                    dfmr, p0, args.num_steps, args.clamp_refined
                )
                gt_metric = gt_pts * sample_radius
                predictions = {
                    "p0": p0 * sample_radius,
                    "p_out": p_out * sample_radius,
                }

                for stage in STAGES:
                    accumulate_geometric_metrics(
                        geometric_totals[stage],
                        # The existing evaluator constructs this module once;
                        # import lazily here to keep this script self-contained.
                        cd_module,
                        predictions[stage],
                        gt_metric,
                        gt_normals,
                    )

                for sample_idx in range(input_pts.shape[0]):
                    seed_points, radius2_by_percentage = build_gt_patch_definition(
                        gt_metric[sample_idx], percentages, args.num_seeds
                    )
                    patch_scores = {
                        stage: patchwise_uniformity(
                            predictions[stage][sample_idx],
                            seed_points,
                            radius2_by_percentage,
                            percentages,
                        )
                        for stage in STAGES
                    }
                    sample_name = get_sample_name(batch, sample_idx, processed)

                    for percentage in percentages:
                        p0_scores = patch_scores["p0"][percentage]
                        p_out_scores = patch_scores["p_out"][percentage]
                        tail_count = max(
                            1, int(math.ceil(p0_scores.numel() * args.worst_fraction))
                        )
                        tail_indices = torch.topk(
                            p0_scores,
                            k=tail_count,
                            largest=True,
                            sorted=False,
                        ).indices

                        values = {
                            "p0": {
                                "all": p0_scores.mean().item(),
                                "worst10": p0_scores[tail_indices].mean().item(),
                            },
                            "p_out": {
                                "all": p_out_scores.mean().item(),
                                "worst10": p_out_scores[tail_indices].mean().item(),
                            },
                        }
                        for stage in STAGES:
                            for key in ("all", "worst10"):
                                distribution_totals[stage][percentage][key] += values[stage][key]

                        per_shape_writer.writerow(
                            {
                                "sample_index": processed,
                                "sample_name": sample_name,
                                "percentage": f"{percentage:.6f}",
                                "tail_patch_count": tail_count,
                                "p0_uniformity_all": f"{values['p0']['all']:.10E}",
                                "p_out_uniformity_all": f"{values['p_out']['all']:.10E}",
                                "p0_uniformity_worst10": f"{values['p0']['worst10']:.10E}",
                                "p_out_uniformity_worst10": f"{values['p_out']['worst10']:.10E}",
                            }
                        )
                    processed += 1
                    progress.set_postfix(processed=processed)

                per_shape_handle.flush()
                if args.max_test_samples > 0 and processed >= args.max_test_samples:
                    break

    geometric = {
        stage: finalize_stage_summary(
            geometric_totals[stage],
            percentages,
            include_uniformity=False,
            include_nuc=False,
        )
        for stage in STAGES
    }
    distribution = finalize_distribution_totals(
        distribution_totals, percentages, processed
    )
    summary_path = write_summary_csv(
        output_dir, percentages, geometric, distribution
    )
    table_path = write_markdown_table(output_dir, geometric, distribution, processed)

    elapsed = time.time() - start_time
    logger.info("Completed %d shapes in %.1f seconds", processed, elapsed)
    for stage in STAGES:
        logger.info(
            "%s: CD=%.10E HD=%.10E P2F_proxy=%.10E MeanU_all=%.10E MeanU_worst10=%.10E",
            stage,
            geometric[stage]["cd"],
            geometric[stage]["hd"],
            geometric[stage]["p2f"],
            distribution[stage]["mean"]["all"],
            distribution[stage]["mean"]["worst10"],
        )
    logger.info("Per-shape results: %s", per_shape_path)
    logger.info("Summary: %s", summary_path)
    logger.info("Filled table: %s", table_path)


if __name__ == "__main__":
    # Imported here so all experiment-specific code remains in this one file.
    from models.chamfer_distance import ChamferDistance

    cd_module = ChamferDistance()
    run(parse_args())

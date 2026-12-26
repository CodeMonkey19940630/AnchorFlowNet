import argparse
import csv
import logging
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import torch
from tqdm import tqdm

from dataset.dataset import DatasetTest
from models.chamfer_distance import ChamferDistance
from models.fps import fps, index_points
from models.plsc import PLSC, square_distance
from models.dfmr import DFMRVelocityField


GEOMETRIC_METRICS = ("cd", "cd_forward", "cd_backward", "hd", "p2f")
STAGES = ("p0", "p_out")
DEFAULT_PERCENTAGES = "0.004,0.006,0.008,0.010,0.012"
DEFAULT_TEST_PKL_PATH = "/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_test.pkl"
DEFAULT_DFMR_WEIGHT_PATH = str(
    PROJECT_ROOT
    / "weight"
    / "shapenet_256_to_2048_x8"
    / "best_valid_dfmr.pth"
)
DEFAULT_PLSC_WEIGHT_PATH = str(
    PROJECT_ROOT
    / "weight"
    / "shapenet_256_to_2048_x8"
    / "best_valid_plsc.pth"
)


def str2bool(val):
    """Parse flexible boolean strings for argparse options."""
    if isinstance(val, bool):
        return val
    if val.lower() in ["yes", "true", "t", "y"]:
        return True
    if val.lower() in ["no", "false", "f", "n"]:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_percentages(value):
    percentages = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        percentage = float(item)
        if percentage <= 0.0:
            raise ValueError(f"patch percentage must be positive, got {percentage}")
        percentages.append(percentage)

    if not percentages:
        raise ValueError("at least one patch percentage is required")
    return percentages


def infer_run_name(weight_path):
    weight_path = Path(weight_path)
    if weight_path.parent.name == "ckpt" and weight_path.parent.parent.name:
        return weight_path.parent.parent.name
    return weight_path.stem


def resolve_batch_up_rate(args, batch_up_rate, split_name):
    """Resolve and validate the interpolation up-rate for one dataloader batch."""
    cli_up_rate = getattr(args, "up_rate", None)

    values = []
    if batch_up_rate is not None:
        if torch.is_tensor(batch_up_rate):
            values = batch_up_rate.detach().cpu().view(-1).tolist()
        elif isinstance(batch_up_rate, (list, tuple)):
            values = list(batch_up_rate)
        else:
            values = [batch_up_rate]
        values = [int(v) for v in values if v is not None]

    if values:
        unique_values = sorted(set(values))
        if len(unique_values) != 1:
            raise ValueError(f"{split_name} contains mixed up_rate values in one batch: {unique_values}")

        batch_value = unique_values[0]
        if cli_up_rate is not None and int(cli_up_rate) != batch_value:
            raise ValueError(
                f"{split_name} up_rate mismatch: cli up_rate={int(cli_up_rate)} "
                f"but batch metadata up_rate={batch_value}"
            )
        return batch_value

    if cli_up_rate is None:
        raise ValueError(f"{split_name} is missing up_rate metadata and no --up_rate was provided")
    return int(cli_up_rate)


def nearest_neighbor_spacing(points):
    if points.shape[0] < 2:
        return None

    dist2 = square_distance(points.unsqueeze(0), points.unsqueeze(0)).squeeze(0)
    point_count = points.shape[0]
    diagonal = torch.arange(point_count, device=points.device)
    dist2[diagonal, diagonal] = float("inf")
    return torch.sqrt(dist2.min(dim=1).values.clamp_min(0.0))


def update_uniformity_totals(totals, sample_results, percentages):
    for percentage in percentages:
        for key in ("uniformity", "imbalance", "clutter"):
            totals[percentage][key] += sample_results[percentage][key]


def finalize_uniformity_totals(totals, count, percentages):
    if count == 0:
        raise ValueError("Uniformity sample count is zero")

    summary = {}
    for percentage in percentages:
        summary[percentage] = {
            key: totals[percentage][key] / count
            for key in ("uniformity", "imbalance", "clutter")
        }

    summary["mean"] = {
        key: sum(summary[percentage][key] for percentage in percentages) / len(percentages)
        for key in ("uniformity", "imbalance", "clutter")
    }
    return summary


def get_logger(name: str, log_dir: str | Path):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s::%(name)s::%(levelname)s] %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_path = Path(log_dir) / "evaluation.log"
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def extract_state_dict(checkpoint, candidate_keys=("model_state_dict", "model", "state_dict")):
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in candidate_keys:
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value

    return checkpoint


def normalize_dfmr_args(args):
    inferred_up_rate = args.up_rate if args.up_rate is not None else args.plsc_max_up_rate
    inferred_up_rate = int(inferred_up_rate)

    if int(args.dfmr_sa1_npoint) <= 0:
        args.dfmr_sa1_npoint = 2048 if inferred_up_rate >= 16 else 1024
    if int(args.dfmr_sa2_npoint) <= 0:
        args.dfmr_sa2_npoint = 256
    if int(args.dfmr_sa3_npoint) <= 0:
        args.dfmr_sa3_npoint = 64
    if int(args.dfmr_sa4_npoint) <= 0:
        args.dfmr_sa4_npoint = 16

    npoints = [
        int(args.dfmr_sa1_npoint),
        int(args.dfmr_sa2_npoint),
        int(args.dfmr_sa3_npoint),
        int(args.dfmr_sa4_npoint),
    ]
    if min(npoints) <= 0:
        raise ValueError(f"DFMRVelocityField npoint values must be positive after auto resolution, got {npoints}")
    if not all(left >= right for left, right in zip(npoints, npoints[1:])):
        raise ValueError(f"DFMRVelocityField npoint values should be non-increasing across SA levels, got {npoints}")
    return args


def load_dfmr(weight_path: Path, device, args=None):
    if not weight_path.is_file():
        raise FileNotFoundError(f"AnchorFlowNet weight file does not exist: {weight_path}")

    if args is None:
        dfmr = DFMRVelocityField().to(device)
    else:
        dfmr = DFMRVelocityField(
            sa1_npoint=args.dfmr_sa1_npoint,
            sa2_npoint=args.dfmr_sa2_npoint,
            sa3_npoint=args.dfmr_sa3_npoint,
            sa4_npoint=args.dfmr_sa4_npoint,
        ).to(device)
    checkpoint = torch.load(weight_path, map_location=device)
    state_dict = extract_state_dict(checkpoint)
    dfmr.load_state_dict(state_dict, strict=False)
    dfmr.eval()
    return dfmr


def load_plsc_checkpoint(plsc, weight_path: str | Path, device, logger):
    weight_path = Path(weight_path)
    if not weight_path.is_file():
        raise FileNotFoundError(f"PLSC checkpoint does not exist: {weight_path}")

    checkpoint = torch.load(weight_path, map_location=device)
    state_dict = extract_state_dict(checkpoint)
    plsc.load_state_dict(state_dict, strict=True)

    if logger is not None:
        logger.info("Loaded PLSC from %s", weight_path)
        if isinstance(checkpoint, dict):
            ckpt_epoch = checkpoint.get("epoch")
            best_valid_loss = checkpoint.get("best_valid_loss")
            if ckpt_epoch is not None or best_valid_loss is not None:
                logger.info(
                    "PLSC checkpoint metadata: epoch=%s, best_valid_loss=%s",
                    ckpt_epoch,
                    best_valid_loss,
                )


def build_plsc(args, device, logger):
    plsc = PLSC(
        max_up_rate=args.plsc_max_up_rate,
        num_neighbors=args.plsc_num_neighbors,
        hidden_dim=args.plsc_hidden_dim,
        residual_scale=args.plsc_residual_scale,
        slot_attention_temperature=args.plsc_slot_attention_temperature,
        transformer_depth=args.plsc_transformer_depth,
        num_heads=args.plsc_num_heads,
        context_mask_ratio=args.plsc_context_mask_ratio,
        completion_scale=args.plsc_completion_scale,
        preserve_anchor_slot=args.plsc_preserve_anchor_slot,
        dropout=args.plsc_dropout,
    ).to(device)
    load_plsc_checkpoint(plsc, args.plsc_weight_path, device, logger)
    plsc.eval()
    for param in plsc.parameters():
        param.requires_grad_(False)

    if logger is not None:
        para_num = sum(p.numel() for p in plsc.parameters())
        logger.info("=== The number of parameters in PLSC: %.4f K ===", float(para_num / 1e3))

    return plsc


def integrate_dfmr(dfmr, p0, num_steps, clamp_refined=True):
    p_out = p0.clone()
    batch_size = p_out.shape[0]
    steps = int(num_steps)
    if steps <= 0:
        raise ValueError(f"num_steps should be positive, got {num_steps}")

    for step_idx in range(steps):
        alpha = step_idx / steps * torch.ones(batch_size, device=p_out.device)
        predicted_velocity = dfmr(p_out, alpha)
        p_out = p_out + (1.0 / steps) * predicted_velocity

    if clamp_refined:
        p_out = p_out.clamp(-1, 1)
    return p_out


def point_to_plane_distance(pred_pts, nearest_gt_pts, nearest_gt_normals, eps=1e-12):
    """Approximate point-to-surface (P2F) distance without a ground-truth mesh.

    The dataset only ships oriented point samples (no face connectivity), so
    the true point-to-mesh distance is unavailable. We approximate it with the
    point-to-plane distance to the local tangent plane at each point's nearest
    GT neighbor, using that neighbor's surface normal.
    """
    unit_normals = nearest_gt_normals / nearest_gt_normals.norm(dim=-1, keepdim=True).clamp_min(eps)
    return ((pred_pts - nearest_gt_pts) * unit_normals).sum(dim=-1).abs()


def make_nuc_totals(percentages):
    return {p: {"nuc": 0.0} for p in percentages}


def update_nuc_totals(totals, sample_results, percentages):
    for percentage in percentages:
        totals[percentage]["nuc"] += sample_results[percentage]["nuc"]


def finalize_nuc_totals(totals, count, percentages):
    if count == 0:
        raise ValueError("NUC sample count is zero")

    summary = {}
    for percentage in percentages:
        summary[percentage] = {"nuc": totals[percentage]["nuc"] / count}

    summary["mean"] = {
        "nuc": sum(summary[p]["nuc"] for p in percentages) / len(percentages),
    }
    return summary


def distribution_metrics_for_one_cloud(
    pred_points,
    gt_points,
    percentages,
    num_seeds,
    include_uniformity=True,
    include_nuc=True,
    eps=1e-12,
):
    """Compute PU-GAN style uniformity and PU-Net style NUC on shared GT patches."""
    if pred_points.dim() != 2 or pred_points.shape[-1] != 3:
        raise ValueError(f"pred_points must be [N, 3], got {tuple(pred_points.shape)}")
    if gt_points.dim() != 2 or gt_points.shape[-1] != 3:
        raise ValueError(f"gt_points must be [M, 3], got {tuple(gt_points.shape)}")
    if not include_uniformity and not include_nuc:
        return {}, {}

    num_pred = pred_points.shape[0]
    num_gt = gt_points.shape[0]
    seed_count = min(int(num_seeds), num_gt)
    if seed_count <= 0:
        raise ValueError("num_seeds must be positive and gt_points must be non-empty")

    seed_points, _ = fps(gt_points.unsqueeze(0).contiguous(), seed_count)
    seed_points = seed_points.squeeze(0)

    gt_dist2 = square_distance(seed_points.unsqueeze(0), gt_points.unsqueeze(0)).squeeze(0)
    pred_dist2 = square_distance(seed_points.unsqueeze(0), pred_points.unsqueeze(0)).squeeze(0)

    uniformity_results = {}
    nuc_results = {}
    for percentage in percentages:
        expected_count = max(float(num_pred) * percentage, eps)
        gt_patch_size = min(max(int(round(float(num_gt) * percentage)), 2), num_gt)
        patch_radius2 = torch.topk(
            gt_dist2,
            k=gt_patch_size,
            dim=1,
            largest=False,
            sorted=True,
        ).values[:, -1].clamp_min(eps)

        patch_counts = []
        uniformity_terms = []
        imbalance_terms = []
        clutter_terms = []

        for seed_idx in range(seed_count):
            patch_mask = pred_dist2[seed_idx] <= patch_radius2[seed_idx]
            if include_uniformity:
                patch_points = pred_points[patch_mask]
                patch_count = float(patch_points.shape[0])
            else:
                patch_count = float(patch_mask.sum().item())
            patch_counts.append(patch_count)

            if include_uniformity:
                imbalance = (patch_count - expected_count) ** 2 / expected_count

                nn_dist = nearest_neighbor_spacing(patch_points)
                if nn_dist is None:
                    clutter = torch.tensor(1.0, device=pred_points.device, dtype=pred_points.dtype)
                else:
                    patch_radius = torch.sqrt(patch_radius2[seed_idx])
                    ideal_spacing = torch.sqrt(
                        2.0 * math.pi * patch_radius * patch_radius
                        / (max(patch_count, 1.0) * math.sqrt(3.0))
                    ).clamp_min(eps)
                    clutter = torch.mean(((nn_dist - ideal_spacing) / ideal_spacing) ** 2)

                imbalance_tensor = torch.tensor(imbalance, device=pred_points.device, dtype=pred_points.dtype)
                uniformity_terms.append(imbalance_tensor * clutter)
                imbalance_terms.append(imbalance_tensor)
                clutter_terms.append(clutter)

        if include_uniformity:
            uniformity_results[percentage] = {
                "uniformity": torch.stack(uniformity_terms).mean().item(),
                "imbalance": torch.stack(imbalance_terms).mean().item(),
                "clutter": torch.stack(clutter_terms).mean().item(),
            }

        if include_nuc:
            density = torch.tensor(
                patch_counts,
                device=pred_points.device,
                dtype=pred_points.dtype,
            ) / expected_count
            nuc_results[percentage] = {
                "nuc": torch.std(density, unbiased=False).item(),
            }

    return uniformity_results, nuc_results


def make_stage_totals(percentages, include_uniformity, include_nuc):
    return {
        **{metric: 0.0 for metric in GEOMETRIC_METRICS},
        "count": 0,
        "uniformity": {
            p: {"uniformity": 0.0, "imbalance": 0.0, "clutter": 0.0}
            for p in percentages
        } if include_uniformity else {},
        "nuc": make_nuc_totals(percentages) if include_nuc else {},
    }


def accumulate_geometric_metrics(totals, cd_module, pred_pts, gt_pts, gt_normals):
    cd_forward, cd_backward, idx_pred_to_gt, _ = cd_module(pred_pts, gt_pts)
    forward_per_sample = cd_forward.mean(dim=1)
    backward_per_sample = cd_backward.mean(dim=1)
    cd_per_sample = 0.5 * (forward_per_sample + backward_per_sample)
    hd_per_sample = torch.maximum(
        cd_forward.max(dim=1).values,
        cd_backward.max(dim=1).values,
    ).sqrt()

    # Reuse the Chamfer module's pred->GT nearest-neighbor index instead of a
    # second nearest-neighbor search for P2F.
    nearest_gt_pts = index_points(gt_pts, idx_pred_to_gt)
    nearest_gt_normals = index_points(gt_normals, idx_pred_to_gt)
    p2f_per_sample = point_to_plane_distance(pred_pts, nearest_gt_pts, nearest_gt_normals).mean(dim=1)

    per_sample_metrics = {
        "cd": cd_per_sample,
        "cd_forward": forward_per_sample,
        "cd_backward": backward_per_sample,
        "hd": hd_per_sample,
        "p2f": p2f_per_sample,
    }
    for metric in GEOMETRIC_METRICS:
        totals[metric] += per_sample_metrics[metric].sum().item()
    totals["count"] += pred_pts.shape[0]


def finalize_stage_summary(totals, percentages, include_uniformity, include_nuc):
    sample_count = totals["count"]
    if sample_count == 0:
        raise ValueError("Evaluation sample count is zero")

    summary = {metric: totals[metric] / sample_count for metric in GEOMETRIC_METRICS}
    if include_uniformity:
        summary["uniformity"] = finalize_uniformity_totals(
            totals["uniformity"],
            sample_count,
            percentages,
        )
    if include_nuc:
        summary["nuc"] = finalize_nuc_totals(
            totals["nuc"],
            sample_count,
            percentages,
        )
    return summary


def make_delta_summary(p_out_summary, p0_summary, percentages, include_uniformity, include_nuc):
    delta = {
        metric: p_out_summary[metric] - p0_summary[metric]
        for metric in GEOMETRIC_METRICS
    }
    if include_uniformity:
        delta["uniformity"] = {}
        for percentage in list(percentages) + ["mean"]:
            delta["uniformity"][percentage] = {
                key: p_out_summary["uniformity"][percentage][key] - p0_summary["uniformity"][percentage][key]
                for key in ("uniformity", "imbalance", "clutter")
            }
    if include_nuc:
        delta["nuc"] = {}
        for percentage in list(percentages) + ["mean"]:
            delta["nuc"][percentage] = {
                "nuc": p_out_summary["nuc"][percentage]["nuc"] - p0_summary["nuc"][percentage]["nuc"]
            }
    return delta


def emit(logger, message):
    """Print and log the same line, so the two can never drift apart."""
    print(message)
    if logger is not None:
        logger.info(message)


def log_stage_summary(run_name, stage, summary, percentages, include_uniformity, include_nuc, logger):
    prefix = f"{run_name} {stage}"
    emit(
        logger,
        f"{prefix} CD: {summary['cd']:.5E}, "
        f"CD_fwd: {summary['cd_forward']:.5E}, "
        f"CD_bwd: {summary['cd_backward']:.5E}, "
        f"HD: {summary['hd']:.5E}, "
        f"P2F: {summary['p2f']:.5E}",
    )

    if include_uniformity:
        for percentage in percentages:
            values = summary["uniformity"][percentage]
            emit(
                logger,
                f"{prefix} Uniformity@{percentage * 100.0:.1f}%: "
                f"{values['uniformity']:.6E} "
                f"(imbalance {values['imbalance']:.6E}, clutter {values['clutter']:.6E})",
            )

        values = summary["uniformity"]["mean"]
        emit(
            logger,
            f"{prefix} Mean Uniformity: {values['uniformity']:.6E} "
            f"(imbalance {values['imbalance']:.6E}, clutter {values['clutter']:.6E})",
        )

    if not include_nuc:
        return

    for percentage in percentages:
        values = summary["nuc"][percentage]
        emit(logger, f"{prefix} NUC@{percentage * 100.0:.1f}%: {values['nuc']:.6E}")

    values = summary["nuc"]["mean"]
    emit(logger, f"{prefix} Mean NUC: {values['nuc']:.6E}")


def parse_test_args():
    parser = argparse.ArgumentParser(description="Offline AnchorFlowNet evaluation arguments")

    parser.add_argument("--test_pkl_path", default=DEFAULT_TEST_PKL_PATH, type=str, help="path to the test split pkl")
    parser.add_argument("--test_normalize", default=True, type=str2bool, help="whether to normalize test samples")
    parser.add_argument(
        "--weight_path",
        default=None,
        type=str,
        help=f"path to one trained AnchorFlowNet weight file; defaults to {DEFAULT_DFMR_WEIGHT_PATH}",
    )
    parser.add_argument("--weight_paths", nargs="+", default=None, type=str, help="one or more trained AnchorFlowNet weight files")
    parser.add_argument("--run_names", nargs="*", default=None, type=str, help="optional display names matching the weight paths")
    parser.add_argument("--save_dir", default="output/eval_anchorflownet", type=str, help="directory for evaluation logs and CSV")
    parser.add_argument("--batch_size", default=1, type=int, help="test batch size")
    parser.add_argument("--num_workers", default=4, type=int, help="number of dataloader workers")
    parser.add_argument("--num_steps", default=5, type=int, help="number of AnchorFlowNet refinement integration steps")
    parser.add_argument("--up_rate", default=None, type=int, help="optional interpolation rate; if omitted, infer from pkl batch metadata")
    parser.add_argument("--eval_uniformity", default=True, type=str2bool, help="whether to compute uniformity metrics")
    parser.add_argument(
        "--eval_nuc",
        default=True,
        type=str2bool,
        help="whether to compute PU-Net style Normalized Uniformity Coefficient",
    )
    parser.add_argument(
        "--percentages",
        default=DEFAULT_PERCENTAGES,
        type=str,
        help="comma-separated patch percentages, e.g. 0.004,0.006,0.008,0.010,0.012",
    )
    parser.add_argument("--num_seeds", default=100, type=int, help="number of GT patch centers per point cloud")
    parser.add_argument("--clamp_refined", default=True, type=str2bool, help="clamp refined points to [-1, 1], matching train_dfmr validation")
    parser.add_argument("--max_test_samples", default=0, type=int, help="optional debug limit; <=0 evaluates the full split")
    parser.add_argument("--print_only", default=False, type=str2bool, help="print metrics only; do not write logs or CSV")

    parser.add_argument(
        "--plsc_weight_path",
        default=DEFAULT_PLSC_WEIGHT_PATH,
        type=str,
        help="path to the pretrained PLSC checkpoint",
    )
    parser.add_argument("--plsc_max_up_rate", default=8, type=int, help="max up-rate used by the PLSC")
    parser.add_argument("--plsc_num_neighbors", default=16, type=int, help="KNN size used by the PLSC")
    parser.add_argument("--plsc_hidden_dim", default=128, type=int, help="hidden dimension used by the PLSC")
    parser.add_argument("--plsc_residual_scale", default=0.05, type=float, help="residual scale used by the PLSC")
    parser.add_argument("--plsc_slot_attention_temperature", default=1.0, type=float, help="neighbor softmax temperature used by the PLSC")
    parser.add_argument("--plsc_transformer_depth", default=3, type=int, help="number of PLSC transformer context blocks")
    parser.add_argument("--plsc_num_heads", default=4, type=int, help="number of PLSC transformer attention heads")
    parser.add_argument("--plsc_context_mask_ratio", default=0.20, type=float, help="PLSC patch token mask ratio")
    parser.add_argument("--plsc_completion_scale", default=0.35, type=float, help="PLSC coarse completion scale")
    parser.add_argument("--plsc_preserve_anchor_slot", default=True, type=str2bool, help="force support slot 0 to preserve its input anchor")
    parser.add_argument("--plsc_dropout", default=0.0, type=float, help="dropout used in PLSC transformer context blocks")
    parser.add_argument("--dfmr_sa1_npoint", default=0, type=int, help="DFMRVelocityField SA1 sampled points; <=0 auto-selects by up_rate")
    parser.add_argument("--dfmr_sa2_npoint", default=256, type=int, help="DFMRVelocityField SA2 sampled points")
    parser.add_argument("--dfmr_sa3_npoint", default=64, type=int, help="DFMRVelocityField SA3 sampled points")
    parser.add_argument("--dfmr_sa4_npoint", default=16, type=int, help="DFMRVelocityField SA4 sampled points")

    args = parser.parse_args()
    if args.weight_paths is not None and args.weight_path is not None:
        raise ValueError("Use either --weight_path or --weight_paths, not both")
    if args.weight_paths is None:
        args.weight_paths = (
            [args.weight_path]
            if args.weight_path is not None
            else [DEFAULT_DFMR_WEIGHT_PATH]
        )
    if args.run_names is not None and len(args.run_names) not in [0, len(args.weight_paths)]:
        raise ValueError("--run_names must be omitted or contain exactly one name per weight path")
    if args.num_steps <= 0:
        raise ValueError("--num_steps must be positive")
    if args.num_seeds <= 0:
        raise ValueError("--num_seeds must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    parse_percentages(args.percentages)
    return normalize_dfmr_args(args)


def evaluate_one_dfmr(args, weight_path, run_name, plsc, device, logger):
    test_dataset = DatasetTest(args)
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    dfmr = load_dfmr(weight_path, device, args)
    cd_module = ChamferDistance()
    percentages = parse_percentages(args.percentages)

    stage_totals = {
        stage: make_stage_totals(percentages, args.eval_uniformity, args.eval_nuc)
        for stage in STAGES
    }

    print(f"Evaluating {run_name} from {weight_path}")
    print(f"PLSC: {args.plsc_weight_path}")
    print(
        f"Settings: num_steps={args.num_steps}, clamp_refined={args.clamp_refined}, "
        f"eval_uniformity={args.eval_uniformity}, "
        f"eval_nuc={args.eval_nuc}, "
        f"percentages={','.join(f'{p:.4f}' for p in percentages)}, "
        f"num_seeds={args.num_seeds}, "
        f"dfmr_sa=({args.dfmr_sa1_npoint},{args.dfmr_sa2_npoint},{args.dfmr_sa3_npoint},{args.dfmr_sa4_npoint})"
    )
    if logger is not None:
        logger.info("Evaluating %s from %s", run_name, weight_path)
        logger.info("PLSC: %s", args.plsc_weight_path)
        logger.info(
            "DFMRVelocityField SA npoints: sa1=%d, sa2=%d, sa3=%d, sa4=%d",
            args.dfmr_sa1_npoint,
            args.dfmr_sa2_npoint,
            args.dfmr_sa3_npoint,
            args.dfmr_sa4_npoint,
        )
        logger.info(
            "Settings: num_steps=%d, clamp_refined=%s, eval_uniformity=%s, eval_nuc=%s, percentages=%s, num_seeds=%d",
            args.num_steps,
            args.clamp_refined,
            args.eval_uniformity,
            args.eval_nuc,
            ",".join(f"{p:.4f}" for p in percentages),
            args.num_seeds,
        )

    processed_samples = 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"evaluate {run_name}"):
            input_pts = batch["input_points"].contiguous().float().to(device)
            gt_pts = batch["gt_points"].contiguous().float().to(device)
            gt_normals = batch["gt_normals"].contiguous().float().to(device)
            sample_radius = batch["sample_radius"].contiguous().float().to(device).view(-1, 1, 1)
            current_up_rate = resolve_batch_up_rate(args, batch["up_rate"], split_name="test batch")

            p0 = plsc(input_pts, current_up_rate)
            p_out = integrate_dfmr(dfmr, p0, args.num_steps, args.clamp_refined)

            gt_pts_for_metrics = gt_pts * sample_radius
            stage_predictions = {
                "p0": p0 * sample_radius,
                "p_out": p_out * sample_radius,
            }

            for stage, pred_pts_for_metrics in stage_predictions.items():
                accumulate_geometric_metrics(
                    stage_totals[stage],
                    cd_module,
                    pred_pts_for_metrics,
                    gt_pts_for_metrics,
                    gt_normals,
                )

                if args.eval_uniformity or args.eval_nuc:
                    batch_size = pred_pts_for_metrics.shape[0]
                    for sample_idx in range(batch_size):
                        uniformity_results, nuc_results = distribution_metrics_for_one_cloud(
                            pred_pts_for_metrics[sample_idx],
                            gt_pts_for_metrics[sample_idx],
                            percentages=percentages,
                            num_seeds=args.num_seeds,
                            include_uniformity=args.eval_uniformity,
                            include_nuc=args.eval_nuc,
                        )
                        if args.eval_uniformity:
                            update_uniformity_totals(
                                stage_totals[stage]["uniformity"],
                                uniformity_results,
                                percentages,
                            )
                        if args.eval_nuc:
                            update_nuc_totals(
                                stage_totals[stage]["nuc"],
                                nuc_results,
                                percentages,
                            )

            processed_samples += input_pts.shape[0]
            if args.max_test_samples > 0 and processed_samples >= args.max_test_samples:
                break

    summaries = {
        stage: finalize_stage_summary(stage_totals[stage], percentages, args.eval_uniformity, args.eval_nuc)
        for stage in STAGES
    }
    summaries["delta_p_out_minus_p0"] = make_delta_summary(
        summaries["p_out"],
        summaries["p0"],
        percentages,
        args.eval_uniformity,
        args.eval_nuc,
    )

    for stage in STAGES:
        log_stage_summary(
            run_name,
            stage,
            summaries[stage],
            percentages,
            args.eval_uniformity,
            args.eval_nuc,
            logger,
        )
    log_stage_summary(
        run_name,
        "delta_p_out_minus_p0",
        summaries["delta_p_out_minus_p0"],
        percentages,
        args.eval_uniformity,
        args.eval_nuc,
        logger,
    )

    return summaries


def write_summary_row(writer, run_name, stage, percentage, summary, uniformity_values=None, nuc_values=None):
    writer.writerow({
        "run_name": run_name,
        "stage": stage,
        "percentage": percentage,
        "cd": f"{summary['cd']:.10E}",
        "cd_forward": f"{summary['cd_forward']:.10E}",
        "cd_backward": f"{summary['cd_backward']:.10E}",
        "hd": f"{summary['hd']:.10E}",
        "p2f": f"{summary['p2f']:.10E}",
        "uniformity": "" if uniformity_values is None else f"{uniformity_values['uniformity']:.10E}",
        "imbalance": "" if uniformity_values is None else f"{uniformity_values['imbalance']:.10E}",
        "clutter": "" if uniformity_values is None else f"{uniformity_values['clutter']:.10E}",
        "nuc": "" if nuc_values is None else f"{nuc_values['nuc']:.10E}",
    })


def write_csv(csv_path, all_summaries, percentages, include_uniformity, include_nuc):
    fieldnames = [
        "run_name",
        "stage",
        "percentage",
        "cd",
        "cd_forward",
        "cd_backward",
        "hd",
        "p2f",
        "uniformity",
        "imbalance",
        "clutter",
        "nuc",
    ]
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for run_name, summaries in all_summaries.items():
            for stage in list(STAGES) + ["delta_p_out_minus_p0"]:
                summary = summaries[stage]
                if include_uniformity or include_nuc:
                    for percentage in percentages:
                        write_summary_row(
                            writer,
                            run_name,
                            stage,
                            f"{percentage:.6f}",
                            summary,
                            summary["uniformity"][percentage] if include_uniformity else None,
                            summary["nuc"][percentage] if include_nuc else None,
                        )
                    write_summary_row(
                        writer,
                        run_name,
                        stage,
                        "mean",
                        summary,
                        summary["uniformity"]["mean"] if include_uniformity else None,
                        summary["nuc"]["mean"] if include_nuc else None,
                    )
                else:
                    write_summary_row(writer, run_name, stage, "", summary)


def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.print_only:
        output_dir = None
        logger = None
    else:
        output_dir = Path(args.save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger = get_logger("eval_anchorflownet", output_dir)

    if logger is not None:
        logger.info("Using device: %s", device)
        logger.info(args)
    print(f"Using device: {device}")

    plsc = build_plsc(args, device, logger)

    weight_paths = [Path(path) for path in args.weight_paths]
    if args.run_names:
        run_names = args.run_names
    else:
        run_names = [infer_run_name(path) for path in weight_paths]

    all_summaries = {}
    for weight_path, run_name in zip(weight_paths, run_names):
        all_summaries[run_name] = evaluate_one_dfmr(
            args,
            weight_path,
            run_name,
            plsc,
            device,
            logger,
        )

    if not args.print_only:
        csv_path = output_dir / "metrics_by_stage_and_patch_ratio.csv"
        write_csv(
            csv_path,
            all_summaries,
            parse_percentages(args.percentages),
            args.eval_uniformity,
            args.eval_nuc,
        )
        if logger is not None:
            logger.info("Saved evaluation CSV to %s", csv_path)
        print(f"Saved evaluation CSV to: {csv_path}")


if __name__ == "__main__":
    test(parse_test_args())

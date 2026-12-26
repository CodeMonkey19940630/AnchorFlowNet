import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from dataset.dataset import get_record_paths, get_record_sample_name, load_ply_points, load_records_from_pkl
from models.chamfer_distance import ChamferDistance
from models.plsc import PLSC
from models.dfmr import DFMRVelocityField


DEFAULT_PKL_PATH = Path("/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_test.pkl")
DEFAULT_PLSC_WEIGHT_PATH = (
    PROJECT_ROOT
    / "weight"
    / "shapenet_256_to_2048_x8"
    / "best_valid_plsc.pth"
)
DEFAULT_DFMR_WEIGHT_PATH = (
    PROJECT_ROOT
    / "weight"
    / "shapenet_256_to_2048_x8"
    / "best_valid_dfmr.pth"
)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"yes", "true", "t", "y", "1"}:
        return True
    if value in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def extract_state_dict(checkpoint, candidate_keys=("model_state_dict", "model", "state_dict")):
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in candidate_keys:
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value
    return checkpoint


def load_dfmr(weight_path: Path, device, args):
    if not weight_path.is_file():
        raise FileNotFoundError(f"AnchorFlowNet weight file does not exist: {weight_path}")

    dfmr = DFMRVelocityField(
        sa1_npoint=args.dfmr_sa1_npoint,
        sa2_npoint=args.dfmr_sa2_npoint,
        sa3_npoint=args.dfmr_sa3_npoint,
        sa4_npoint=args.dfmr_sa4_npoint,
    ).to(device)
    checkpoint = torch.load(weight_path, map_location=device)
    load_result = dfmr.load_state_dict(extract_state_dict(checkpoint), strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        print(
            "Warning: AnchorFlowNet checkpoint loaded with "
            f"missing_keys={load_result.missing_keys}, "
            f"unexpected_keys={load_result.unexpected_keys}"
        )
    dfmr.eval()
    return dfmr


def build_plsc(args, device):
    weight_path = Path(args.plsc_weight_path)
    if not weight_path.is_file():
        raise FileNotFoundError(f"PLSC checkpoint does not exist: {weight_path}")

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

    checkpoint = torch.load(weight_path, map_location=device)
    plsc.load_state_dict(extract_state_dict(checkpoint), strict=True)
    plsc.eval()
    for param in plsc.parameters():
        param.requires_grad_(False)
    return plsc


def choose_record(records, sample_index, random_sample, seed):
    if not records:
        raise ValueError("pkl contains no records")

    if random_sample:
        rng = random.Random(seed)
        sample_index = rng.randrange(len(records))

    sample_index = int(sample_index)
    if sample_index < 0 or sample_index >= len(records):
        raise IndexError(f"sample_index={sample_index} out of range [0, {len(records) - 1}]")

    return sample_index, records[sample_index]


def normalize_pair(input_points, gt_points):
    centroid = input_points.mean(axis=0, keepdims=True).astype(np.float32)
    centered_input = input_points - centroid
    radius = np.linalg.norm(centered_input, axis=1).max(keepdims=True).astype(np.float32)
    radius = np.maximum(radius, 1e-12).reshape(1, 1).astype(np.float32)

    normalized_input = centered_input / radius
    normalized_gt = (gt_points - centroid) / radius
    return normalized_input.astype(np.float32), normalized_gt.astype(np.float32), centroid, radius


def denormalize(points, centroid, radius):
    return points * radius.reshape(1, 1) + centroid.reshape(1, 3)


def write_ascii_ply(path: Path, points, colors=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {points.shape}")

    colors = None if colors is None else np.asarray(colors, dtype=np.uint8)
    if colors is not None and colors.shape != points.shape:
        raise ValueError(f"colors must have shape {points.shape}, got {colors.shape}")

    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        if colors is not None:
            handle.write("property uchar red\n")
            handle.write("property uchar green\n")
            handle.write("property uchar blue\n")
        handle.write("end_header\n")

        if colors is None:
            for x, y, z in points:
                handle.write(f"{x:.8f} {y:.8f} {z:.8f}\n")
        else:
            for (x, y, z), (r, g, b) in zip(points, colors):
                handle.write(f"{x:.8f} {y:.8f} {z:.8f} {int(r)} {int(g)} {int(b)}\n")


def get_output_relative_dir(records, input_path, sample_name):
    """Mirror the dataset directory hierarchy below its common input root."""
    input_path = Path(input_path).resolve()
    input_parents = [Path(record["input_path"]).resolve().parent for record in records]
    dataset_root = Path(os.path.commonpath([str(path) for path in input_parents]))

    try:
        relative_dir = input_path.parent.relative_to(dataset_root)
    except ValueError:
        relative_dir = Path(sample_name)

    # A single-record PKL has no inferable hierarchy below its common root.
    if relative_dir == Path("."):
        relative_dir = Path(sample_name)
    return relative_dir


def save_outputs(output_dir, relative_dir, input_points, p0_points, p_out_points, gt_points):
    sample_dir = output_dir / relative_dir
    sample_dir.mkdir(parents=True, exist_ok=True)

    colors = {
        "input": np.array([30, 90, 255], dtype=np.uint8),
        "p0": np.array([255, 185, 40], dtype=np.uint8),
        "p_out": np.array([255, 55, 35], dtype=np.uint8),
        "gt": np.array([35, 180, 95], dtype=np.uint8),
    }

    write_ascii_ply(sample_dir / "input.ply", input_points)
    write_ascii_ply(sample_dir / "p0_plsc.ply", p0_points)
    write_ascii_ply(sample_dir / "p_out_anchorflownet.ply", p_out_points)
    write_ascii_ply(sample_dir / "gt.ply", gt_points)

    combined_points = np.concatenate([input_points, p0_points, p_out_points, gt_points], axis=0)
    combined_colors = np.concatenate(
        [
            np.tile(colors["input"], (len(input_points), 1)),
            np.tile(colors["p0"], (len(p0_points), 1)),
            np.tile(colors["p_out"], (len(p_out_points), 1)),
            np.tile(colors["gt"], (len(gt_points), 1)),
        ],
        axis=0,
    )
    write_ascii_ply(sample_dir / "comparison_colored.ply", combined_points, combined_colors)
    return sample_dir


def chamfer_summary(cd_module, pred_points, gt_points, device):
    pred = torch.from_numpy(pred_points).float().unsqueeze(0).to(device)
    gt = torch.from_numpy(gt_points).float().unsqueeze(0).to(device)
    dist_pred_to_gt, dist_gt_to_pred, _, _ = cd_module(pred, gt)
    cd_forward = dist_pred_to_gt.mean().item()
    cd_backward = dist_gt_to_pred.mean().item()
    cd = 0.5 * (cd_forward + cd_backward)
    hd = max(dist_pred_to_gt.max().item(), dist_gt_to_pred.max().item()) ** 0.5
    return {
        "cd": cd,
        "cd_forward": cd_forward,
        "cd_backward": cd_backward,
        "hd": hd,
    }


@torch.no_grad()
def infer_one(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    records = load_records_from_pkl(args.pkl_path)
    sample_index, record = choose_record(records, args.sample_index, args.random_sample, args.seed)
    sample_name = get_record_sample_name(record) or f"sample_{sample_index:06d}"

    input_path, gt_path = get_record_paths(record)
    input_points = load_ply_points(input_path, return_normals=False).astype(np.float32)
    gt_points = load_ply_points(gt_path, return_normals=False).astype(np.float32)
    normalized_input, _, centroid, radius = normalize_pair(input_points, gt_points)

    up_rate = int(args.up_rate) if args.up_rate is not None else int(record.get("up_rate", 0) or 0)
    if up_rate <= 0:
        raise ValueError("Could not resolve up_rate from --up_rate or pkl record")
    if up_rate > int(args.plsc_max_up_rate):
        raise ValueError(
            f"up_rate={up_rate} exceeds plsc_max_up_rate={args.plsc_max_up_rate}; "
            "use a compatible plsc checkpoint/config"
        )

    dfmr = load_dfmr(Path(args.weight_path), device, args)
    plsc = build_plsc(args, device)

    input_tensor = torch.from_numpy(normalized_input).float().unsqueeze(0).to(device)
    p0_tensor = plsc(input_tensor, up_rate)
    p_out_tensor = p0_tensor.clone()

    steps = int(args.num_steps)
    if steps <= 0:
        raise ValueError(f"num_steps should be positive, got {steps}")
    for step_idx in range(steps):
        alpha = step_idx / steps * torch.ones(p_out_tensor.shape[0], device=device)
        predicted_velocity = dfmr(p_out_tensor, alpha)
        p_out_tensor = p_out_tensor + (1.0 / steps) * predicted_velocity

    if args.clamp_refined:
        p_out_tensor = p_out_tensor.clamp(-1, 1)

    p0_points = denormalize(p0_tensor.squeeze(0).detach().cpu().numpy(), centroid, radius)
    p_out_points = denormalize(p_out_tensor.squeeze(0).detach().cpu().numpy(), centroid, radius)

    dataset_output_name = args.dataset_output_name or Path(args.pkl_path).stem
    output_dir = Path(args.save_dir) / dataset_output_name
    output_relative_dir = get_output_relative_dir(records, input_path, sample_name)
    sample_dir = save_outputs(
        output_dir, output_relative_dir, input_points, p0_points, p_out_points, gt_points
    )

    cd_module = ChamferDistance(chunk_size=args.chamfer_chunk_size).to(device)
    p0_metrics = chamfer_summary(cd_module, p0_points, gt_points, device)
    p_out_metrics = chamfer_summary(cd_module, p_out_points, gt_points, device)
    delta_metrics = {
        key: p_out_metrics[key] - p0_metrics[key]
        for key in p0_metrics
    }

    metadata = {
        "sample_index": sample_index,
        "sample_name": sample_name,
        "dataset_output_name": dataset_output_name,
        "output_relative_dir": str(output_relative_dir),
        "input_path": str(input_path),
        "gt_path": str(gt_path),
        "record_text_label": record.get("text_label", ""),
        "up_rate": up_rate,
        "num_steps": steps,
        "clamp_refined": bool(args.clamp_refined),
        "device": str(device),
        "weights": {
            "plsc": str(args.plsc_weight_path),
            "dfmr": str(args.weight_path),
        },
        "point_counts": {
            "input": int(len(input_points)),
            "gt": int(len(gt_points)),
            "p0": int(len(p0_points)),
            "p_out": int(len(p_out_points)),
        },
        "normalization": {
            "centroid": centroid.reshape(-1).astype(float).tolist(),
            "radius": float(radius.reshape(-1)[0]),
        },
        "metrics": {
            "p0": p0_metrics,
            "p_out": p_out_metrics,
            "delta_p_out_minus_p0": delta_metrics,
        },
        "outputs": {
            "input": str(sample_dir / "input.ply"),
            "p0": str(sample_dir / "p0_plsc.ply"),
            "p_out": str(sample_dir / "p_out_anchorflownet.ply"),
            "gt": str(sample_dir / "gt.ply"),
            "comparison_colored": str(sample_dir / "comparison_colored.ply"),
        },
    }

    metadata_path = sample_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(f"Sample: {sample_name} (index {sample_index})")
    print(f"Input/GT/P0/Pout: {len(input_points)}/{len(gt_points)}/{len(p0_points)}/{len(p_out_points)}")
    print(
        "P0       CD {cd:.5E}, CD_fwd {cd_forward:.5E}, CD_bwd {cd_backward:.5E}, HD {hd:.5E}".format(
            **p0_metrics
        )
    )
    print(
        "Pout     CD {cd:.5E}, CD_fwd {cd_forward:.5E}, CD_bwd {cd_backward:.5E}, HD {hd:.5E}".format(
            **p_out_metrics
        )
    )
    print(
        "Delta    CD {cd:.5E}, CD_fwd {cd_forward:.5E}, CD_bwd {cd_backward:.5E}, HD {hd:.5E}".format(
            **delta_metrics
        )
    )
    print(f"Saved outputs to: {sample_dir}")
    print(f"Saved metadata to: {metadata_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Infer one pkl sample with AnchorFlowNet PLSC completion + DFMR refinement.")
    parser.add_argument("--pkl_path", default=str(DEFAULT_PKL_PATH), type=str, help="dataset pkl to sample from")
    parser.add_argument("--sample_index", default=0, type=int, help="record index in the pkl")
    parser.add_argument("--random_sample", default=False, type=str2bool, help="choose one random record instead of sample_index")
    parser.add_argument("--seed", default=21, type=int, help="random seed used when random_sample=True")
    parser.add_argument("--up_rate", default=None, type=int, help="optional up-rate override; default reads the pkl record")
    parser.add_argument("--num_steps", default=5, type=int, help="number of AnchorFlowNet refinement integration steps")
    parser.add_argument("--clamp_refined", default=True, type=str2bool, help="clamp refined normalized points to [-1, 1]")
    parser.add_argument("--device", default=None, type=str, help="override device, e.g. cuda:0 or cpu")
    parser.add_argument("--save_dir", default=str(PROJECT_ROOT / "example"), type=str, help="output directory")
    parser.add_argument(
        "--dataset_output_name",
        default=None,
        type=str,
        help="optional directory name created under save_dir; default is the pkl filename stem",
    )
    parser.add_argument("--weight_path", default=str(DEFAULT_DFMR_WEIGHT_PATH), type=str, help="trained AnchorFlowNet checkpoint")
    parser.add_argument(
        "--plsc_weight_path",
        default=str(DEFAULT_PLSC_WEIGHT_PATH),
        type=str,
        help="pretrained PLSC checkpoint",
    )
    parser.add_argument("--chamfer_chunk_size", default=1024, type=int, help="chunk size for pure torch Chamfer metrics")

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
    parser.add_argument("--dfmr_sa1_npoint", default=1024, type=int, help="DFMRVelocityField SA1 sampled points")
    parser.add_argument("--dfmr_sa2_npoint", default=256, type=int, help="DFMRVelocityField SA2 sampled points")
    parser.add_argument("--dfmr_sa3_npoint", default=64, type=int, help="DFMRVelocityField SA3 sampled points")
    parser.add_argument("--dfmr_sa4_npoint", default=16, type=int, help="DFMRVelocityField SA4 sampled points")
    return parser.parse_args()


if __name__ == "__main__":
    infer_one(parse_args())

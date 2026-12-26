import argparse
import json
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from infer_anchorflownet import (  # noqa: E402
    DEFAULT_PLSC_WEIGHT_PATH,
    DEFAULT_DFMR_WEIGHT_PATH,
    build_plsc,
    denormalize,
    load_dfmr,
    normalize_pair,
    str2bool,
    write_ascii_ply,
)
from models.fps import fps as torch_fps  # noqa: E402


DEFAULT_H5_DIR = Path("/mnt/scratch/dwdh0363/ScanObjectNN")
DEFAULT_SAVE_DIR = PROJECT_ROOT / "example" / "scanobjectnn_anchorflownet"
SCANOBJECTNN_CLASSES = [
    "bag",
    "bin",
    "box",
    "cabinet",
    "chair",
    "desk",
    "display",
    "door",
    "shelf",
    "table",
    "bed",
    "pillow",
    "sink",
    "sofa",
    "toilet",
]
CLASS_TO_LABEL = {name: idx for idx, name in enumerate(SCANOBJECTNN_CLASSES)}


def split_name_from_path(h5_path: Path):
    stem = h5_path.stem.lower()
    if stem.startswith("training"):
        return "train"
    if stem.startswith("test"):
        return "test"
    return stem


def resolve_h5_entries(args):
    if args.h5_paths:
        entries = [(split_name_from_path(Path(path)), Path(path)) for path in args.h5_paths]
    else:
        h5_dir = Path(args.h5_dir)
        if args.split == "train":
            entries = [("train", h5_dir / "training_objectdataset.h5")]
        elif args.split == "test":
            entries = [("test", h5_dir / "test_objectdataset.h5")]
        elif args.split == "all":
            entries = [
                ("train", h5_dir / "training_objectdataset.h5"),
                ("test", h5_dir / "test_objectdataset.h5"),
            ]
        else:
            raise ValueError(f"Unsupported split: {args.split}")

    missing = [str(path) for _, path in entries if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing h5 file(s): " + ", ".join(missing))
    return entries


def parse_sample_indices(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        tokens = []
        for item in value:
            tokens.extend(str(item).replace(",", " ").split())
    else:
        tokens = str(value).replace(",", " ").split()
    if not tokens:
        return None
    return [int(token) for token in tokens]


def resolve_label_filter(args):
    label_filter = None if args.label_filter is None else int(args.label_filter)
    if args.class_name:
        class_label = CLASS_TO_LABEL[args.class_name.lower()]
        if label_filter is not None and label_filter != class_label:
            raise ValueError(
                f"--class_name {args.class_name!r} maps to label {class_label}, "
                f"but --label_filter is {label_filter}"
            )
        label_filter = class_label
    return label_filter


def resolve_indices(record_count, args, labels=None):
    if record_count <= 0:
        raise ValueError("H5 dataset contains no records")

    explicit_indices = parse_sample_indices(args.sample_indices)
    if explicit_indices is not None:
        for index in explicit_indices:
            if index < 0 or index >= record_count:
                raise IndexError(f"sample index={index} out of range [0, {record_count - 1}]")
        return explicit_indices

    label_filter = resolve_label_filter(args)
    if label_filter is not None:
        if labels is None:
            raise ValueError("--label_filter/--class_name requires an H5 label dataset")
        label_array = np.asarray(labels)
        candidates = np.flatnonzero(label_array == label_filter).astype(int).tolist()
        if not candidates:
            raise ValueError(f"No samples found with label={label_filter}")
    else:
        candidates = list(range(record_count))

    if args.random_sample:
        sample_count = int(args.num_samples)
        if sample_count <= 0:
            sample_count = len(candidates)
        sample_count = min(sample_count, len(candidates))
        rng = random.Random(args.seed)
        return sorted(rng.sample(candidates, sample_count))

    start = int(args.sample_index)
    if start < 0 or start >= len(candidates):
        raise IndexError(f"sample_index={start} out of selected range [0, {len(candidates) - 1}]")

    if int(args.num_samples) == 0:
        stop = len(candidates)
    else:
        stop = min(len(candidates), start + int(args.num_samples))
    return candidates[start:stop]


def resolve_up_rate(args):
    if args.up_rate is not None:
        return int(args.up_rate)

    input_num_points = int(args.input_num_points)
    output_num_points = int(args.output_num_points)
    if output_num_points % input_num_points != 0:
        raise ValueError(
            f"output_num_points={output_num_points} must be divisible by input_num_points={input_num_points}"
        )
    return output_num_points // input_num_points


def ensure_xyz(points, source_name):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2:
        raise ValueError(f"{source_name} must have shape [N, 3], got {points.shape}")
    if points.shape[1] < 3 and points.shape[0] >= 3:
        points = points.T
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"{source_name} must have at least 3 coordinate channels, got {points.shape}")

    points = points[:, :3].astype(np.float32, copy=True)
    finite_mask = np.isfinite(points).all(axis=1)
    if not finite_mask.all():
        points = points[finite_mask]
    if len(points) == 0:
        raise ValueError(f"{source_name} contains no finite xyz points")
    return points


def fps_downsample(points, num_points, device):
    if len(points) < num_points:
        raise ValueError(f"Cannot FPS sample {num_points} points from only {len(points)} input points")

    points_tensor = torch.from_numpy(points).float().unsqueeze(0).to(device)
    sampled_tensor, indices_tensor = torch_fps(points_tensor, int(num_points))
    sampled = sampled_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
    indices = indices_tensor.squeeze(0).detach().cpu().numpy().astype(np.int64)
    return sampled, indices


@torch.no_grad()
def upsample_with_anchorflownet(input_points, source_points, dfmr, plsc, device, args, up_rate):
    normalized_input, _, centroid, radius = normalize_pair(input_points, source_points)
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
    return p0_points.astype(np.float32), p_out_points.astype(np.float32), centroid, radius


def save_scan_outputs(
    output_dir,
    split_name,
    sample_index,
    label,
    source_points,
    input_points,
    p0_points,
    p_out_points,
    fps_indices,
    metadata,
):
    label_suffix = "unknown" if label is None else str(int(label))
    sample_name = f"{split_name}_{sample_index:06d}_label_{label_suffix}"
    sample_dir = output_dir / sample_name
    sample_dir.mkdir(parents=True, exist_ok=True)

    source_path = sample_dir / "source_2048.ply"
    input_path = sample_dir / "input_256.ply"
    p0_path = sample_dir / "p0_plsc_2048.ply"
    p_out_path = sample_dir / "p_out_anchorflownet_2048.ply"
    comparison_path = sample_dir / "comparison_colored.ply"

    write_ascii_ply(source_path, source_points)
    write_ascii_ply(input_path, input_points)
    write_ascii_ply(p0_path, p0_points)
    write_ascii_ply(p_out_path, p_out_points)

    colors = {
        "input": np.array([30, 90, 255], dtype=np.uint8),
        "p0": np.array([255, 185, 40], dtype=np.uint8),
        "p_out": np.array([255, 55, 35], dtype=np.uint8),
        "source": np.array([35, 180, 95], dtype=np.uint8),
    }
    combined_points = np.concatenate([input_points, p0_points, p_out_points, source_points], axis=0)
    combined_colors = np.concatenate(
        [
            np.tile(colors["input"], (len(input_points), 1)),
            np.tile(colors["p0"], (len(p0_points), 1)),
            np.tile(colors["p_out"], (len(p_out_points), 1)),
            np.tile(colors["source"], (len(source_points), 1)),
        ],
        axis=0,
    )
    write_ascii_ply(comparison_path, combined_points, combined_colors)

    metadata = dict(metadata)
    metadata.update(
        {
            "sample_name": sample_name,
            "label": None if label is None else int(label),
            "fps_indices": fps_indices.astype(int).tolist(),
            "outputs": {
                "source_2048": str(source_path),
                "input_256": str(input_path),
                "p0_plsc_2048": str(p0_path),
                "p_out_anchorflownet_2048": str(p_out_path),
                "comparison_colored": str(comparison_path),
            },
        }
    )
    metadata_path = sample_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    return sample_dir


@torch.no_grad()
def infer_scanobjectnn(args):
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    up_rate = resolve_up_rate(args)
    if up_rate > int(args.plsc_max_up_rate):
        raise ValueError(
            f"up_rate={up_rate} exceeds plsc_max_up_rate={args.plsc_max_up_rate}; "
            "use a compatible plsc checkpoint/config"
        )

    dfmr = load_dfmr(Path(args.weight_path), device, args)
    plsc = build_plsc(args, device)

    output_dir = Path(args.save_dir)
    entries = resolve_h5_entries(args)
    total_saved = 0

    for split_name, h5_path in entries:
        with h5py.File(h5_path, "r") as h5_file:
            if args.data_key not in h5_file:
                raise KeyError(f"{h5_path} does not contain data key {args.data_key!r}")

            data = h5_file[args.data_key]
            labels = h5_file[args.label_key] if args.label_key in h5_file else None
            indices = resolve_indices(data.shape[0], args, labels=labels)

            label_filter = resolve_label_filter(args)
            filter_text = "" if label_filter is None else f", label_filter={label_filter}"
            print(f"Loaded {h5_path}: data={data.shape}, selected={len(indices)}{filter_text}, device={device}")

            for progress_idx, sample_index in enumerate(indices, start=1):
                source_points = ensure_xyz(data[sample_index], f"{h5_path}:{args.data_key}[{sample_index}]")
                label = None if labels is None else labels[sample_index].item()

                input_points, fps_indices = fps_downsample(source_points, int(args.input_num_points), device)
                p0_points, p_out_points, centroid, radius = upsample_with_anchorflownet(
                    input_points,
                    source_points,
                    dfmr,
                    plsc,
                    device,
                    args,
                    up_rate,
                )

                expected_output_points = int(args.output_num_points)
                if len(p0_points) != expected_output_points or len(p_out_points) != expected_output_points:
                    raise ValueError(
                        "Unexpected output point count: "
                        f"P0={len(p0_points)}, Pout={len(p_out_points)}, expected={expected_output_points}"
                    )

                metadata = {
                    "h5_path": str(h5_path),
                    "split": split_name,
                    "sample_index": int(sample_index),
                    "data_key": args.data_key,
                    "label_key": args.label_key if labels is not None else None,
                    "label_name": (
                        SCANOBJECTNN_CLASSES[int(label)]
                        if label is not None and 0 <= int(label) < len(SCANOBJECTNN_CLASSES)
                        else None
                    ),
                    "device": str(device),
                    "up_rate": int(up_rate),
                    "num_steps": int(args.num_steps),
                    "clamp_refined": bool(args.clamp_refined),
                    "weights": {
                        "plsc": str(args.plsc_weight_path),
                        "dfmr": str(args.weight_path),
                    },
                    "point_counts": {
                        "source": int(len(source_points)),
                        "input": int(len(input_points)),
                        "p0": int(len(p0_points)),
                        "p_out": int(len(p_out_points)),
                    },
                    "normalization": {
                        "centroid": centroid.reshape(-1).astype(float).tolist(),
                        "radius": float(radius.reshape(-1)[0]),
                    },
                }

                sample_dir = save_scan_outputs(
                    output_dir,
                    split_name,
                    sample_index,
                    label,
                    source_points,
                    input_points,
                    p0_points,
                    p_out_points,
                    fps_indices,
                    metadata,
                )
                total_saved += 1
                print(f"[{progress_idx}/{len(indices)}] saved {sample_dir}")

    print(f"Done. Saved {total_saved} sample(s) under {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Infer ScanObjectNN h5 samples with FPS 2048->256 and AnchorFlowNet 256->2048 upsampling."
    )
    parser.add_argument("--h5_dir", default=str(DEFAULT_H5_DIR), type=str, help="directory containing ScanObjectNN h5 files")
    parser.add_argument(
        "--h5_paths",
        default=None,
        nargs="*",
        help="explicit h5 file(s); overrides --h5_dir and --split",
    )
    parser.add_argument("--split", default="test", choices=["train", "test", "all"], help="ScanObjectNN split to infer")
    parser.add_argument("--data_key", default="data", type=str, help="H5 dataset key for point clouds")
    parser.add_argument("--label_key", default="label", type=str, help="H5 dataset key for labels")
    parser.add_argument(
        "--class_name",
        default=None,
        choices=SCANOBJECTNN_CLASSES,
        help="optional ScanObjectNN class filter, e.g. toilet",
    )
    parser.add_argument("--label_filter", default=None, type=int, help="optional integer label filter")
    parser.add_argument(
        "--sample_indices",
        default=None,
        nargs="*",
        help="explicit H5 sample indices, comma- or space-separated; overrides class/range selection",
    )
    parser.add_argument("--sample_index", default=0, type=int, help="first sample index to infer when random_sample=False")
    parser.add_argument("--num_samples", default=1, type=int, help="number of samples to infer; 0 means all remaining")
    parser.add_argument("--random_sample", default=False, type=str2bool, help="choose random samples instead of a range")
    parser.add_argument("--seed", default=21, type=int, help="random seed used when random_sample=True")
    parser.add_argument("--input_num_points", default=256, type=int, help="FPS downsampled point count")
    parser.add_argument("--output_num_points", default=2048, type=int, help="expected upsampled point count")
    parser.add_argument("--up_rate", default=None, type=int, help="optional up-rate override; default output/input")
    parser.add_argument("--num_steps", default=5, type=int, help="number of AnchorFlowNet refinement integration steps")
    parser.add_argument("--clamp_refined", default=True, type=str2bool, help="clamp refined normalized points to [-1, 1]")
    parser.add_argument("--device", default=None, type=str, help="override device, e.g. cuda:0 or cpu")
    parser.add_argument("--save_dir", default=str(DEFAULT_SAVE_DIR), type=str, help="output directory")
    parser.add_argument("--weight_path", default=str(DEFAULT_DFMR_WEIGHT_PATH), type=str, help="trained AnchorFlowNet checkpoint")
    parser.add_argument(
        "--plsc_weight_path",
        default=str(DEFAULT_PLSC_WEIGHT_PATH),
        type=str,
        help="pretrained PLSC checkpoint",
    )

    parser.add_argument("--plsc_max_up_rate", default=8, type=int, help="max up-rate used by the PLSC")
    parser.add_argument("--plsc_num_neighbors", default=16, type=int, help="KNN size used by the PLSC")
    parser.add_argument("--plsc_hidden_dim", default=128, type=int, help="hidden dimension used by the PLSC")
    parser.add_argument("--plsc_residual_scale", default=0.05, type=float, help="residual scale used by the PLSC")
    parser.add_argument("--plsc_slot_attention_temperature", default=1.0, type=float, help="neighbor softmax temperature")
    parser.add_argument("--plsc_transformer_depth", default=3, type=int, help="number of PLSC transformer blocks")
    parser.add_argument("--plsc_num_heads", default=4, type=int, help="number of PLSC transformer attention heads")
    parser.add_argument("--plsc_context_mask_ratio", default=0.20, type=float, help="PLSC patch token mask ratio")
    parser.add_argument("--plsc_completion_scale", default=0.35, type=float, help="PLSC coarse completion scale")
    parser.add_argument("--plsc_preserve_anchor_slot", default=True, type=str2bool, help="force support slot 0 to preserve its input anchor")
    parser.add_argument("--plsc_dropout", default=0.0, type=float, help="dropout used in PLSC transformer blocks")
    parser.add_argument("--dfmr_sa1_npoint", default=1024, type=int, help="DFMRVelocityField SA1 sampled points")
    parser.add_argument("--dfmr_sa2_npoint", default=256, type=int, help="DFMRVelocityField SA2 sampled points")
    parser.add_argument("--dfmr_sa3_npoint", default=64, type=int, help="DFMRVelocityField SA3 sampled points")
    parser.add_argument("--dfmr_sa4_npoint", default=16, type=int, help="DFMRVelocityField SA4 sampled points")
    return parser.parse_args()


if __name__ == "__main__":
    infer_scanobjectnn(parse_args())

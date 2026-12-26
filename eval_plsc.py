import argparse
import csv
import sys
from pathlib import Path

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from dataset.dataset import DatasetTest
from eval_anchorflownet import (
    DEFAULT_PERCENTAGES,
    accumulate_geometric_metrics,
    distribution_metrics_for_one_cloud,
    extract_state_dict,
    finalize_stage_summary,
    get_logger,
    infer_run_name,
    log_stage_summary,
    make_delta_summary,
    make_stage_totals,
    parse_percentages,
    resolve_batch_up_rate,
    str2bool,
    update_nuc_totals,
    update_uniformity_totals,
    write_summary_row,
)
from models.chamfer_distance import ChamferDistance
from models.interpolation import midpoint_interpolate
from models.plsc import PLSC


DEFAULT_TEST_PKL_PATH = "/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data_256_4096/shapenet_test.pkl"
DEFAULT_PLSC_WEIGHT_PATH = str(
    PROJECT_ROOT
    / "weight"
    / "shapenet_256_to_4096_x16"
    / "best_valid_plsc.pth"
)

PLSC_STAGE = "plsc"
MIDPOINT_STAGE = "midpoint"
DELTA_STAGE = "delta_plsc_minus_midpoint"


def torch_load_checkpoint(weight_path, device):
    try:
        return torch.load(weight_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(weight_path, map_location=device)


def checkpoint_args_value(checkpoint, key):
    if not isinstance(checkpoint, dict):
        return None

    saved_args = checkpoint.get("args")
    if isinstance(saved_args, dict):
        return saved_args.get(key)
    if saved_args is not None:
        return getattr(saved_args, key, None)
    return None


def infer_model_config_from_state_dict(state_dict):
    inferred = {}

    support_slot_embedding = state_dict.get("support_slot_embedding")
    if support_slot_embedding is not None and support_slot_embedding.dim() == 2:
        inferred["max_up_rate"] = int(support_slot_embedding.shape[0])
        inferred["hidden_dim"] = int(support_slot_embedding.shape[1])

    slot_neighbor_attention_bias = state_dict.get("slot_neighbor_attention_bias")
    if slot_neighbor_attention_bias is not None and slot_neighbor_attention_bias.dim() == 2:
        inferred["max_up_rate"] = int(slot_neighbor_attention_bias.shape[0])
        inferred["num_neighbors"] = int(slot_neighbor_attention_bias.shape[1])

    block_indices = []
    for key in state_dict:
        parts = key.split(".")
        if (
            len(parts) >= 3
            and parts[0] == "anchor_context_blocks"
            and parts[1].isdigit()
        ):
            block_indices.append(int(parts[1]))
    if block_indices:
        inferred["transformer_depth"] = max(block_indices) + 1

    return inferred


def resolve_model_config(args, checkpoint, state_dict):
    inferred = infer_model_config_from_state_dict(state_dict)
    fallback = {
        "max_up_rate": 8,
        "num_neighbors": None,
        "hidden_dim": 128,
        "residual_scale": 0.05,
        "slot_attention_temperature": 1.0,
        "transformer_depth": 3,
        "num_heads": 4,
        "context_mask_ratio": 0.20,
        "completion_scale": 0.35,
        "preserve_anchor_slot": True,
        "dropout": 0.0,
    }

    config = {}
    for key, fallback_value in fallback.items():
        value = getattr(args, key, None)
        if value is None:
            value = checkpoint_args_value(checkpoint, key)
        if value is None:
            value = inferred.get(key)
        if value is None:
            value = fallback_value

        if key == "num_neighbors" and value is not None and int(value) <= 0:
            value = inferred.get(key)
        config[key] = value

    return config


def load_plsc(weight_path, args, device, logger):
    weight_path = Path(weight_path)
    if not weight_path.is_file():
        raise FileNotFoundError(f"PLSC checkpoint does not exist: {weight_path}")

    checkpoint = torch_load_checkpoint(weight_path, device)
    state_dict = extract_state_dict(checkpoint)
    config = resolve_model_config(args, checkpoint, state_dict)

    plsc = PLSC(**config).to(device)
    plsc.load_state_dict(state_dict, strict=True)
    plsc.eval()
    for param in plsc.parameters():
        param.requires_grad_(False)

    para_num = sum(p.numel() for p in plsc.parameters())
    print(f"Loaded PLSC: {weight_path}")
    print(f"PLSC config: {config}")
    print(f"PLSC parameters: {para_num / 1e3:.4f} K")

    if logger is not None:
        logger.info("Loaded PLSC: %s", weight_path)
        logger.info("PLSC config: %s", config)
        logger.info("PLSC parameters: %.4f K", para_num / 1e3)
        if isinstance(checkpoint, dict):
            logger.info(
                "Checkpoint metadata: epoch=%s, best_valid_loss=%s, best_valid_score=%s",
                checkpoint.get("epoch"),
                checkpoint.get("best_valid_loss"),
                checkpoint.get("best_valid_score"),
            )

    return plsc, checkpoint


def update_distribution_totals(stage_totals, p0, p_gt, percentages, args):
    if not args.eval_uniformity and not args.eval_nuc:
        return

    for sample_idx in range(p0.shape[0]):
        uniformity_results, nuc_results = distribution_metrics_for_one_cloud(
            p0[sample_idx],
            p_gt[sample_idx],
            percentages=percentages,
            num_seeds=args.num_seeds,
            include_uniformity=args.eval_uniformity,
            include_nuc=args.eval_nuc,
        )
        if args.eval_uniformity:
            update_uniformity_totals(
                stage_totals["uniformity"],
                uniformity_results,
                percentages,
            )
        if args.eval_nuc:
            update_nuc_totals(
                stage_totals["nuc"],
                nuc_results,
                percentages,
            )


def evaluate_plsc(args, plsc, weight_path, run_name, device, logger):
    test_dataset = DatasetTest(args)
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    cd_module = ChamferDistance(chunk_size=args.chunk_size).to(device)
    percentages = parse_percentages(args.percentages)

    stages = [PLSC_STAGE]
    if args.eval_midpoint:
        stages.append(MIDPOINT_STAGE)

    stage_totals = {
        stage: make_stage_totals(percentages, args.eval_uniformity, args.eval_nuc)
        for stage in stages
    }

    print(f"Evaluating {run_name} from {weight_path}")
    print(
        f"Settings: batch_size={args.batch_size}, eval_midpoint={args.eval_midpoint}, "
        f"eval_uniformity={args.eval_uniformity}, eval_nuc={args.eval_nuc}, "
        f"percentages={','.join(f'{p:.4f}' for p in percentages)}, "
        f"num_seeds={args.num_seeds}, test_pkl_path={args.test_pkl_path}"
    )
    if logger is not None:
        logger.info("Evaluating %s from %s", run_name, weight_path)
        logger.info(
            "Settings: batch_size=%d, eval_midpoint=%s, eval_uniformity=%s, eval_nuc=%s, "
            "percentages=%s, num_seeds=%d, test_pkl_path=%s",
            args.batch_size,
            args.eval_midpoint,
            args.eval_uniformity,
            args.eval_nuc,
            ",".join(f"{p:.4f}" for p in percentages),
            args.num_seeds,
            args.test_pkl_path,
        )

    processed_samples = 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"evaluate {run_name}"):
            p_in = batch["input_points"].contiguous().float().to(device)
            p_gt = batch["gt_points"].contiguous().float().to(device)
            gt_normals = batch["gt_normals"].contiguous().float().to(device)
            sample_radius = batch["sample_radius"].contiguous().float().to(device).view(-1, 1, 1)
            current_up_rate = resolve_batch_up_rate(args, batch["up_rate"], split_name="test batch")

            p_gt_for_metrics = p_gt * sample_radius
            stage_predictions = {
                PLSC_STAGE: plsc(p_in, current_up_rate) * sample_radius,
            }
            if args.eval_midpoint:
                stage_predictions[MIDPOINT_STAGE] = (
                    midpoint_interpolate(current_up_rate, p_in) * sample_radius
                )

            for stage, p0_for_metrics in stage_predictions.items():
                accumulate_geometric_metrics(
                    stage_totals[stage],
                    cd_module,
                    p0_for_metrics,
                    p_gt_for_metrics,
                    gt_normals,
                )
                update_distribution_totals(
                    stage_totals[stage],
                    p0_for_metrics,
                    p_gt_for_metrics,
                    percentages,
                    args,
                )

            processed_samples += p_in.shape[0]
            if args.max_test_samples > 0 and processed_samples >= args.max_test_samples:
                break

    summaries = {
        stage: finalize_stage_summary(stage_totals[stage], percentages, args.eval_uniformity, args.eval_nuc)
        for stage in stages
    }
    if args.eval_midpoint:
        summaries[DELTA_STAGE] = make_delta_summary(
            summaries[PLSC_STAGE],
            summaries[MIDPOINT_STAGE],
            percentages,
            args.eval_uniformity,
            args.eval_nuc,
        )

    for stage in stages:
        log_stage_summary(
            run_name,
            stage,
            summaries[stage],
            percentages,
            args.eval_uniformity,
            args.eval_nuc,
            logger,
        )
    if args.eval_midpoint:
        log_stage_summary(
            run_name,
            DELTA_STAGE,
            summaries[DELTA_STAGE],
            percentages,
            args.eval_uniformity,
            args.eval_nuc,
            logger,
        )

    return summaries


def write_csv(csv_path, all_summaries, percentages, include_uniformity, include_nuc, include_midpoint):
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
    stages = [PLSC_STAGE]
    if include_midpoint:
        stages.extend([MIDPOINT_STAGE, DELTA_STAGE])

    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for run_name, summaries in all_summaries.items():
            for stage in stages:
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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PLSC checkpoints")

    parser.add_argument("--test_pkl_path", default=DEFAULT_TEST_PKL_PATH, type=str, help="path to the test split pkl")
    parser.add_argument("--test_normalize", default=True, type=str2bool, help="whether to normalize test samples")
    parser.add_argument(
        "--weight_path",
        default=DEFAULT_PLSC_WEIGHT_PATH,
        type=str,
        help="path to a trained PLSC checkpoint",
    )
    parser.add_argument("--run_name", default=None, type=str, help="optional display name")
    parser.add_argument("--save_dir", default="output/eval_plsc", type=str, help="directory for logs and CSV")
    parser.add_argument("--batch_size", default=1, type=int, help="test batch size")
    parser.add_argument("--num_workers", default=4, type=int, help="number of dataloader workers")
    parser.add_argument("--up_rate", default=None, type=int, help="optional interpolation rate; if omitted, infer from pkl metadata")
    parser.add_argument("--chunk_size", default=1024, type=int, help="ChamferDistance chunk size")
    parser.add_argument("--eval_midpoint", default=True, type=str2bool, help="also evaluate midpoint interpolation baseline")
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
    parser.add_argument("--max_test_samples", default=0, type=int, help="optional debug limit; <=0 evaluates the full split")
    parser.add_argument("--print_only", default=False, type=str2bool, help="print metrics only; do not write logs or CSV")

    parser.add_argument("--max_up_rate", default=None, type=int, help="override PLSC max_up_rate; defaults to checkpoint args")
    parser.add_argument("--num_neighbors", default=None, type=int, help="override KNN size; defaults to checkpoint args")
    parser.add_argument("--hidden_dim", default=None, type=int, help="override PLSC hidden dimension")
    parser.add_argument("--residual_scale", default=None, type=float, help="override residual scale")
    parser.add_argument(
        "--slot_attention_temperature",
        default=None,
        type=float,
        help="override support-slot attention temperature",
    )
    parser.add_argument("--transformer_depth", default=None, type=int, help="override number of transformer context blocks")
    parser.add_argument("--num_heads", default=None, type=int, help="override number of transformer attention heads")
    parser.add_argument("--context_mask_ratio", default=None, type=float, help="override context mask ratio")
    parser.add_argument("--completion_scale", default=None, type=float, help="override coarse completion scale")
    parser.add_argument(
        "--preserve_anchor_slot",
        default=None,
        type=str2bool,
        help="override whether support slot 0 preserves its input anchor",
    )
    parser.add_argument("--dropout", default=None, type=float, help="override transformer dropout")

    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num_workers must be non-negative")
    if args.chunk_size <= 0:
        raise ValueError("--chunk_size must be positive")
    if args.num_seeds <= 0:
        raise ValueError("--num_seeds must be positive")
    parse_percentages(args.percentages)
    return args


def test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.print_only:
        output_dir = None
        logger = None
    else:
        output_dir = Path(args.save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger = get_logger("eval_plsc", output_dir)

    if logger is not None:
        logger.info("Using device: %s", device)
        logger.info(args)
    print(f"Using device: {device}")

    plsc, _ = load_plsc(args.weight_path, args, device, logger)
    run_name = args.run_name or infer_run_name(args.weight_path)
    summaries = {
        run_name: evaluate_plsc(args, plsc, args.weight_path, run_name, device, logger)
    }

    if not args.print_only:
        csv_path = output_dir / "metrics_by_stage_and_patch_ratio.csv"
        write_csv(
            csv_path,
            summaries,
            parse_percentages(args.percentages),
            args.eval_uniformity,
            args.eval_nuc,
            args.eval_midpoint,
        )
        if logger is not None:
            logger.info("Saved evaluation CSV to %s", csv_path)
        print(f"Saved evaluation CSV to: {csv_path}")


if __name__ == "__main__":
    test(parse_args())

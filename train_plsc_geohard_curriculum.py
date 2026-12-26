import argparse
import copy
import math
import random
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset.dataset import DatasetTrain, DatasetValid
from models.chamfer_distance import ChamferDistance
from models.interpolation import midpoint_interpolate
from models.plsc import PLSC
from train_plsc import (
    build_step_scheduler,
    chamfer_loss,
    fps_cycle_consistency_loss,
    get_logger,
    load_plsc_checkpoint,
    per_sample_cd,
    repulsion_loss,
    resolve_batch_up_rate,
    set_seed,
    setup_experiment_dirs,
    str2bool,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PLSC with ordinary/GeoHard curriculum mixing"
    )

    parser.add_argument("--seed", default=21, type=int, help="seed")
    parser.add_argument(
        "--simple_train_pkl_path",
        default="/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_train.pkl",
        type=str,
        help="path to the ordinary/simple training split pkl",
    )
    parser.add_argument(
        "--hard_train_pkl_path",
        default="/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data_cndhard_256_2048/shapenet_train.pkl",
        type=str,
        help="path to the hard training split pkl",
    )
    parser.add_argument(
        "--simple_valid_pkl_path",
        default="/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_valid.pkl",
        type=str,
        help="path to the ordinary/simple validation split pkl",
    )
    parser.add_argument(
        "--hard_valid_pkl_path",
        default="/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data_cndhard_256_2048/shapenet_valid.pkl",
        type=str,
        help="path to the hard validation split pkl",
    )
    parser.add_argument("--valid_normalize", default=True, type=str2bool, help="whether to normalize validation samples")
    parser.add_argument("--up_rate", default=None, type=int, help="optional interpolation rate; if omitted, infer from pkl metadata")

    parser.add_argument("--hard_ratio_start", default=0.10, type=float, help="hard-batch ratio at epoch 1")
    parser.add_argument("--hard_ratio_end", default=0.50, type=float, help="hard-batch ratio after curriculum warmup")
    parser.add_argument("--hard_ratio_warmup_epochs", default=32, type=int, help="epochs used to ramp hard ratio")
    parser.add_argument(
        "--hard_ratio_schedule",
        default="linear",
        choices=["linear", "cosine", "constant"],
        help="schedule used to move from hard_ratio_start to hard_ratio_end",
    )
    parser.add_argument(
        "--steps_per_epoch",
        default=0,
        type=int,
        help="mixed batches per epoch; <=0 uses max(len(simple_loader), len(hard_loader))",
    )

    parser.add_argument("--max_up_rate", default=8, type=int, help="maximum up_rate supported by the module")
    parser.add_argument("--num_neighbors", default=16, type=int, help="KNN neighbors; <=0 chooses an automatic value")
    parser.add_argument("--hidden_dim", default=128, type=int, help="PLSC hidden dimension")
    parser.add_argument("--residual_scale", default=0.05, type=float, help="maximum local residual scale")
    parser.add_argument(
        "--slot_attention_temperature",
        default=1.0,
        type=float,
        help="support-slot cross-patch attention temperature",
    )
    parser.add_argument("--transformer_depth", default=3, type=int, help="number of transformer context blocks")
    parser.add_argument("--num_heads", default=4, type=int, help="number of transformer attention heads")
    parser.add_argument("--context_mask_ratio", default=0.20, type=float, help="training-time patch token mask ratio")
    parser.add_argument("--completion_scale", default=0.35, type=float, help="maximum coarse completion scale")
    parser.add_argument(
        "--preserve_anchor_slot",
        default=True,
        type=str2bool,
        help="force support slot 0 to preserve its input anchor",
    )
    parser.add_argument("--dropout", default=0.0, type=float, help="dropout used in transformer context blocks")

    parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
    parser.add_argument("--lr_step_size", default=8, type=int, help="number of epochs between LR decays")
    parser.add_argument("--lr_gamma", default=0.5, type=float, help="multiplicative LR decay")
    parser.add_argument("--epochs", default=64, type=int, help="training epochs")
    parser.add_argument("--batch_size", default=8, type=int, help="batch size")
    parser.add_argument("--num_workers", default=4, type=int, help="workers number")
    parser.add_argument("--out_path", default="./output/train_plsc_shapenet_geohard_curriculum_256_to_2048_x8", type=str)
    parser.add_argument("--weight_path", default=None, type=str, help="optional PLSC checkpoint")

    parser.add_argument("--train_cd_sample_num", default=2048, type=int, help="sampled pred/gt points for train CD")
    parser.add_argument("--chunk_size", default=1024, type=int, help="ChamferDistance chunk size")
    parser.add_argument("--residual_reg_weight", default=0.1, type=float, help="local residual regularization weight")
    parser.add_argument("--repulsion_weight", default=0.05, type=float, help="optional repulsion loss weight")
    parser.add_argument("--repulsion_sample_num", default=512, type=int, help="sample count for repulsion loss")
    parser.add_argument("--repulsion_k", default=5, type=int, help="nearest neighbors for repulsion loss")
    parser.add_argument("--repulsion_radius", default=0.02, type=float, help="minimum spacing target for repulsion")
    parser.add_argument("--valid_repulsion_weight", default=None, type=float, help="validation score repulsion weight")
    parser.add_argument("--valid_repulsion_sample_num", default=256, type=int, help="validation repulsion sample count")
    parser.add_argument("--fps_cycle_weight", default=0.005, type=float, help="FPS downsample cycle consistency weight")
    parser.add_argument(
        "--fps_cycle_source",
        default="all",
        choices=["all", "generated"],
        help="source points used by FPS-cycle",
    )

    parser.add_argument("--valid_every", default=1, type=int, help="validation interval in epochs")
    parser.add_argument("--max_valid_samples", default=0, type=int, help="limit each validation split; <=0 uses all")
    parser.add_argument(
        "--simple_baseline_cd",
        default=0.0,
        type=float,
        help="reference simple-valid CD; >0 enables no-regression checkpoint guard",
    )
    parser.add_argument(
        "--simple_cd_tolerance",
        default=0.02,
        type=float,
        help="relative simple-valid CD tolerance used by the no-regression guard",
    )

    return validate_args(parser.parse_args())


def validate_args(args):
    if float(args.hard_ratio_start) < 0.0 or float(args.hard_ratio_start) > 1.0:
        raise ValueError(f"hard_ratio_start must be in [0, 1], got {args.hard_ratio_start}")
    if float(args.hard_ratio_end) < 0.0 or float(args.hard_ratio_end) > 1.0:
        raise ValueError(f"hard_ratio_end must be in [0, 1], got {args.hard_ratio_end}")
    if int(args.hard_ratio_warmup_epochs) <= 0:
        raise ValueError(f"hard_ratio_warmup_epochs must be positive, got {args.hard_ratio_warmup_epochs}")
    if int(args.steps_per_epoch) < 0:
        raise ValueError(f"steps_per_epoch must be non-negative, got {args.steps_per_epoch}")
    if float(args.simple_baseline_cd) < 0.0:
        raise ValueError(f"simple_baseline_cd must be non-negative, got {args.simple_baseline_cd}")
    if float(args.simple_cd_tolerance) < 0.0:
        raise ValueError(f"simple_cd_tolerance must be non-negative, got {args.simple_cd_tolerance}")
    if float(args.fps_cycle_weight) < 0.0:
        raise ValueError(f"fps_cycle_weight must be non-negative, got {args.fps_cycle_weight}")
    if float(args.repulsion_weight) < 0.0:
        raise ValueError(f"repulsion_weight must be non-negative, got {args.repulsion_weight}")
    if args.valid_repulsion_weight is None:
        args.valid_repulsion_weight = float(args.repulsion_weight)
    if float(args.valid_repulsion_weight) < 0.0:
        raise ValueError(f"valid_repulsion_weight must be non-negative, got {args.valid_repulsion_weight}")
    if int(args.valid_repulsion_sample_num) <= 0:
        raise ValueError(f"valid_repulsion_sample_num must be positive, got {args.valid_repulsion_sample_num}")
    if int(args.valid_every) <= 0:
        raise ValueError(f"valid_every must be positive, got {args.valid_every}")
    if int(args.max_up_rate) <= 0:
        raise ValueError(f"max_up_rate must be positive, got {args.max_up_rate}")
    return args


def make_data_args(args, train_pkl_path=None, valid_pkl_path=None):
    data_args = copy.copy(args)
    if train_pkl_path is not None:
        data_args.train_pkl_path = train_pkl_path
    if valid_pkl_path is not None:
        data_args.valid_pkl_path = valid_pkl_path
    return data_args


def hard_ratio_for_epoch(args, epoch_index):
    start = float(args.hard_ratio_start)
    end = float(args.hard_ratio_end)
    if args.hard_ratio_schedule == "constant":
        return end

    warmup_epochs = max(1, int(args.hard_ratio_warmup_epochs))
    if warmup_epochs == 1:
        progress = 1.0
    else:
        progress = min(1.0, max(0.0, epoch_index / float(warmup_epochs - 1)))

    if args.hard_ratio_schedule == "cosine":
        progress = 0.5 - 0.5 * math.cos(math.pi * progress)
    return start + (end - start) * progress


def make_epoch_domains(steps_per_epoch, hard_ratio):
    hard_steps = int(round(int(steps_per_epoch) * float(hard_ratio)))
    hard_steps = min(max(hard_steps, 0), int(steps_per_epoch))
    simple_steps = int(steps_per_epoch) - hard_steps
    domains = ["hard"] * hard_steps + ["simple"] * simple_steps
    random.shuffle(domains)
    return domains


def next_from_loader(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def new_train_stats():
    return {
        "count": 0,
        "total": 0.0,
        "cd": 0.0,
        "residual": 0.0,
        "repulsion": 0.0,
        "fps_cycle": 0.0,
        "fps_anchor": 0.0,
        "fps_anchor_count": 0,
    }


def update_train_stats(stats, total_loss, cd, residual_reg, repel, fps_cycle, fps_anchor_ratio):
    stats["count"] += 1
    stats["total"] += total_loss.item()
    stats["cd"] += cd.item()
    stats["residual"] += residual_reg.item()
    stats["repulsion"] += repel.item()
    stats["fps_cycle"] += fps_cycle.item()
    if fps_anchor_ratio is not None:
        stats["fps_anchor"] += fps_anchor_ratio.item()
        stats["fps_anchor_count"] += 1


def average_train_stats(stats):
    count = int(stats["count"])
    if count == 0:
        return {
            "total": float("nan"),
            "cd": float("nan"),
            "residual": float("nan"),
            "repulsion": float("nan"),
            "fps_cycle": float("nan"),
            "fps_anchor": float("nan"),
        }
    return {
        "total": stats["total"] / count,
        "cd": stats["cd"] / count,
        "residual": stats["residual"] / count,
        "repulsion": stats["repulsion"] / count,
        "fps_cycle": stats["fps_cycle"] / count,
        "fps_anchor": (
            stats["fps_anchor"] / stats["fps_anchor_count"]
            if stats["fps_anchor_count"] > 0
            else float("nan")
        ),
    }


def combine_train_stats(left, right):
    combined = new_train_stats()
    for key in ["count", "total", "cd", "residual", "repulsion", "fps_cycle", "fps_anchor", "fps_anchor_count"]:
        combined[key] = left[key] + right[key]
    return combined


def write_train_scalars(writer, prefix, stats, epoch_index):
    averages = average_train_stats(stats)
    writer.add_scalar(f"{prefix}/batch_count", stats["count"], epoch_index)
    writer.add_scalar(f"{prefix}/total_loss", averages["total"], epoch_index)
    writer.add_scalar(f"{prefix}/cd_loss", averages["cd"], epoch_index)
    writer.add_scalar(f"{prefix}/residual_reg", averages["residual"], epoch_index)
    writer.add_scalar(f"{prefix}/repulsion_loss", averages["repulsion"], epoch_index)
    writer.add_scalar(f"{prefix}/fps_cycle_loss", averages["fps_cycle"], epoch_index)
    if not math.isnan(averages["fps_anchor"]):
        writer.add_scalar(f"{prefix}/fps_anchor_ratio", averages["fps_anchor"], epoch_index)
    return averages


def validate_one_split(plsc, valid_loader, args, cd_module, device, split_name):
    plsc.eval()
    plsc_total = 0.0
    midpoint_total = 0.0
    plsc_repulsion_total = 0.0
    midpoint_repulsion_total = 0.0
    valid_count = 0
    use_valid_repulsion = float(args.valid_repulsion_weight) > 0.0

    with torch.no_grad():
        for batch in tqdm(valid_loader, desc=f"validation {split_name}", leave=False):
            if args.max_valid_samples > 0 and valid_count >= args.max_valid_samples:
                break

            p_in = batch["input_points"].contiguous().float().to(device)
            p_gt = batch["gt_points"].contiguous().float().to(device)
            sample_radius = batch["sample_radius"].contiguous().float().to(device).view(-1, 1, 1)
            current_up_rate = resolve_batch_up_rate(args, batch["up_rate"], split_name=f"{split_name} valid batch")

            p0 = plsc(p_in, current_up_rate)
            midpoint_pts = midpoint_interpolate(current_up_rate, p_in)

            p_gt_scaled = p_gt * sample_radius
            plsc_cd = per_sample_cd(cd_module, p0 * sample_radius, p_gt_scaled)
            midpoint_cd = per_sample_cd(cd_module, midpoint_pts * sample_radius, p_gt_scaled)

            batch_samples = plsc_cd.numel()
            if use_valid_repulsion:
                plsc_repulsion = repulsion_loss(
                    p0,
                    sample_num=args.valid_repulsion_sample_num,
                    k=args.repulsion_k,
                    radius=args.repulsion_radius,
                )
                midpoint_repulsion = repulsion_loss(
                    midpoint_pts,
                    sample_num=args.valid_repulsion_sample_num,
                    k=args.repulsion_k,
                    radius=args.repulsion_radius,
                )
                plsc_repulsion_total += plsc_repulsion.item() * batch_samples
                midpoint_repulsion_total += midpoint_repulsion.item() * batch_samples

            plsc_total += plsc_cd.sum().item()
            midpoint_total += midpoint_cd.sum().item()
            valid_count += batch_samples

    if valid_count == 0:
        raise ValueError(f"{split_name} validation loader is empty")

    plsc_cd = plsc_total / valid_count
    midpoint_cd = midpoint_total / valid_count
    plsc_repulsion = plsc_repulsion_total / valid_count if use_valid_repulsion else 0.0
    midpoint_repulsion = midpoint_repulsion_total / valid_count if use_valid_repulsion else 0.0
    return {
        "count": valid_count,
        "plsc_cd": plsc_cd,
        "midpoint_cd": midpoint_cd,
        "delta_cd": plsc_cd - midpoint_cd,
        "plsc_repulsion": plsc_repulsion,
        "midpoint_repulsion": midpoint_repulsion,
        "score": plsc_cd + float(args.valid_repulsion_weight) * plsc_repulsion,
        "midpoint_score": midpoint_cd + float(args.valid_repulsion_weight) * midpoint_repulsion,
    }


def write_valid_scalars(writer, split_name, metrics, epoch_index):
    prefix = f"valid_{split_name}"
    writer.add_scalar(f"{prefix}/plsc_cd", metrics["plsc_cd"], epoch_index)
    writer.add_scalar(f"{prefix}/midpoint_cd", metrics["midpoint_cd"], epoch_index)
    writer.add_scalar(f"{prefix}/plsc_minus_midpoint", metrics["delta_cd"], epoch_index)
    writer.add_scalar(f"{prefix}/plsc_score", metrics["score"], epoch_index)
    writer.add_scalar(f"{prefix}/midpoint_score", metrics["midpoint_score"], epoch_index)
    writer.add_scalar(f"{prefix}/plsc_repulsion", metrics["plsc_repulsion"], epoch_index)
    writer.add_scalar(f"{prefix}/midpoint_repulsion", metrics["midpoint_repulsion"], epoch_index)


def log_valid_metrics(logger, split_name, epoch, args, metrics):
    logger.info(
        "VALID %s epoch: %d/%d, PLSC CD: %.5E, midpoint CD: %.5E, delta: %.5E, "
        "PLSC repulsion: %.5E, midpoint repulsion: %.5E, score: %.5E",
        split_name,
        epoch + 1,
        args.epochs,
        metrics["plsc_cd"],
        metrics["midpoint_cd"],
        metrics["delta_cd"],
        metrics["plsc_repulsion"],
        metrics["midpoint_repulsion"],
        metrics["score"],
    )


def simple_guard_passed(args, simple_metrics):
    if float(args.simple_baseline_cd) <= 0.0:
        return True, None
    simple_limit = float(args.simple_baseline_cd) * (1.0 + float(args.simple_cd_tolerance))
    return simple_metrics["plsc_cd"] <= simple_limit, simple_limit


def save_checkpoint(path, plsc, optimizer, epoch, args, simple_metrics, hard_metrics, hard_ratio):
    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": plsc.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "simple_valid": simple_metrics,
            "hard_valid": hard_metrics,
            "hard_ratio": hard_ratio,
            "args": vars(args),
        },
        path,
    )


def train(args):
    set_seed(args.seed)
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    simple_train_dataset = DatasetTrain(make_data_args(args, train_pkl_path=args.simple_train_pkl_path))
    hard_train_dataset = DatasetTrain(make_data_args(args, train_pkl_path=args.hard_train_pkl_path))
    simple_train_loader = torch.utils.data.DataLoader(
        dataset=simple_train_dataset,
        shuffle=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    hard_train_loader = torch.utils.data.DataLoader(
        dataset=hard_train_dataset,
        shuffle=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    simple_valid_dataset = DatasetValid(make_data_args(args, valid_pkl_path=args.simple_valid_pkl_path))
    hard_valid_dataset = DatasetValid(make_data_args(args, valid_pkl_path=args.hard_valid_pkl_path))
    simple_valid_loader = torch.utils.data.DataLoader(
        dataset=simple_valid_dataset,
        shuffle=False,
        batch_size=1,
        num_workers=args.num_workers,
    )
    hard_valid_loader = torch.utils.data.DataLoader(
        dataset=hard_valid_dataset,
        shuffle=False,
        batch_size=1,
        num_workers=args.num_workers,
    )

    steps_per_epoch = int(args.steps_per_epoch)
    if steps_per_epoch <= 0:
        steps_per_epoch = max(len(simple_train_loader), len(hard_train_loader))
    if steps_per_epoch <= 0:
        raise ValueError("Training loaders are empty")

    experiment_id, output_dir, ckpt_dir, log_dir = setup_experiment_dirs(args.out_path)
    writer = SummaryWriter(str(log_dir))
    logger = get_logger("train_plsc_geohard_curriculum", log_dir)
    logger.info("Experiment ID: %s", experiment_id)
    logger.info("Output dir: %s", output_dir)
    logger.info("Using device: %s", device)
    logger.info(args)
    logger.info(
        "Train samples: simple=%d, hard=%d; valid samples: simple=%d, hard=%d; steps_per_epoch=%d",
        len(simple_train_dataset),
        len(hard_train_dataset),
        len(simple_valid_dataset),
        len(hard_valid_dataset),
        steps_per_epoch,
    )
    if args.simple_baseline_cd > 0.0:
        logger.info(
            "Simple no-regression guard: plsc_cd <= %.6E (baseline %.6E, tolerance %.2f%%)",
            args.simple_baseline_cd * (1.0 + args.simple_cd_tolerance),
            args.simple_baseline_cd,
            args.simple_cd_tolerance * 100.0,
        )
    else:
        logger.info("Simple no-regression guard is disabled because simple_baseline_cd <= 0")

    plsc = PLSC(
        max_up_rate=args.max_up_rate,
        num_neighbors=args.num_neighbors,
        hidden_dim=args.hidden_dim,
        residual_scale=args.residual_scale,
        slot_attention_temperature=args.slot_attention_temperature,
        transformer_depth=args.transformer_depth,
        num_heads=args.num_heads,
        context_mask_ratio=args.context_mask_ratio,
        completion_scale=args.completion_scale,
        preserve_anchor_slot=args.preserve_anchor_slot,
        dropout=args.dropout,
    ).to(device)
    load_plsc_checkpoint(plsc, args.weight_path, device, logger)

    para_num = sum(p.numel() for p in plsc.parameters())
    logger.info("PLSC parameters: %.4f K", para_num / 1e3)
    logger.info(repr(plsc))

    optimizer = optim.Adam(plsc.parameters(), lr=args.lr)
    scheduler = build_step_scheduler(optimizer, args)
    cd_module = ChamferDistance(chunk_size=args.chunk_size).to(device)

    best_guarded_hard_score = float("inf")
    best_any_hard_score = float("inf")
    best_valid_path = ckpt_dir / "best_valid_plsc.pth"
    best_hard_path = ckpt_dir / "best_geohard_plsc.pth"

    simple_iter = iter(simple_train_loader)
    hard_iter = iter(hard_train_loader)

    logger.info("========== Begin Curriculum Training ==========")
    for epoch in range(args.epochs):
        hard_ratio = hard_ratio_for_epoch(args, epoch)
        domains = make_epoch_domains(steps_per_epoch, hard_ratio)
        logger.info(
            "********* Epoch %d ********* hard_ratio=%.4f hard_batches=%d simple_batches=%d",
            epoch + 1,
            hard_ratio,
            domains.count("hard"),
            domains.count("simple"),
        )
        writer.add_scalar("schedule/hard_ratio", hard_ratio, epoch)

        plsc.train()
        simple_stats = new_train_stats()
        hard_stats = new_train_stats()

        for domain in tqdm(domains, desc="training", leave=False):
            if domain == "hard":
                batch, hard_iter = next_from_loader(hard_iter, hard_train_loader)
                stats = hard_stats
            else:
                batch, simple_iter = next_from_loader(simple_iter, simple_train_loader)
                stats = simple_stats

            p_in = batch["input_points"].contiguous().float().to(device)
            p_gt = batch["gt_points"].contiguous().float().to(device)
            current_up_rate = resolve_batch_up_rate(args, batch["up_rate"], split_name=f"{domain} train batch")

            p0, aux = plsc(p_in, current_up_rate, return_aux=True)
            cd = chamfer_loss(cd_module, p0, p_gt, sample_num=args.train_cd_sample_num)
            residual_reg = aux["residual"].square().mean()

            if float(args.repulsion_weight) > 0.0:
                repel = repulsion_loss(
                    p0,
                    sample_num=args.repulsion_sample_num,
                    k=args.repulsion_k,
                    radius=args.repulsion_radius,
                )
            else:
                repel = p0.new_zeros(())

            if float(args.fps_cycle_weight) > 0.0:
                fps_cycle, fps_anchor_ratio = fps_cycle_consistency_loss(
                    cd_module,
                    p0,
                    p_in,
                    current_up_rate,
                    source_mode=args.fps_cycle_source,
                )
            else:
                fps_cycle = p0.new_zeros(())
                fps_anchor_ratio = None

            total_loss = (
                cd
                + float(args.residual_reg_weight) * residual_reg
                + float(args.repulsion_weight) * repel
                + float(args.fps_cycle_weight) * fps_cycle
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
            update_train_stats(stats, total_loss, cd, residual_reg, repel, fps_cycle, fps_anchor_ratio)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        overall_stats = combine_train_stats(simple_stats, hard_stats)
        overall_avg = write_train_scalars(writer, "train", overall_stats, epoch)
        simple_avg = write_train_scalars(writer, "train_simple", simple_stats, epoch)
        hard_avg = write_train_scalars(writer, "train_hard", hard_stats, epoch)
        writer.add_scalar("train/lr", current_lr, epoch)

        interval = time.time() - start
        logger.info(
            "epoch: %d/%d, avg total_loss: %.6E, avg cd_loss: %.6E, "
            "simple_cd: %.6E, hard_cd: %.6E, lr: %.8f, time: %d mins %.1f secs",
            epoch + 1,
            args.epochs,
            overall_avg["total"],
            overall_avg["cd"],
            simple_avg["cd"],
            hard_avg["cd"],
            current_lr,
            interval / 60,
            interval % 60,
        )

        should_validate = (epoch + 1) % int(args.valid_every) == 0 or epoch + 1 == args.epochs
        if not should_validate:
            writer.flush()
            continue

        simple_metrics = validate_one_split(plsc, simple_valid_loader, args, cd_module, device, "simple")
        hard_metrics = validate_one_split(plsc, hard_valid_loader, args, cd_module, device, "hard")
        write_valid_scalars(writer, "simple", simple_metrics, epoch)
        write_valid_scalars(writer, "hard", hard_metrics, epoch)
        log_valid_metrics(logger, "simple", epoch, args, simple_metrics)
        log_valid_metrics(logger, "hard", epoch, args, hard_metrics)

        simple_ok, simple_limit = simple_guard_passed(args, simple_metrics)
        if simple_limit is not None:
            logger.info(
                "Simple guard: PLSC CD %.5E %s limit %.5E",
                simple_metrics["plsc_cd"],
                "<=" if simple_ok else ">",
                simple_limit,
            )

        if hard_metrics["score"] < best_any_hard_score:
            best_any_hard_score = hard_metrics["score"]
            save_checkpoint(best_hard_path, plsc, optimizer, epoch, args, simple_metrics, hard_metrics, hard_ratio)
            logger.info(
                "Saved best-hard checkpoint: epoch %d, hard score %.5E, simple CD %.5E, path %s",
                epoch + 1,
                hard_metrics["score"],
                simple_metrics["plsc_cd"],
                best_hard_path,
            )

        if simple_ok and hard_metrics["score"] < best_guarded_hard_score:
            best_guarded_hard_score = hard_metrics["score"]
            save_checkpoint(best_valid_path, plsc, optimizer, epoch, args, simple_metrics, hard_metrics, hard_ratio)
            logger.info(
                "Saved guarded best PLSC checkpoint: epoch %d, GeoHard score %.5E, simple CD %.5E, path %s",
                epoch + 1,
                hard_metrics["score"],
                simple_metrics["plsc_cd"],
                best_valid_path,
            )
        elif not simple_ok:
            logger.info("Skipped guarded checkpoint because simple validation regressed beyond tolerance")

        writer.flush()


if __name__ == "__main__":
    train(parse_args())

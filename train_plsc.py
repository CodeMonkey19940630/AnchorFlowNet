import argparse
import logging
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset.dataset import DatasetTrain, DatasetValid
from models.chamfer_distance import ChamferDistance
from models.fps import furthest_sampling, index_points
from models.interpolation import midpoint_interpolate
from models.plsc import PLSC


def str2bool(val):
    """把命令行传入的字符串解析成 bool。

    argparse 默认不能很好地处理 ``--xxx true/false`` 这种写法，所以这里
    支持 yes/no、true/false、t/f、y/n 等常见形式。
    """
    if isinstance(val, bool):
        return val
    if val.lower() in ["yes", "true", "t", "y"]:
        return True
    if val.lower() in ["no", "false", "f", "n"]:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def set_seed(seed):
    """固定随机种子，尽量让训练结果可复现。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def build_step_scheduler(optimizer, args):
    """构建按 epoch 衰减学习率的 StepLR scheduler。"""
    step_size = int(args.lr_step_size)
    gamma = float(args.lr_gamma)
    if step_size <= 0:
        raise ValueError(f"lr_step_size should be positive, got {step_size}")
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"lr_gamma should be in (0, 1], got {gamma}")
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)


def resolve_batch_up_rate(args, batch_up_rate, split_name):
    """解析当前 batch 使用的上采样倍率 up_rate。

    数据集中可能每个样本都带有 up_rate metadata。这个函数会检查同一个
    batch 内的 up_rate 是否一致；如果命令行额外传了 ``--up_rate``，也会
    检查它和数据 metadata 是否匹配。
    """
    cli_up_rate = getattr(args, "up_rate", None)

    values = []
    if batch_up_rate is not None:
        # DataLoader 会把 metadata collate 成 tensor/list/scalar 等不同形式。
        # 这里统一转成 Python list，方便后面检查唯一值。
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
            raise ValueError(f"{split_name} contains mixed up_rate values: {unique_values}")
        batch_value = unique_values[0]
        # 如果用户指定了 --up_rate，把它当作一致性检查，而不是静默覆盖数据集。
        if cli_up_rate is not None and int(cli_up_rate) != batch_value:
            raise ValueError(
                f"{split_name} up_rate mismatch: cli up_rate={int(cli_up_rate)} "
                f"but batch metadata up_rate={batch_value}"
            )
        return batch_value

    if cli_up_rate is None:
        raise ValueError(f"{split_name} is missing up_rate metadata and no --up_rate was provided")
    return int(cli_up_rate)


def setup_experiment_dirs(out_path):
    """为一次实验创建独立的输出目录、checkpoint 目录和日志目录。"""
    experiment_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = Path(out_path) / experiment_id
    ckpt_dir = output_dir / "ckpt"
    log_dir = output_dir / "log"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    return experiment_id, output_dir, ckpt_dir, log_dir


def get_logger(name, log_dir):
    """创建同时输出到终端和日志文件的 logger。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    formatter = logging.Formatter("[%(asctime)s::%(name)s::%(levelname)s] %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_path = Path(log_dir) / "training.log"
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def sample_point_cloud(points, sample_num):
    """沿点维度随机采样点云，用于降低训练 Chamfer Distance 的计算量。

    输入:
        points: [B, N, 3] 或 [B, N, C] 的点云/点属性张量。
        sample_num: 采样点数；<=0 或 >=N 时不采样，直接返回原始点云。

    注意:
        这里每次调用都会重新随机采样，所以训练 CD loss 是一个随机近似。
    """
    sample_num = int(sample_num)
    if sample_num <= 0 or sample_num >= points.shape[1]:
        return points
    indices = torch.randperm(points.shape[1], device=points.device)[:sample_num]
    indices = indices.view(1, -1, 1).expand(points.shape[0], -1, points.shape[-1])
    return torch.gather(points, dim=1, index=indices)


def chamfer_loss(cd_module, pred_points, gt_points, sample_num=0):
    """计算训练用的整体 Chamfer Distance loss。

    这个函数返回一个标量 tensor，会参与反向传播。训练时默认会先从预测点云
    和 GT 点云中各随机采样 ``train_cd_sample_num`` 个点，以节省显存和时间。
    """
    pred_points = sample_point_cloud(pred_points, sample_num)
    gt_points = sample_point_cloud(gt_points, sample_num)
    cd_forward, cd_backward, _, _ = cd_module(pred_points, gt_points)
    return 0.5 * (cd_forward.mean() + cd_backward.mean())


def select_fps_cycle_source(pred_points, input_points, up_rate, source_mode="all"):
    """选择 FPS-cycle 的源点云。

    all:
        在完整上采样点云上做 FPS。这最贴近“生成点云再 FPS 下采样应回到 input”
        这个目标。
    generated:
        只在 child1...childR 上做 FPS。这个模式更强，但会鼓励新增点靠近 input，
        容易和补全稠密表面的目标冲突，因此只保留作消融实验。
    """
    source_mode = str(source_mode).lower()
    if source_mode == "all":
        return pred_points
    if source_mode == "generated":
        batch_size, input_count, _ = input_points.shape
        source_points = pred_points.reshape(batch_size, input_count, int(up_rate), 3)
        return source_points[:, :, 1:, :].reshape(batch_size, input_count * (int(up_rate) - 1), 3)
    raise ValueError(f"Unknown fps_cycle_source={source_mode!r}; expected 'all' or 'generated'")


def compute_fps_anchor_ratio(indices, up_rate, source_mode):
    """统计 FPS 选中的点里有多少是保留的 anchor slot。

    当 source_mode=all 且 preserve_anchor_slot=True 时，slot0 正好是原始 anchor。
    如果这个比例接近 1，说明 FPS-cycle 基本是在验证“下采样能选回输入锚点”；
    如果明显下降，说明生成点开始干扰 FPS 骨架，这个 loss 会产生更实际的约束。
    """
    if str(source_mode).lower() != "all" or int(up_rate) <= 0:
        return None
    return (indices % int(up_rate) == 0).float().mean()


def fps_cycle_consistency_loss(cd_module, pred_points, input_points, up_rate, source_mode="all"):
    """上采样点云经 FPS 降采样后应尽量回到输入点云。

    FPS 的索引选择不可导，所以在 detach 后的坐标上选索引；随后用这些索引从
    pred_points 本体 gather，梯度仍能回到被选中的预测点。
    """
    source_points = select_fps_cycle_source(pred_points, input_points, up_rate, source_mode=source_mode)

    if source_points.shape[1] < input_points.shape[1]:
        return pred_points.new_zeros(()), None

    with torch.no_grad():
        indices = furthest_sampling(source_points.detach().contiguous(), input_points.shape[1])
        anchor_ratio = compute_fps_anchor_ratio(indices, up_rate, source_mode)

    down_points = index_points(source_points, indices)
    loss = chamfer_loss(cd_module, down_points, input_points.detach(), sample_num=0)
    return loss, anchor_ratio


def per_sample_cd(cd_module, pred_points, gt_points):
    """计算每个样本自己的 Chamfer Distance，用于 validation 统计。

    与 ``chamfer_loss`` 不同，这里返回形状为 [B] 的 tensor；这样验证时可以
    按样本累加，比较 PLSC 和 midpoint baseline 的平均 CD。
    """
    cd_forward, cd_backward, _, _ = cd_module(pred_points, gt_points)
    return 0.5 * (cd_forward.mean(dim=1) + cd_backward.mean(dim=1))


def repulsion_loss(points, sample_num=1024, k=5, radius=0.02):
    """可选的点间排斥损失，用于减少生成点局部聚团。

    做法:
        1. 从预测点云中采样一部分点；
        2. 计算采样点之间的两两距离；
        3. 找每个点最近的 k 个邻居；
        4. 如果邻居距离小于 radius，就产生平方惩罚。

    默认 ``repulsion_weight=0``，所以这个损失默认只作为可选项存在，不会影响
    训练。只有观察到点云明显重叠/聚团时才建议小权重开启。
    """
    if k <= 0 or radius <= 0:
        return points.new_zeros(())

    # 为了避免 N 很大时 O(N^2) 距离矩阵过重，只在随机子集上计算排斥项。
    sampled = sample_point_cloud(points, sample_num)
    if sampled.shape[1] <= 1:
        return points.new_zeros(())

    # dist: [B, S, S]，S 是采样点数；torch.cdist 这里计算欧氏距离。
    dist = torch.cdist(sampled, sampled, p=2)

    # 每个点到自己的距离为 0，如果不屏蔽会被当成最近邻，导致错误惩罚。
    eye = torch.eye(sampled.shape[1], device=sampled.device, dtype=torch.bool).unsqueeze(0)
    dist = dist.masked_fill(eye, float("inf"))

    # 对每个点取最近的 k 个其他点；当采样点不足时自动缩小 k。
    k = min(int(k), sampled.shape[1] - 1)
    nearest = torch.topk(dist, k=k, dim=-1, largest=False, sorted=False).values

    # 只有距离小于 radius 的邻居才有惩罚；距离足够远则惩罚为 0。
    return F.relu(float(radius) - nearest).square().mean()


def parse_args():
    """解析训练 Point-anchored Local Support Completion (PLSC) 所需的参数。"""
    parser = argparse.ArgumentParser(
        description="Train Point-anchored Local Support Completion (PLSC)"
    )

    # 基础训练配置和数据路径。
    parser.add_argument("--seed", default=21, type=int, help="seed")
    parser.add_argument(
        "--train_pkl_path",
        default="/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_train.pkl",
        type=str,
        help="path to the training split pkl",
    )
    parser.add_argument(
        "--valid_pkl_path",
        default="/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_valid.pkl",
        type=str,
        help="path to the validation split pkl",
    )
    parser.add_argument("--valid_normalize", default=True, type=str2bool, help="whether to normalize validation samples")
    parser.add_argument("--up_rate", default=None, type=int, help="optional interpolation rate; if omitted, infer from pkl metadata")

    # PLSC 的结构参数。
    parser.add_argument("--max_up_rate", default=8, type=int, help="maximum up_rate supported by the module")
    parser.add_argument("--num_neighbors", default=0, type=int, help="KNN neighbors; <=0 chooses an automatic value")
    parser.add_argument("--hidden_dim", default=128, type=int, help="PLSC hidden dimension")
    parser.add_argument("--residual_scale", default=0.05, type=float, help="maximum local residual scale")
    parser.add_argument(
        "--slot_attention_temperature",
        default=1.0,
        type=float,
        help="softmax temperature for support-slot cross-patch attention",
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

    # 优化、训练轮数、batch 和输出路径。
    parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
    parser.add_argument("--lr_step_size", default=8, type=int, help="number of epochs between LR decays")
    parser.add_argument("--lr_gamma", default=0.5, type=float, help="multiplicative LR decay")
    parser.add_argument("--epochs", default=64, type=int, help="training epochs")
    parser.add_argument("--batch_size", default=16, type=int, help="batch size")
    parser.add_argument("--num_workers", default=4, type=int, help="workers number")
    parser.add_argument("--out_path", default="./output", type=str, help="checkpoint and log output path")
    parser.add_argument("--weight_path", default=None, type=str, help="optional PLSC checkpoint")

    # Loss 相关参数。CD 是主损失；residual 正则限制局部偏移；repulsion 是可选均匀性约束。
    parser.add_argument("--train_cd_sample_num", default=4096, type=int, help="sampled pred/gt points for train CD; <=0 uses all")
    parser.add_argument("--chunk_size", default=1024, type=int, help="ChamferDistance chunk size")
    parser.add_argument("--residual_reg_weight", default=0.1, type=float, help="weight for local residual regularization")
    parser.add_argument("--repulsion_weight", default=0.0, type=float, help="weight for optional repulsion loss")
    parser.add_argument("--repulsion_sample_num", default=1024, type=int, help="sample count for repulsion loss")
    parser.add_argument("--repulsion_k", default=5, type=int, help="nearest neighbors for repulsion loss")
    parser.add_argument("--repulsion_radius", default=0.02, type=float, help="minimum spacing target for repulsion")
    parser.add_argument("--valid_repulsion_weight", default=None, type=float, help="weight for validation checkpoint score; default uses repulsion_weight")
    parser.add_argument("--valid_repulsion_sample_num", default=256, type=int, help="sample count for validation repulsion proxy")
    parser.add_argument("--fps_cycle_weight", default=0.005, type=float, help="weight for FPS downsample cycle consistency loss")
    parser.add_argument(
        "--fps_cycle_source",
        default="all",
        choices=["all", "generated"],
        help="source points used by FPS-cycle; all means FPS(pred_points) should reconstruct input_points",
    )
    parser.add_argument(
        "--fps_cycle_generated_only",
        default=None,
        type=str2bool,
        help=argparse.SUPPRESS,
    )

    # 验证频率和最多验证样本数。max_valid_samples 便于快速调试。
    parser.add_argument("--valid_every", default=1, type=int, help="validation interval in epochs")
    parser.add_argument("--max_valid_samples", default=0, type=int, help="limit validation samples; <=0 uses all")

    args = parser.parse_args()
    return validate_args(args)


def validate_args(args):
    if args.fps_cycle_generated_only is not None:
        args.fps_cycle_source = "generated" if args.fps_cycle_generated_only else "all"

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


def load_plsc_checkpoint(plsc, weight_path, device, logger):
    """可选地加载已有 PLSC 权重，用于继续训练或架构迁移微调。"""
    if not weight_path:
        return
    if not os.path.isfile(weight_path):
        logger.warning("Skip loading weights because file does not exist: %s", weight_path)
        return

    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict):
        # 兼容两类保存格式：
        # 1. 完整训练 checkpoint，里面有 model_state_dict/model；
        # 2. 直接保存的 state_dict。
        state_dict = checkpoint.get("model_state_dict") or checkpoint.get("model") or checkpoint
    else:
        state_dict = checkpoint

    # 不同版本的 PLSC 即使 strict=False，shape 不匹配的
    # tensor 仍然会报错。这里显式过滤，只迁移名字和形状都匹配的参数。
    current_state = plsc.state_dict()
    compatible_state = {}
    skipped_keys = []
    for key, value in state_dict.items():
        if key in current_state and current_state[key].shape == value.shape:
            compatible_state[key] = value
        else:
            skipped_keys.append(key)

    missing_keys, unexpected_keys = plsc.load_state_dict(compatible_state, strict=False)
    logger.info(
        "Loaded %d compatible tensors from PLSC checkpoint: %s",
        len(compatible_state),
        weight_path,
    )
    if skipped_keys:
        logger.warning(
            "Skipped %d incompatible checkpoint tensors, first keys: %s",
            len(skipped_keys),
            ", ".join(skipped_keys[:12]),
        )
    if missing_keys:
        logger.info("Initialized %d tensors from scratch because they were missing/incompatible", len(missing_keys))
    if unexpected_keys:
        logger.info("Ignored %d unexpected tensors from checkpoint", len(unexpected_keys))


def train(args):
    """训练 Point-anchored Local Support Completion (PLSC)。

    训练目标:
        输入稀疏点云 P_in，预测补全后的稠密点云 P_0，
        使 P_0 尽量接近 P_GT。

    与 DFMR 的关系:
        训练好的 best_valid_plsc.pth 会作为冻结的 Stage-I completion network，
        DFMR 在 P_0 上继续执行分布感知流匹配细化。
    """
    # 固定随机种子，记录训练开始时间，并选择 CUDA/CPU。
    set_seed(args.seed)
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 训练集用于反向传播，开启 shuffle；验证集用于稳定评估，不打乱顺序。
    train_dataset = DatasetTrain(args)
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        shuffle=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    valid_dataset = DatasetValid(args)
    valid_loader = torch.utils.data.DataLoader(
        dataset=valid_dataset,
        shuffle=False,
        batch_size=1,
        num_workers=args.num_workers,
    )

    # 每次实验创建独立目录，避免不同实验的 checkpoint/log/TensorBoard 混在一起。
    experiment_id, output_dir, ckpt_dir, log_dir = setup_experiment_dirs(args.out_path)
    writer = SummaryWriter(str(log_dir))
    logger = get_logger("train_plsc", log_dir)
    logger.info("Experiment ID: %s", experiment_id)
    logger.info("Output dir: %s", output_dir)
    logger.info("Using device: %s", device)
    logger.info(args)
    logger.info("Train samples: %d, valid samples: %d", len(train_dataset), len(valid_dataset))

    # PLSC 从 [B, N, 3] 的 sparse input 生成 [B, N * up_rate, 3] 的 P_0。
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

    # 如果传入 --weight_path，则从已有 PLSC checkpoint 继续训练/微调。
    load_plsc_checkpoint(plsc, args.weight_path, device, logger)

    # 记录模型规模和结构，便于之后回看实验时确认配置。
    para_num = sum(p.numel() for p in plsc.parameters())
    logger.info("PLSC parameters: %.4f K", para_num / 1e3)
    logger.info(repr(plsc))

    # Adam 优化 PLSC 的全部可训练参数；StepLR 每隔若干 epoch 衰减学习率。
    optimizer = optim.Adam(plsc.parameters(), lr=args.lr)
    scheduler = build_step_scheduler(optimizer, args)

    # ChamferDistance 是主监督信号。chunk_size 用于控制内部计算分块，降低峰值显存。
    cd_module = ChamferDistance(chunk_size=args.chunk_size).to(device)

    # 按 validation score 保存最优 PLSC。默认 score 等于 PLSC CD；
    # 启用 valid_repulsion_weight 后，会加入轻量 repulsion proxy，避免只选中低 CD 但聚团的模型。
    best_valid_loss = float("inf")
    best_valid_score = float("inf")
    best_valid_path = ckpt_dir / "best_valid_plsc.pth"

    logger.info("========== Begin Training ==========")
    for epoch in range(args.epochs):
        logger.info("********* Epoch %d *********", epoch + 1)
        plsc.train()

        # 这些变量只用于 epoch 级日志统计，不直接参与反向传播。
        epoch_total = 0.0
        epoch_cd = 0.0
        epoch_residual = 0.0
        epoch_repulsion = 0.0
        epoch_fps_cycle = 0.0
        epoch_fps_anchor_ratio = 0.0
        fps_anchor_batches = 0
        batch_count = 0

        for batch in tqdm(train_loader, desc="training", leave=False):
            # p_in: 稀疏输入点云，通常形状 [B, N_in, 3]。
            # p_gt: 目标高分辨率点云，通常形状 [B, N_out, 3]。
            p_in = batch["input_points"].contiguous().float().to(device)
            p_gt = batch["gt_points"].contiguous().float().to(device)

            # 当前 batch 必须使用统一 up_rate，因为模型一次 forward 使用同一个倍率。
            current_up_rate = resolve_batch_up_rate(args, batch["up_rate"], split_name="train batch")

            # return_aux=True 会额外返回 alpha/residual/completion_delta/weights 等。
            # p0 是 PLSC 生成的 dense 点云；aux["residual"] 用于 deformation 残差正则。
            p0, aux = plsc(p_in, current_up_rate, return_aux=True)

            # 主损失：预测点云和 GT 点云之间的 Chamfer Distance。
            # 训练时可以用随机采样近似 CD，减少大点云的计算开销。
            cd = chamfer_loss(cd_module, p0, p_gt, sample_num=args.train_cd_sample_num)

            # residual_reg 惩罚模型预测的 refine residual 太大。
            # PLSC 的 coarse completion 由 completion_scale 控制，这里只正则迭代 deformation 残差。
            residual_reg = aux["residual"].square().mean()

            # repulsion 是可选均匀性约束，默认权重为 0。
            # 只有观察到生成点明显重叠/聚团时才建议小权重开启。
            if float(args.repulsion_weight) > 0.0:
                repel = repulsion_loss(
                    p0,
                    sample_num=args.repulsion_sample_num,
                    k=args.repulsion_k,
                    radius=args.repulsion_radius,
                )
            else:
                repel = p0.new_zeros(())

            # fps_cycle 是弱自监督一致性约束：
            #   完整上采样点云再 FPS 回输入点数后，应尽量回到原始输入点云。
            # 默认 source=all，generated 只作为更强但更冒险的消融模式。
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

            # 总训练目标：
            #   CD 负责贴近 GT；
            #   residual_reg 负责限制自由偏移；
            #   repulsion 负责可选的点间分散；
            #   fps_cycle 负责弱输入一致性约束。
            total_loss = (
                cd
                + float(args.residual_reg_weight) * residual_reg
                + float(args.repulsion_weight) * repel
                + float(args.fps_cycle_weight) * fps_cycle
            )

            # 标准 PyTorch 训练三步：清梯度 -> 反向传播 -> 更新参数。
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            # .item() 只用于日志记录，转成 Python float 后不会再有梯度。
            epoch_total += total_loss.item()
            epoch_cd += cd.item()
            epoch_residual += residual_reg.item()
            epoch_repulsion += repel.item()
            epoch_fps_cycle += fps_cycle.item()
            if fps_anchor_ratio is not None:
                epoch_fps_anchor_ratio += fps_anchor_ratio.item()
                fps_anchor_batches += 1
            batch_count += 1

        if batch_count == 0:
            raise ValueError("Training loader is empty")

        # 当前脚本的 scheduler 在每个 epoch 训练结束后 step。
        scheduler.step()

        # 求 epoch 平均值，写入 TensorBoard 和文本日志。
        avg_total = epoch_total / batch_count
        avg_cd = epoch_cd / batch_count
        avg_residual = epoch_residual / batch_count
        avg_repulsion = epoch_repulsion / batch_count
        avg_fps_cycle = epoch_fps_cycle / batch_count
        avg_fps_anchor_ratio = epoch_fps_anchor_ratio / fps_anchor_batches if fps_anchor_batches > 0 else float("nan")
        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("train/total_loss", avg_total, epoch)
        writer.add_scalar("train/cd_loss", avg_cd, epoch)
        writer.add_scalar("train/residual_reg", avg_residual, epoch)
        writer.add_scalar("train/repulsion_loss", avg_repulsion, epoch)
        writer.add_scalar("train/fps_cycle_loss", avg_fps_cycle, epoch)
        if not math.isnan(avg_fps_anchor_ratio):
            writer.add_scalar("train/fps_anchor_ratio", avg_fps_anchor_ratio, epoch)
        writer.add_scalar("train/lr", current_lr, epoch)

        interval = time.time() - start
        logger.info(
            "epoch: %d/%d, avg total_loss: %.6E, avg cd_loss: %.6E, "
            "avg residual_reg: %.6E, avg repulsion_loss: %.6E, "
            "avg fps_cycle_loss: %.6E, avg fps_anchor_ratio: %.4f, "
            "lr: %.8f, time: %d mins %.1f secs",
            epoch + 1,
            args.epochs,
            avg_total,
            avg_cd,
            avg_residual,
            avg_repulsion,
            avg_fps_cycle,
            avg_fps_anchor_ratio,
            current_lr,
            interval / 60,
            interval % 60,
        )

        # valid_every 控制验证频率；最后一个 epoch 强制验证一次。
        should_validate = (epoch + 1) % int(args.valid_every) == 0 or epoch + 1 == args.epochs
        if not should_validate:
            writer.flush()
            continue

        # 验证时不更新参数，只比较 PLSC 和固定 midpoint baseline。
        plsc.eval()
        plsc_total = 0.0
        midpoint_total = 0.0
        plsc_repulsion_total = 0.0
        midpoint_repulsion_total = 0.0
        valid_count = 0
        use_valid_repulsion = float(args.valid_repulsion_weight) > 0.0
        with torch.no_grad():
            for batch in tqdm(valid_loader, desc="validation", leave=False):
                # max_valid_samples 用于快速调试；<=0 表示用完整验证集。
                if args.max_valid_samples > 0 and valid_count >= args.max_valid_samples:
                    break

                p_in = batch["input_points"].contiguous().float().to(device)
                p_gt = batch["gt_points"].contiguous().float().to(device)

                # DatasetValid 通常会把点云归一化到局部坐标系。
                # sample_radius 用来把预测和 GT 同时缩放回原始尺度，再计算 CD。
                sample_radius = batch["sample_radius"].contiguous().float().to(device).view(-1, 1, 1)
                current_up_rate = resolve_batch_up_rate(args, batch["up_rate"], split_name="valid batch")

                # PLSC 的输出 P_0。
                p0 = plsc(p_in, current_up_rate)

                # 固定 midpoint interpolation 的输出，作为 baseline。
                # 验证时同时记录它，方便判断 learned 版本是否真的优于手工插值。
                midpoint_pts = midpoint_interpolate(current_up_rate, p_in)

                # 在原始尺度上计算每个样本自己的 CD。
                p_gt_scaled = p_gt * sample_radius
                plsc_cd = per_sample_cd(cd_module, p0 * sample_radius, p_gt_scaled)
                midpoint_cd = per_sample_cd(cd_module, midpoint_pts * sample_radius, p_gt_scaled)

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
                    batch_samples = plsc_cd.numel()
                    plsc_repulsion_total += plsc_repulsion.item() * batch_samples
                    midpoint_repulsion_total += midpoint_repulsion.item() * batch_samples

                # per_sample_cd 返回 [B]，这里按样本数累计，最后得到全验证集平均。
                plsc_total += plsc_cd.sum().item()
                midpoint_total += midpoint_cd.sum().item()
                valid_count += plsc_cd.numel()

        if valid_count == 0:
            raise ValueError("Validation loader is empty")

        plsc_avg = plsc_total / valid_count
        midpoint_avg = midpoint_total / valid_count
        plsc_repulsion_avg = plsc_repulsion_total / valid_count if use_valid_repulsion else 0.0
        midpoint_repulsion_avg = midpoint_repulsion_total / valid_count if use_valid_repulsion else 0.0
        valid_score = plsc_avg + float(args.valid_repulsion_weight) * plsc_repulsion_avg
        midpoint_score = midpoint_avg + float(args.valid_repulsion_weight) * midpoint_repulsion_avg

        # plsc_minus_midpoint < 0 表示 PLSC 比 midpoint 更好。
        writer.add_scalar("valid/plsc_cd", plsc_avg, epoch)
        writer.add_scalar("valid/midpoint_cd", midpoint_avg, epoch)
        writer.add_scalar("valid/plsc_minus_midpoint", plsc_avg - midpoint_avg, epoch)
        writer.add_scalar("valid/plsc_score", valid_score, epoch)
        writer.add_scalar("valid/midpoint_score", midpoint_score, epoch)
        if use_valid_repulsion:
            writer.add_scalar("valid/plsc_repulsion", plsc_repulsion_avg, epoch)
            writer.add_scalar("valid/midpoint_repulsion", midpoint_repulsion_avg, epoch)
            logger.info(
                "VALID epoch: %d/%d, PLSC CD: %.5E, midpoint CD: %.5E, delta: %.5E, "
                "PLSC repulsion: %.5E, midpoint repulsion: %.5E, score: %.5E",
                epoch + 1,
                args.epochs,
                plsc_avg,
                midpoint_avg,
                plsc_avg - midpoint_avg,
                plsc_repulsion_avg,
                midpoint_repulsion_avg,
                valid_score,
            )
        else:
            logger.info(
                "VALID epoch: %d/%d, PLSC CD: %.5E, midpoint CD: %.5E, delta: %.5E, score: %.5E",
                epoch + 1,
                args.epochs,
                plsc_avg,
                midpoint_avg,
                plsc_avg - midpoint_avg,
                valid_score,
            )

        if valid_score < best_valid_score:
            # 保存完整训练 checkpoint，而不是只保存 state_dict。
            # 这样之后既可以在 DFMR 训练入口中加载 PLSC，也可以恢复优化器继续训练。
            best_valid_loss = plsc_avg
            best_valid_score = valid_score
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": plsc.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_valid_loss": best_valid_loss,
                    "best_valid_score": best_valid_score,
                    "best_valid_repulsion": plsc_repulsion_avg,
                    "valid_repulsion_weight": float(args.valid_repulsion_weight),
                    "args": vars(args),
                },
                best_valid_path,
            )
            logger.info(
                "Saved best PLSC checkpoint: epoch %d, score %.5E, cd %.5E, repulsion %.5E, path %s",
                epoch + 1,
                best_valid_score,
                best_valid_loss,
                plsc_repulsion_avg,
                best_valid_path,
            )
        writer.flush()


if __name__ == "__main__":
    train(parse_args())

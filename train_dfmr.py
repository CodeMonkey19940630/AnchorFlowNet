import argparse
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import logging
from tqdm import tqdm

from dataset.dataset import DatasetTrain, DatasetValid
from models.chamfer_distance import ChamferDistance
from models.distribution_aware_alignment import DistributionAwareSinkhornAligner
from models.plsc import PLSC
from models.dfmr import DFMRVelocityField

PROJECT_ROOT = Path(__file__).resolve().parent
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
    if val.lower() in ['yes', 'true', 't', 'y']:
        return True
    if val.lower() in ['no', 'false', 'f', 'n']:
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def set_seed(seed):
    """Fix random seeds used by Python, NumPy, and PyTorch."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def build_step_scheduler(optimizer, args):
    """Create the epoch-level learning-rate scheduler with argument checks."""
    step_size = int(args.lr_step_size)
    gamma = float(args.lr_gamma)

    if step_size <= 0:
        raise ValueError(f"lr_step_size should be positive, but got {step_size}")
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"lr_gamma should be in (0, 1], but got {gamma}")

    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)


def resolve_batch_up_rate(args, batch_up_rate, split_name):
    """Resolve the interpolation up-rate for one dataloader batch.

    The dataset can store an up-rate per sample. This helper enforces that all
    samples inside the current batch use the same rate, and optionally checks it
    against ``--up_rate`` when that CLI override is provided.
    """
    cli_up_rate = getattr(args, "up_rate", None)

    values = []
    if batch_up_rate is not None:
        # DataLoader may collate scalar metadata into a tensor, list, tuple, or
        # plain scalar depending on the dataset output. Normalize all forms into
        # a Python list before checking consistency.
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
        # If the user supplied --up_rate, treat it as an assertion rather than
        # silently overriding dataset metadata. A mismatch usually means the
        # wrong split/configuration is being used.
        if cli_up_rate is not None and int(cli_up_rate) != batch_value:
            raise ValueError(
                f"{split_name} up_rate mismatch: cli up_rate={int(cli_up_rate)} but batch metadata up_rate={batch_value}"
            )
        return batch_value

    if cli_up_rate is None:
        raise ValueError(
            f"{split_name} is missing up_rate metadata and no --up_rate was provided"
        )

    return int(cli_up_rate)


def resolve_alignment_lambda(args, epoch):
    """Return the active direction-alignment weight for the current epoch.

    distribution-aware alignment starts with a geometry-only matching stage, then gradually enables the
    direction term. This avoids forcing directional alignment before DFMR
    has seen a stable geometric assignment.
    """
    if args.alignment_warmup_epochs < 0:
        raise ValueError(f"alignment_warmup_epochs must be non-negative, got {args.alignment_warmup_epochs}")
    if args.alignment_ramp_epochs < 0:
        raise ValueError(f"alignment_ramp_epochs must be non-negative, got {args.alignment_ramp_epochs}")

    if epoch < args.alignment_warmup_epochs:
        return 0.0
    if args.alignment_ramp_epochs == 0:
        return float(args.alignment_lambda_dir)

    # Epoch is zero-based, so the first epoch after warmup should already make
    # one ramp step toward the requested lambda.
    ramp_step = epoch - args.alignment_warmup_epochs + 1
    ramp_ratio = min(1.0, ramp_step / float(args.alignment_ramp_epochs))
    return float(args.alignment_lambda_dir) * ramp_ratio


def normalize_dfmr_args(args):
    """Resolve DFMR sampling sizes after the up-rate is known."""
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


def parse_train_args():
    """Collect all training, validation, interpolation, and distribution-aware alignment options."""
    parser = argparse.ArgumentParser(description='Training Arguments')

    # Reproducibility
    parser.add_argument('--seed', default=21, type=int, help='seed')

    # Dataset
    parser.add_argument('--train_pkl_path', required=True, type=str, help='path to the training split pkl')
    parser.add_argument('--valid_pkl_path', required=True, type=str, help='path to the validation split pkl')
    parser.add_argument('--valid_normalize', default=True, type=str2bool, help='whether to normalize validation samples')
    parser.add_argument('--up_rate', default=None, type=int, help='optional interpolation rate; if omitted, infer from pkl batch metadata')

    # Optimization
    parser.add_argument('--lr', default=1e-4, type=float, help='learning rate')
    parser.add_argument('--lr_step_size', default=5, type=int, help='number of epochs between step lr decays')
    parser.add_argument('--lr_gamma', default=0.5, type=float, help='multiplicative factor for each step lr decay')
    parser.add_argument('--epochs', default=500, type=int, help='training epochs')
    parser.add_argument('--batch_size', default=32, type=int, help='batch size')
    parser.add_argument('--num_workers', default=4, type=int, help='workers number')

    # Checkpoints and output
    parser.add_argument('--out_path', default='./output', type=str, help='the checkpoint and log save path')
    parser.add_argument('--weight_path', default=None, type=str, help='path to a pretrained weight file')

    # Point-anchored Local Support Completion (PLSC)
    parser.add_argument(
        '--plsc_weight_path',
        default=DEFAULT_PLSC_WEIGHT_PATH,
        type=str,
        help='path to a pretrained PLSC checkpoint',
    )
    parser.add_argument('--plsc_max_up_rate', default=8, type=int, help='max up-rate used by the PLSC')
    parser.add_argument('--plsc_num_neighbors', default=16, type=int, help='KNN size used by the PLSC')
    parser.add_argument('--plsc_hidden_dim', default=128, type=int, help='hidden dimension used by the PLSC')
    parser.add_argument('--plsc_residual_scale', default=0.05, type=float, help='residual scale used by the PLSC')
    parser.add_argument('--plsc_slot_attention_temperature', default=1.0, type=float, help='neighbor softmax temperature used by the PLSC')
    parser.add_argument('--plsc_transformer_depth', default=3, type=int, help='number of PLSC transformer context blocks')
    parser.add_argument('--plsc_num_heads', default=4, type=int, help='number of PLSC transformer attention heads')
    parser.add_argument('--plsc_context_mask_ratio', default=0.20, type=float, help='training-time PLSC patch token mask ratio')
    parser.add_argument('--plsc_completion_scale', default=0.35, type=float, help='PLSC coarse completion scale')
    parser.add_argument('--plsc_preserve_anchor_slot', default=True, type=str2bool, help='force support slot 0 to preserve its input anchor')
    parser.add_argument('--plsc_dropout', default=0.0, type=float, help='dropout used in PLSC transformer context blocks')

    # DFMRVelocityField refinement backbone
    parser.add_argument('--dfmr_sa1_npoint', default=0, type=int, help='DFMRVelocityField SA1 sampled points; <=0 auto-selects by up_rate')
    parser.add_argument('--dfmr_sa2_npoint', default=256, type=int, help='DFMRVelocityField SA2 sampled points')
    parser.add_argument('--dfmr_sa3_npoint', default=64, type=int, help='DFMRVelocityField SA3 sampled points')
    parser.add_argument('--dfmr_sa4_npoint', default=16, type=int, help='DFMRVelocityField SA4 sampled points')

    # Validation and refinement losses
    parser.add_argument('--valid_steps', default=5, type=int, help='number of iterative refinement steps during validation')
    parser.add_argument('--valid_every', default=1, type=int, help='run validation every N epochs; final epoch is always validated')
    parser.add_argument('--max_valid_samples', default=0, type=int, help='maximum validation samples per validation pass; <=0 uses all')
    parser.add_argument('--max_train_batches', default=0, type=int, help='maximum training batches per epoch; <=0 uses all')
    parser.add_argument(
        '--min_refine_improvement',
        default=0.0,
        type=float,
        help='minimum p0_cd - p_out_cd improvement required to save best_improved.pth',
    )
    parser.add_argument('--cd_loss_weight', default=0.0, type=float, help='weight for one-step endpoint Chamfer loss')
    parser.add_argument('--cd_loss_sample_num', default=0, type=int, help='points sampled from pred/gt for train CD loss; <=0 means all points')
    parser.add_argument(
        '--refine_objective',
        default='flow_cd',
        choices=['flow_cd', 'unrolled_cd'],
        help='training objective: original flow-matching plus endpoint CD, or conservative unrolled CD refinement',
    )
    parser.add_argument('--flow_loss_weight', default=1.0, type=float, help='weight for distribution-aware alignment flow-matching loss; set 0 for CD-only refinement')
    parser.add_argument('--train_unroll_steps', default=5, type=int, help='number of refinement steps used by --refine_objective unrolled_cd')
    parser.add_argument('--train_unroll_clamp', default=True, type=str2bool, help='clamp unrolled training predictions to [-1, 1], matching validation')
    parser.add_argument('--identity_loss_weight', default=0.0, type=float, help='weight for conservative displacement loss ||refined - init||^2')
    parser.add_argument('--no_worse_loss_weight', default=0.0, type=float, help='weight for relu(CD(refined,gt)-CD(init,gt)) conservative hinge')

    # Distribution-aware assignment
    parser.add_argument('--alignment_lambda_dir', default=0.005, type=float, help='direction-alignment weight for distribution-aware assignment')
    parser.add_argument('--alignment_distance_weight', default=1.0, type=float, help='geometric distance weight for distribution-aware assignment')
    parser.add_argument('--alignment_distance_metric', default='chamfer', choices=['chamfer', 'sinkhorn'], help='distribution distance used to build assignment gradient')
    parser.add_argument('--alignment_chamfer_squared', default=True, type=str2bool, help='use squared distances in Chamfer distribution distance')
    parser.add_argument('--alignment_sinkhorn_blur', default=0.05, type=float, help='Sinkhorn blur when --alignment_distance_metric sinkhorn')
    parser.add_argument('--alignment_sinkhorn_p', default=2, type=int, help='Sinkhorn p when --alignment_distance_metric sinkhorn')
    parser.add_argument('--alignment_normalize_distance', default=False, type=str2bool, help='normalize geometric cost before adding direction term')
    parser.add_argument('--alignment_match_batch_size', default=1, type=int, help='batch chunk size for GPU Sinkhorn matching')
    parser.add_argument('--alignment_sinkhorn_temperature', default=0.05, type=float, help='temperature for the GPU Sinkhorn transport solver')
    parser.add_argument('--alignment_sinkhorn_iterations', default=30, type=int, help='normalization iterations for the GPU Sinkhorn transport solver')
    parser.add_argument('--alignment_mode', default='hard', choices=['hard', 'soft'], help='hard uses argmax transport targets; soft uses transport-weighted targets')
    parser.add_argument('--alignment_warmup_epochs', default=1, type=int, help='epochs that use geometry-only Sinkhorn matching before enabling the direction term')
    parser.add_argument('--alignment_ramp_epochs', default=4, type=int, help='epochs used to linearly ramp distribution-aware alignment lambda to --alignment_lambda_dir')

    args = parser.parse_args()
    return normalize_dfmr_args(args)


def setup_experiment_dirs(out_path: str | Path):
    """Create a timestamped experiment directory with checkpoint/log folders."""
    experiment_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = Path(out_path) / experiment_id
    ckpt_dir = output_dir / 'ckpt'
    log_dir = output_dir / 'log'

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    return experiment_id, output_dir, ckpt_dir, log_dir


def get_logger(name: str, log_dir: str | Path):
    """Create a logger that writes both to the console and an experiment file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    formatter = logging.Formatter('[%(asctime)s::%(name)s::%(levelname)s] %(message)s')
    # output to console
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.DEBUG)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    # output to log file
    log_path = Path(log_dir) / 'training.log'
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def load_plsc_checkpoint(plsc, weight_path, device, logger):
    """Load the pretrained PLSC checkpoint.

    train_dfmr treats the plsc as a fixed initializer, so its
    checkpoint is mandatory. The checkpoint can either be a raw state dict or a
    training checkpoint containing one under common keys.
    """
    if not weight_path:
        raise ValueError('--plsc_weight_path is required for train_dfmr.py')
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f'PLSC checkpoint does not exist: {weight_path}')

    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict):
        # Support both full training checkpoints and direct state-dict files.
        state_dict = checkpoint.get('model_state_dict') or checkpoint.get('model') or checkpoint
        ckpt_epoch = checkpoint.get('epoch')
        best_valid_loss = checkpoint.get('best_valid_loss')
    else:
        state_dict = checkpoint
        ckpt_epoch = None
        best_valid_loss = None

    plsc.load_state_dict(state_dict, strict=True)
    logger.info('Loaded PLSC from %s', weight_path)
    if ckpt_epoch is not None or best_valid_loss is not None:
        logger.info('PLSC checkpoint metadata: epoch=%s, best_valid_loss=%s', ckpt_epoch, best_valid_loss)


def build_plsc(args, device, logger):
    """Build, load, and freeze the PLSC completion network.

    The plsc upsamples sparse input points into an initial dense point
    cloud. The AnchorFlowNet DFMR velocity field is then trained to refine this initial
    prediction, so gradients should not update the plsc in this script.
    """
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
        # Keep the initializer fixed; only DFMR velocity field parameters are optimized
        # below.
        param.requires_grad_(False)

    para_num = sum(p.numel() for p in plsc.parameters())
    logger.info("=== The number of parameters in PLSC: %.4f K === ", float(para_num / 1e3))
    logger.info(repr(plsc))
    return plsc


@torch.no_grad()
def run_plsc(plsc, input_pts, up_rate):
    """Run the frozen plsc without storing autograd history."""
    return plsc(input_pts, up_rate)


def sample_point_cloud(points, sample_num):
    """Randomly subsample a point cloud along the point dimension.

    Args:
        points: Tensor shaped [B, N, C], normally [batch, points, xyz].
        sample_num: Number of points to keep. Non-positive values mean "use all".

    This is used only for the optional training Chamfer loss so that endpoint CD
    can be made cheaper when N is large.
    """
    num_points = points.shape[1]
    if sample_num is None or sample_num <= 0 or sample_num >= num_points:
        return points
    indices = torch.randperm(num_points, device=points.device)[:sample_num]
    return points[:, indices, :]


def sample_point_cloud_pair_for_cd(pred_points, p0_points, gt_points, sample_num):
    """Subsample prediction/init with shared indices and GT separately for CD losses."""
    num_pred_points = pred_points.shape[1]
    num_gt_points = gt_points.shape[1]

    if sample_num is None or sample_num <= 0:
        return pred_points, p0_points, gt_points

    if sample_num < num_pred_points:
        pred_indices = torch.randperm(num_pred_points, device=pred_points.device)[:sample_num]
        pred_points = pred_points[:, pred_indices, :]
        p0_points = p0_points[:, pred_indices, :]

    if sample_num < num_gt_points:
        gt_indices = torch.randperm(num_gt_points, device=gt_points.device)[:sample_num]
        gt_points = gt_points[:, gt_indices, :]

    return pred_points, p0_points, gt_points


def chamfer_cd_loss(cd_module, pred_pts, gt_pts):
    """Differentiable scalar Chamfer Distance used by training objectives."""
    cd_forward, cd_backward, _, _ = cd_module(pred_pts, gt_pts)
    return ((cd_forward + cd_backward) / 2.0).mean()


def chamfer_cd_value(cd_module, pred_pts, gt_pts):
    """Compute a scalar Chamfer Distance value for logging/validation.

    The returned Python float is detached via ``.item()``, so this helper is for
    metrics only, not for backpropagation.
    """
    cd_forward, cd_backward, _, _ = cd_module(pred_pts, gt_pts)
    return ((cd_forward + cd_backward) / 2.0).mean().item()


def integrate_dfmr(dfmr, p0, steps, clamp_refined=False):
    """Run the same Euler-style refinement used during validation/evaluation."""
    steps = int(steps)
    if steps <= 0:
        raise ValueError(f"refinement steps should be positive, but got {steps}")

    p_out = p0
    batch_size = p_out.shape[0]
    for step_idx in range(steps):
        alpha = step_idx / steps * torch.ones(batch_size, device=p_out.device)
        predicted_velocity = dfmr(p_out, alpha)
        p_out = p_out + (1.0 / steps) * predicted_velocity

    if clamp_refined:
        p_out = p_out.clamp(-1, 1)
    return p_out


def train(args):
    """Train AnchorFlowNet to refine PLSC-completed point clouds toward ground truth.

    High-level flow:
    1. A frozen PLSC creates an initial dense point cloud.
    2. distribution-aware alignment/Sinkhorn matches each initial point to a target point distribution.
    3. The AnchorFlowNet DFMR velocity field learns a time-conditioned velocity field
       from intermediate points.
    4. Validation integrates that velocity field for several refinement steps.
    """
    # Make runs easier to compare. Note that exact reproducibility can still
    # depend on CUDA kernels, DataLoader workers, and external custom ops.
    set_seed(args.seed)
    start = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if int(args.valid_every) <= 0:
        raise ValueError(f"valid_every should be positive, but got {args.valid_every}")
    if args.flow_loss_weight < 0:
        raise ValueError(f"flow_loss_weight should be non-negative, but got {args.flow_loss_weight}")
    if args.cd_loss_weight < 0:
        raise ValueError(f"cd_loss_weight should be non-negative, but got {args.cd_loss_weight}")
    if args.identity_loss_weight < 0:
        raise ValueError(f"identity_loss_weight should be non-negative, but got {args.identity_loss_weight}")
    if args.no_worse_loss_weight < 0:
        raise ValueError(f"no_worse_loss_weight should be non-negative, but got {args.no_worse_loss_weight}")
    if int(args.train_unroll_steps) <= 0:
        raise ValueError(f"train_unroll_steps should be positive, but got {args.train_unroll_steps}")
    active_loss_weight = (
        float(args.flow_loss_weight)
        + float(args.cd_loss_weight)
        + float(args.identity_loss_weight)
        + float(args.no_worse_loss_weight)
    )
    if active_loss_weight <= 0:
        raise ValueError("At least one refinement loss weight must be positive")

    # Training batches are shuffled because gradients are taken from these
    # samples. Validation is deterministic and uses batch_size=1 so each object
    # contributes one CD value to the final average.
    train_dataset = DatasetTrain(args)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, shuffle=True, batch_size=args.batch_size, num_workers=args.num_workers)
    valid_dataset = DatasetValid(args)
    valid_loader = torch.utils.data.DataLoader(dataset=valid_dataset, shuffle=False, batch_size=1, num_workers=args.num_workers)

    # Each run writes to a unique timestamped directory. This keeps checkpoints,
    # text logs, and TensorBoard events from different experiments separated.
    experiment_id, output_dir, ckpt_dir, log_dir = setup_experiment_dirs(args.out_path)
    writer = SummaryWriter(str(log_dir))
    logger = get_logger('train_dfmr', log_dir)
    logger.info('Experiment ID: %s' % experiment_id)

    # The trainable dfmr in AnchorFlowNet uses the historical DFMRVelocityField backbone.
    # It predicts point-wise velocity vectors conditioned on a continuous time value.
    logger.info('========== Build DFMR ==========')
    logger.info('Using device: %s', device)
    dfmr = DFMRVelocityField(
        sa1_npoint=args.dfmr_sa1_npoint,
        sa2_npoint=args.dfmr_sa2_npoint,
        sa3_npoint=args.dfmr_sa3_npoint,
        sa4_npoint=args.dfmr_sa4_npoint,
    ).to(device)
    if args.weight_path:
        if os.path.isfile(args.weight_path):
            # strict=False allows loading compatible pretrained weights even if
            # the current DFMR definition has minor extra/missing keys.
            dfmr.load_state_dict(torch.load(args.weight_path, map_location=device), strict=False)
            logger.info('Loaded weights from %s', args.weight_path)
        else:
            logger.warning('Skip loading weights because file does not exist: %s', args.weight_path)

    # The plsc is a fixed initializer. It maps sparse input points to
    # dense completed points, after which the AnchorFlowNet dfmr learns the refinement field.
    plsc = build_plsc(args, device, logger)

    # Log DFMR size and configuration so a checkpoint can be traced back to the
    # exact architecture and command-line settings used for the run.
    para_num = sum([p.numel() for p in dfmr.parameters()])
    logger.info("=== The number of parameters in DFMR: {:.4f} K === ".format(float(para_num / 1e3)))
    logger.info(
        "DFMRVelocityField SA npoints: sa1=%d, sa2=%d, sa3=%d, sa4=%d",
        args.dfmr_sa1_npoint,
        args.dfmr_sa2_npoint,
        args.dfmr_sa3_npoint,
        args.dfmr_sa4_npoint,
    )
    logger.info(args)
    logger.info(repr(dfmr))

    # Only DFMR velocity field parameters are passed to Adam. Interpolator
    # parameters have requires_grad=False and are intentionally excluded from
    # optimization.
    optimizer = optim.Adam(dfmr.parameters(), lr=args.lr)
    scheduler = build_step_scheduler(optimizer, args)
    logger.info(
        'Using LR scheduler: StepLR decay every %d epochs with gamma %.4f',
        args.lr_step_size,
        args.lr_gamma,
    )
    logger.info(
        'Using one-step endpoint CD loss: weight=%.6f, train_sample_num=%d',
        args.cd_loss_weight,
        args.cd_loss_sample_num,
    )
    logger.info(
        'Using refinement objective: %s, flow_loss_weight=%.6f, train_unroll_steps=%d, '
        'train_unroll_clamp=%s, identity_loss_weight=%.6f, no_worse_loss_weight=%.6f',
        args.refine_objective,
        args.flow_loss_weight,
        args.train_unroll_steps,
        args.train_unroll_clamp,
        args.identity_loss_weight,
        args.no_worse_loss_weight,
    )
    logger.info(
        'Debug/data limits: max_train_batches=%d, valid_every=%d, max_valid_samples=%d',
        args.max_train_batches,
        args.valid_every,
        args.max_valid_samples,
    )
    cd_module = ChamferDistance()

    # distribution-aware alignment builds the point correspondence used by the flow-matching target.
    # Since point clouds are unordered, this assignment decides which target
    # location each current point should move toward.
    aligner = DistributionAwareSinkhornAligner(
        lambda_dir=args.alignment_lambda_dir,
        distance_weight=args.alignment_distance_weight,
        distance_metric=args.alignment_distance_metric,
        chamfer_squared=args.alignment_chamfer_squared,
        sinkhorn_blur=args.alignment_sinkhorn_blur,
        sinkhorn_p=args.alignment_sinkhorn_p,
        normalize_distance=args.alignment_normalize_distance,
        match_batch_size=args.alignment_match_batch_size,
        sinkhorn_temperature=args.alignment_sinkhorn_temperature,
        sinkhorn_iterations=args.alignment_sinkhorn_iterations,
        alignment_mode=args.alignment_mode,
    )
    logger.info(
        'Using GPU Sinkhorn distribution-aware assignment: metric=%s, lambda_dir=%.4f, '
        'distance_weight=%.4f, normalize_distance=%s, match_batch_size=%d, '
        'sinkhorn_temperature=%.4f, sinkhorn_iterations=%d, alignment_mode=%s, '
        'warmup_epochs=%d, ramp_epochs=%d',
        args.alignment_distance_metric,
        args.alignment_lambda_dir,
        args.alignment_distance_weight,
        args.alignment_normalize_distance,
        args.alignment_match_batch_size,
        args.alignment_sinkhorn_temperature,
        args.alignment_sinkhorn_iterations,
        args.alignment_mode,
        args.alignment_warmup_epochs,
        args.alignment_ramp_epochs,
    )

    # train
    logger.info('========== Begin Training ==========')
    best_valid_loss = float('inf')
    best_improved_loss = float('inf')
    best_valid_path = ckpt_dir / 'best_valid_dfmr.pth'
    best_improved_path = ckpt_dir / 'best_improved.pth'
    for epoch in range(args.epochs):
        logger.info('********* Epoch %d *********' % (epoch + 1))

        # Start with geometry-only assignment, then ramp in the direction term.
        # This makes early matches less brittle while the DFMR estimate is still poor.
        active_alignment_lambda = resolve_alignment_lambda(args, epoch)
        logger.info('Active distribution-aware alignment lambda for epoch %d: %.6f', epoch + 1, active_alignment_lambda)

        # Accumulate scalar values for epoch-level TensorBoard/log reporting.
        # These are logging numbers; autograd uses the tensors inside the batch.
        epoch_flow_loss = 0.0
        epoch_cd_loss = 0.0
        epoch_identity_loss = 0.0
        epoch_no_worse_loss = 0.0
        epoch_total_loss = 0.0
        epoch_alignment_geometric = 0.0
        epoch_direction_alignment = 0.0
        epoch_alignment_batches = 0
        aligner.lambda_dir = active_alignment_lambda
        dfmr.train()
        plsc.eval()
        train_batch_count = 0
        # for i, (input_pts, gt_pts, radius, input_random) in enumerate(train_loader):
        for i, batch in enumerate(tqdm(train_loader, desc="training", leave=False)):
            if args.max_train_batches > 0 and i >= args.max_train_batches:
                break

            # Expected shapes are generally:
            # input_pts: [B, N_in, 3], sparse/low-resolution input.
            # gt_pts:    [B, N_out, 3], dense ground-truth target.
            input_pts = batch["input_points"].contiguous().float().to(device)
            gt_pts = batch["gt_points"].contiguous().float().to(device)
            up_rate = batch["up_rate"]

            # A batch must use one common up-rate because the plsc is
            # called once for the whole batch.
            current_up_rate = resolve_batch_up_rate(args, up_rate, split_name="train batch")

            # Produce the dense initializer x_0. This call is no_grad, so the
            # training graph starts from p0/perturbed_p0 into the dfmr.
            p0 = run_plsc(plsc, input_pts, current_up_rate)

            zero_loss = p0.sum() * 0.0
            flow_loss = zero_loss
            cd_loss = zero_loss
            identity_loss = zero_loss
            no_worse_loss = zero_loss
            alignment_result = None

            use_flow_supervision = args.refine_objective == 'flow_cd' or args.flow_loss_weight > 0
            if use_flow_supervision:
                # Sample a continuous training time t in [0, 1]. The cosine warp
                # biases samples toward larger t compared with a raw uniform sample.
                t = torch.rand(size=(gt_pts.shape[0],), device=device)
                t = 1 - torch.cos(t * math.pi / 2)
                alpha = t[:, None, None]

                # Add small noise to make the learned velocity field robust around
                # the plsc output instead of only on a perfectly clean path.
                perturbed_p0 = p0 + 0.01 * torch.randn_like(p0)

                # Match noisy initializer points to GT points. The result provides
                # the pseudo target flow used by the DFMR objective.
                alignment_result = aligner(perturbed_p0, gt_pts)
                p1 = alignment_result.aligned_target_points
                points_at_t = alpha * p1 + (1 - alpha) * perturbed_p0

                target_velocity = alignment_result.target_velocity
                predicted_velocity = dfmr(points_at_t, t)
                flow_loss = torch.sum((predicted_velocity - target_velocity) ** 2)

            if args.refine_objective == 'flow_cd':
                if args.cd_loss_weight > 0:
                    p_out = points_at_t + (1 - alpha) * predicted_velocity
                    p_out_for_cd = sample_point_cloud(p_out, args.cd_loss_sample_num)
                    gt_pts_for_cd = sample_point_cloud(gt_pts, args.cd_loss_sample_num)
                    cd_loss = chamfer_cd_loss(cd_module, p_out_for_cd, gt_pts_for_cd)
            elif args.refine_objective == 'unrolled_cd':
                p_out = integrate_dfmr(
                    dfmr,
                    p0,
                    steps=args.train_unroll_steps,
                    clamp_refined=args.train_unroll_clamp,
                )
                if args.cd_loss_weight > 0 or args.no_worse_loss_weight > 0:
                    p_out_for_cd, p0_for_cd, gt_pts_for_cd = sample_point_cloud_pair_for_cd(
                        p_out,
                        p0,
                        gt_pts,
                        args.cd_loss_sample_num,
                    )
                    cd_loss = chamfer_cd_loss(cd_module, p_out_for_cd, gt_pts_for_cd)
                    if args.no_worse_loss_weight > 0:
                        with torch.no_grad():
                            p0_cd_loss = chamfer_cd_loss(cd_module, p0_for_cd, gt_pts_for_cd)
                        no_worse_loss = torch.relu(cd_loss - p0_cd_loss)
                if args.identity_loss_weight > 0:
                    identity_loss = torch.mean((p_out - p0) ** 2)
            else:
                raise ValueError(f"Unsupported refine_objective: {args.refine_objective}")

            total_loss = (
                args.flow_loss_weight * flow_loss
                + args.cd_loss_weight * cd_loss
                + args.identity_loss_weight * identity_loss
                + args.no_worse_loss_weight * no_worse_loss
            )

            # Convert tensors to Python floats only for logging. These values no
            # longer participate in gradient computation.
            flow_loss_value = flow_loss.item()
            cd_loss_value = cd_loss.item()
            identity_loss_value = identity_loss.item()
            no_worse_loss_value = no_worse_loss.item()
            total_loss_value = total_loss.item()
            epoch_flow_loss += flow_loss_value
            epoch_cd_loss += cd_loss_value
            epoch_identity_loss += identity_loss_value
            epoch_no_worse_loss += no_worse_loss_value
            epoch_total_loss += total_loss_value
            if alignment_result is not None:
                epoch_alignment_geometric += alignment_result.geometric_cost.mean().item()
                epoch_direction_alignment += alignment_result.directional_consistency.mean().item()
                epoch_alignment_batches += 1

            # Backpropagate through the dfmr and the optional endpoint CD loss.
            # The frozen plsc remains outside the graph.
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
            train_batch_count += 1

        # Write one aggregate training point per epoch, keeping TensorBoard less
        # noisy than per-iteration logging.
        if train_batch_count == 0:
            raise ValueError("Training epoch completed zero batches")

        avg_epoch_flow_loss = epoch_flow_loss / train_batch_count
        avg_epoch_cd_loss = epoch_cd_loss / train_batch_count
        avg_epoch_identity_loss = epoch_identity_loss / train_batch_count
        avg_epoch_no_worse_loss = epoch_no_worse_loss / train_batch_count
        avg_epoch_total_loss = epoch_total_loss / train_batch_count
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('train/epoch_flow_loss', avg_epoch_flow_loss, epoch)
        writer.add_scalar('train/epoch_cd_loss', avg_epoch_cd_loss, epoch)
        writer.add_scalar('train/epoch_identity_loss', avg_epoch_identity_loss, epoch)
        writer.add_scalar('train/epoch_no_worse_loss', avg_epoch_no_worse_loss, epoch)
        writer.add_scalar('train/epoch_total_loss', avg_epoch_total_loss, epoch)
        writer.add_scalar('train/lr', current_lr, epoch)
        writer.add_scalar('train/alignment_lambda', active_alignment_lambda, epoch)
        if epoch_alignment_batches > 0:
            avg_alignment_geometric = epoch_alignment_geometric / epoch_alignment_batches
            avg_direction_alignment = epoch_direction_alignment / epoch_alignment_batches
            writer.add_scalar('train/alignment_geometric_cost', avg_alignment_geometric, epoch)
            writer.add_scalar('train/alignment_direction_alignment', avg_direction_alignment, epoch)
            logger.info(
                "distribution-aware alignment stats: lambda %.6f, avg matched geom %.6E, avg alignment %.6f",
                active_alignment_lambda,
                avg_alignment_geometric,
                avg_direction_alignment,
            )
        interval = time.time() - start
        logger.info(
            "epoch: %d/%d, avg total_loss: %f, avg flow_loss: %f, avg cd_loss: %.6E, "
            "avg identity_loss: %.6E, avg no_worse_loss: %.6E, lr: %.8f, time: %d mins %.1f secs",
            epoch + 1,
            args.epochs,
            avg_epoch_total_loss,
            avg_epoch_flow_loss,
            avg_epoch_cd_loss,
            avg_epoch_identity_loss,
            avg_epoch_no_worse_loss,
            current_lr,
            interval / 60,
            interval % 60,
        )
        writer.flush()

        should_validate = (epoch + 1) % int(args.valid_every) == 0 or epoch + 1 == args.epochs
        if not should_validate:
            scheduler.step()
            continue

        # Validation runs DFMR in the same style as inference: start from
        # the frozen plsc output, then integrate the predicted velocity from
        # the dfmr through several small refinement steps.
        dfmr.eval()
        plsc.eval()
        total_p0_loss = 0.0
        total_valid_loss = 0.0
        valid_sample_count = 0
        steps = int(args.valid_steps)
        if steps <= 0:
            raise ValueError(f"valid_steps should be positive, but got {steps}")

        with torch.no_grad():
            for batch in tqdm(valid_loader, desc="validation", leave=False):
                if args.max_valid_samples > 0 and valid_sample_count >= args.max_valid_samples:
                    break

                input_pts = batch["input_points"].contiguous().float().to(device)
                gt_pts = batch["gt_points"].contiguous().float().to(device)

                # Validation samples are normalized. Multiplying by radius
                # brings CD back to the original object scale up to translation.
                sample_radius = batch["sample_radius"].contiguous().float().to(device).view(-1, 1, 1)
                current_up_rate = resolve_batch_up_rate(args, batch["up_rate"], split_name="valid batch")

                p0 = plsc(input_pts, current_up_rate)
                p_out = p0.clone()
                batch_size = p_out.shape[0]

                for step_idx in range(steps):
                    # Euler-style integration over t in [0, 1). Each step asks
                    # the dfmr for the current velocity and advances by dt=1/steps.
                    alpha = step_idx / steps * torch.ones(batch_size, device=device)
                    predicted_velocity = dfmr(p_out, alpha)
                    p_out = p_out + (1 / steps) * predicted_velocity

                # Keep predictions inside the normalized coordinate range before
                # scaling back for Chamfer evaluation.
                p_out = p_out.clamp(-1, 1)

                # Chamfer uses squared distances; scaling both clouds by radius is
                # equivalent to the official inverse-normalized CD up to translation.
                p0_for_cd = p0 * sample_radius
                p_out_for_cd = p_out * sample_radius
                gt_pts_for_cd = gt_pts * sample_radius
                p0_cd = chamfer_cd_value(cd_module, p0_for_cd, gt_pts_for_cd)
                p_out_cd = chamfer_cd_value(cd_module, p_out_for_cd, gt_pts_for_cd)
                total_p0_loss += p0_cd
                total_valid_loss += p_out_cd
                valid_sample_count += 1

        if valid_sample_count == 0:
            raise ValueError("Validation loader is empty")

        p0_loss = total_p0_loss / valid_sample_count
        valid_loss = total_valid_loss / valid_sample_count
        refine_improvement = p0_loss - valid_loss

        # p0_loss measures the frozen plsc alone; valid_loss measures
        # the plsc plus AnchorFlowNet refinement. A negative delta is improvement.
        writer.add_scalar('valid/p0_loss', p0_loss, epoch)
        writer.add_scalar('valid/loss', valid_loss, epoch)
        writer.add_scalar('valid/improvement', refine_improvement, epoch)
        logger.info(
            "VALID epoch: %d/%d, P0 loss: %.5E, Pout loss: %.5E, delta: %.5E, improvement: %.5E",
            epoch + 1,
            args.epochs,
            p0_loss,
            valid_loss,
            valid_loss - p0_loss,
            refine_improvement,
        )
        if valid_loss < best_valid_loss:
            # Keep only the best AnchorFlowNet refinement weights according to Pout
            # validation CD.
            best_valid_loss = valid_loss
            torch.save(dfmr.state_dict(), best_valid_path)
            logger.info("Saved best valid checkpoint: epoch %d, loss %.5E, path %s", epoch + 1, best_valid_loss, best_valid_path)
        if refine_improvement > args.min_refine_improvement and valid_loss < best_improved_loss:
            # This checkpoint is only written when refinement beats the frozen
            # plsc by the requested margin. It is useful when swapping in
            # a stronger initializer and checking whether AnchorFlowNet still helps.
            best_improved_loss = valid_loss
            torch.save(dfmr.state_dict(), best_improved_path)
            logger.info(
                "Saved best improved checkpoint: epoch %d, refined loss %.5E, improvement %.5E, path %s",
                epoch + 1,
                best_improved_loss,
                refine_improvement,
                best_improved_path,
            )

        # StepLR is advanced once per epoch after validation/logging.
        scheduler.step()

if __name__ == "__main__":
    train_args = parse_train_args()
    train(train_args)

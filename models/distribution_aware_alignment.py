from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class DistributionAwareAlignmentResult:
    """Outputs of distribution-aware Sinkhorn alignment.

    Symbol convention:
        source_points: P = {p_i}_{i=1}^N, shape [B, N, C].
        target_points: Q = {q_j}_{j=1}^M, shape [B, M, C].
        hard_assignment: sigma, where hard_assignment[b, i] is sigma_b(i).
        aligned_target_points: q_{sigma(i)}, shape [B, N, C].
        target_velocity: u_i = q_{sigma(i)} - p_i, shape [B, N, C].
        distribution_gradient: g_i = d D(P, Q) / d p_i, shape [B, N, C].
        distribution_distance: D(P, Q), shape [B].
        directional_consistency: cosine between q_{sigma(i)} - p_i and -g_i at
            the matched pairs (plan-weighted average in soft mode), shape [B, N].
        geometric_cost: ||p_i - q_{sigma(i)}||^2 at the matched pairs
            (plan-weighted average in soft mode), shape [B, N].
        cost_matrix: optional full cost matrix, shape [B, N, M].
        transport_plan: optional soft OT plan, shape [B, N, M].
    """

    hard_assignment: torch.Tensor
    aligned_target_points: torch.Tensor
    target_velocity: torch.Tensor
    distribution_gradient: torch.Tensor
    distribution_distance: torch.Tensor
    directional_consistency: torch.Tensor
    geometric_cost: torch.Tensor
    cost_matrix: Optional[torch.Tensor] = None
    transport_plan: Optional[torch.Tensor] = None


def validate_point_cloud_pair(source_points: torch.Tensor, target_points: torch.Tensor) -> None:
    """Check that both clouds are floating point tensors shaped [B, N, C] and [B, M, C]."""

    if source_points.ndim != 3 or target_points.ndim != 3:
        raise ValueError(
            "source_points and target_points must be 3D tensors shaped "
            f"[B, N, C] and [B, M, C], got {tuple(source_points.shape)} "
            f"and {tuple(target_points.shape)}"
        )
    if source_points.shape[0] != target_points.shape[0]:
        raise ValueError(
            "Batch size mismatch: "
            f"{source_points.shape[0]} vs {target_points.shape[0]}"
        )
    if source_points.shape[-1] != target_points.shape[-1]:
        raise ValueError(
            "Point dimension mismatch: "
            f"{source_points.shape[-1]} vs {target_points.shape[-1]}"
        )
    if not source_points.is_floating_point() or not target_points.is_floating_point():
        raise TypeError("source_points and target_points must be floating point tensors")


def chamfer_distribution_distance(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    squared: bool = True,
) -> torch.Tensor:
    """Return per-batch Chamfer distance D(P, Q), shape [B]."""

    validate_point_cloud_pair(source_points, target_points)

    pairwise = torch.cdist(source_points, target_points, p=2)
    if squared:
        pairwise = pairwise.square()

    source_to_target = pairwise.min(dim=2).values.mean(dim=1)
    target_to_source = pairwise.min(dim=1).values.mean(dim=1)
    return source_to_target + target_to_source


def sinkhorn_distribution_distance(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    blur: float = 0.05,
    p: int = 2,
) -> torch.Tensor:
    """Return per-batch Sinkhorn divergence using GeomLoss when available.

    GeomLoss is a standard PyTorch-native library for Sinkhorn losses. It is
    optional here so the matcher can still run with the built-in Chamfer
    distance when GeomLoss is not installed.
    """

    validate_point_cloud_pair(source_points, target_points)

    try:
        from geomloss import SamplesLoss
    except ImportError as exc:  # pragma: no cover - optional dependency.
        raise ImportError(
            "distance_metric='sinkhorn' requires the optional GeomLoss package. "
            "Install geomloss or use distance_metric='chamfer'."
        ) from exc

    loss_fn = SamplesLoss("sinkhorn", p=p, blur=blur, backend="auto")
    distances = [
        loss_fn(source_points[batch_idx], target_points[batch_idx])
        for batch_idx in range(source_points.shape[0])
    ]
    return torch.stack(distances, dim=0)


def distribution_distance(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    metric: str = "chamfer",
    chamfer_squared: bool = True,
    sinkhorn_blur: float = 0.05,
    sinkhorn_p: int = 2,
) -> torch.Tensor:
    """Compute D(P, Q) for each batch item."""

    metric = metric.lower()
    if metric == "chamfer":
        return chamfer_distribution_distance(
            source_points,
            target_points,
            squared=chamfer_squared,
        )
    if metric == "sinkhorn":
        return sinkhorn_distribution_distance(
            source_points,
            target_points,
            blur=sinkhorn_blur,
            p=sinkhorn_p,
        )
    raise ValueError(f"Unsupported distance metric: {metric!r}")


def compute_distribution_gradient(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    metric: str = "chamfer",
    chamfer_squared: bool = True,
    sinkhorn_blur: float = 0.05,
    sinkhorn_p: int = 2,
    create_graph: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute g_i = d D(P, Q) / d p_i.

    Matching is discrete, so this module treats the gradient as a direction
    signal for building the cost matrix, not as a differentiable path through
    the hard_assignment solver.
    """

    validate_point_cloud_pair(source_points, target_points)

    with torch.enable_grad():
        source_var = source_points.detach().clone().requires_grad_(True)
        target_var = target_points.detach()
        distances = distribution_distance(
            source_var,
            target_var,
            metric=metric,
            chamfer_squared=chamfer_squared,
            sinkhorn_blur=sinkhorn_blur,
            sinkhorn_p=sinkhorn_p,
        )
        gradient = torch.autograd.grad(
            distances.sum(),
            source_var,
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0]

    if not create_graph:
        gradient = gradient.detach()
        distances = distances.detach()
    return gradient, distances


def compute_chamfer_gradient_from_cost(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    geometric_cost: torch.Tensor,
    squared: bool = True,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute d Chamfer(P, Q) / d P from a precomputed squared cost matrix.

    This avoids autograd through ``torch.cdist`` and keeps the default
    distribution-gradient path fully vectorized in PyTorch. ``geometric_cost``
    is expected to contain ||p_i - q_j||^2 with shape [B, N, M].

    Returns the gradient, shape [B, N, C], and the Chamfer distance, shape [B].
    """

    validate_point_cloud_pair(source_points, target_points)
    if geometric_cost.shape != (source_points.shape[0], source_points.shape[1], target_points.shape[1]):
        raise ValueError(
            "geometric_cost must be [B, N, M], got "
            f"{tuple(geometric_cost.shape)} for source {tuple(source_points.shape)} "
            f"and target {tuple(target_points.shape)}"
        )

    batch_size, num_source, channels = source_points.shape
    num_target = target_points.shape[1]

    # Nearest target of every source point, and nearest source point of every target.
    source_min_cost, source_nearest_target = geometric_cost.min(dim=2)
    target_min_cost, target_nearest_source = geometric_cost.min(dim=1)

    nearest_target = gather_target_by_hard_assignment(target_points, source_nearest_target)
    source_for_target = torch.gather(
        source_points,
        dim=1,
        index=target_nearest_source.unsqueeze(-1).expand(-1, -1, channels),
    )

    if squared:
        source_grad = 2.0 * (source_points - nearest_target) / float(num_source)
        target_contrib = 2.0 * (source_for_target - target_points) / float(num_target)
        distance = source_min_cost.mean(dim=1) + target_min_cost.mean(dim=1)
    else:
        source_min_dist = source_min_cost.clamp_min(eps).sqrt()
        target_min_dist = target_min_cost.clamp_min(eps).sqrt()
        source_grad = (
            (source_points - nearest_target)
            / source_min_dist.unsqueeze(-1).clamp_min(eps)
            / float(num_source)
        )
        target_contrib = (
            (source_for_target - target_points)
            / target_min_dist.unsqueeze(-1).clamp_min(eps)
            / float(num_target)
        )
        distance = source_min_dist.mean(dim=1) + target_min_dist.mean(dim=1)

    # The target-to-source term acts on the source point each target is nearest
    # to, so scatter those contributions back onto the source points.
    target_grad = source_points.new_zeros(batch_size, num_source, channels)
    target_grad.scatter_add_(
        dim=1,
        index=target_nearest_source.unsqueeze(-1).expand(-1, -1, channels),
        src=target_contrib,
    )

    return source_grad + target_grad, distance


def build_distribution_aware_cost_from_geometry(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    distribution_gradient: torch.Tensor,
    geometric_cost: torch.Tensor,
    lambda_dir: float = 0.05,
    distance_weight: float = 1.0,
    normalize_distance: bool = False,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the distribution-aware cost from an existing squared distance matrix.

        cost_ij = distance_weight * ||p_i - q_j||^2 - lambda_dir * cos(q_j - p_i, -g_i)

    The cosine term (directional consistency) favors targets that lie along
    the descent direction -g_i of D(P, Q) at p_i. With ``normalize_distance``
    the squared distances are first divided by their per-sample mean.

    Returns the cost matrix and the directional consistency, both [B, N, M].
    """

    validate_point_cloud_pair(source_points, target_points)
    if distribution_gradient.shape != source_points.shape:
        raise ValueError(
            "distribution_gradient must have the same shape as source_points, "
            f"got {tuple(distribution_gradient.shape)} and {tuple(source_points.shape)}"
        )
    if geometric_cost.shape != (source_points.shape[0], source_points.shape[1], target_points.shape[1]):
        raise ValueError(
            "geometric_cost must be [B, N, M], got "
            f"{tuple(geometric_cost.shape)}"
        )

    diff = target_points[:, None, :, :] - source_points[:, :, None, :]
    descent_direction = F.normalize(-distribution_gradient, dim=-1, eps=eps).unsqueeze(2)
    directional_consistency = (diff * descent_direction).sum(dim=-1)
    directional_consistency = directional_consistency / geometric_cost.clamp_min(eps).sqrt()

    if normalize_distance:
        scale = geometric_cost.detach().mean(dim=(1, 2), keepdim=True).clamp_min(eps)
        cost_geometry = geometric_cost / scale
    else:
        cost_geometry = geometric_cost

    cost_matrix = distance_weight * cost_geometry - float(lambda_dir) * directional_consistency
    return cost_matrix, directional_consistency


def solve_sinkhorn_transport(
    cost_matrix: torch.Tensor,
    temperature: float = 0.05,
    iterations: int = 30,
) -> torch.Tensor:
    """Approximate OT with log-domain Sinkhorn normalization on the input device.

    The returned matrix, shape [B, N, M], is row-normalized up to floating
    point error, and its column sums converge toward N / M as iterations
    increase. When N == M, low temperatures therefore make it behave like a
    soft permutation matrix without leaving PyTorch/GPU.
    """

    if cost_matrix.ndim != 3:
        raise ValueError(f"cost_matrix must be [B, N, M], got {tuple(cost_matrix.shape)}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if iterations <= 0:
        raise ValueError(f"iterations must be positive, got {iterations}")

    batch_size, num_source, num_target = cost_matrix.shape
    del batch_size

    log_kernel = -cost_matrix / float(temperature)
    log_row_target = torch.zeros(
        cost_matrix.shape[:2],
        dtype=cost_matrix.dtype,
        device=cost_matrix.device,
    )
    log_col_target = cost_matrix.new_full(
        (cost_matrix.shape[0], num_target),
        math.log(float(num_source) / float(num_target)),
    )

    log_u = torch.zeros_like(log_row_target)
    log_v = torch.zeros_like(log_col_target)
    for _ in range(iterations):
        log_u = log_row_target - torch.logsumexp(log_kernel + log_v[:, None, :], dim=2)
        log_v = log_col_target - torch.logsumexp(log_kernel + log_u[:, :, None], dim=1)

    log_u = log_row_target - torch.logsumexp(log_kernel + log_v[:, None, :], dim=2)
    log_plan = log_kernel + log_u[:, :, None] + log_v[:, None, :]
    return log_plan.exp()


def gather_target_by_hard_assignment(target_points: torch.Tensor, hard_assignment: torch.Tensor) -> torch.Tensor:
    """Return q_{sigma(i)}: gather target_points [B, M, C] with hard_assignment [B, N] into [B, N, C]."""

    if hard_assignment.ndim != 2:
        raise ValueError(f"hard_assignment must be [B, N], got {tuple(hard_assignment.shape)}")
    if target_points.ndim != 3:
        raise ValueError(f"target_points must be [B, M, C], got {tuple(target_points.shape)}")
    if hard_assignment.shape[0] != target_points.shape[0]:
        raise ValueError(
            f"Batch size mismatch: hard_assignment B={hard_assignment.shape[0]}, "
            f"target_points B={target_points.shape[0]}"
        )

    gather_index = hard_assignment.unsqueeze(-1).expand(-1, -1, target_points.shape[-1])
    return torch.gather(target_points, dim=1, index=gather_index)


def align_target_with_transport(target_points: torch.Tensor, transport_plan: torch.Tensor) -> torch.Tensor:
    """Soft alignment: transport-weighted average of the target points for every source point, [B, N, C]."""

    if target_points.ndim != 3:
        raise ValueError(f"target_points must be [B, M, C], got {tuple(target_points.shape)}")
    if transport_plan.ndim != 3:
        raise ValueError(f"transport_plan must be [B, N, M], got {tuple(transport_plan.shape)}")
    if transport_plan.shape[0] != target_points.shape[0] or transport_plan.shape[2] != target_points.shape[1]:
        raise ValueError(
            "transport_plan and target_points shape mismatch: "
            f"{tuple(transport_plan.shape)} vs {tuple(target_points.shape)}"
        )

    row_mass = transport_plan.sum(dim=2, keepdim=True).clamp_min(torch.finfo(transport_plan.dtype).eps)
    return torch.bmm(transport_plan, target_points) / row_mass


class DistributionAwareSinkhornAligner(nn.Module):
    """GPU-friendly distribution-aware Sinkhorn aligner.

    It builds a distribution-aware cost and solves the transport with
    log-domain Sinkhorn normalization in PyTorch.
    ``alignment_mode='hard'`` gathers the argmax target from the transport plan;
    ``alignment_mode='soft'`` uses the transport-weighted target point.

    Main arguments:
        lambda_dir: weight of the directional-consistency term in the cost.
        distance_metric: 'chamfer' (closed-form gradient) or 'sinkhorn'
            (GeomLoss divergence, differentiated with autograd).
        match_batch_size: number of samples aligned at once, to bound memory.
        sinkhorn_temperature, sinkhorn_iterations: Sinkhorn solver settings.
        return_cost_matrix, return_transport_plan: also return the full
            [B, N, M] matrices in the result.
    """

    def __init__(
        self,
        lambda_dir: float = 0.05,
        distance_weight: float = 1.0,
        distance_metric: str = "chamfer",
        chamfer_squared: bool = True,
        sinkhorn_blur: float = 0.05,
        sinkhorn_p: int = 2,
        normalize_distance: bool = False,
        match_batch_size: int = 1,
        sinkhorn_temperature: float = 0.05,
        sinkhorn_iterations: int = 30,
        alignment_mode: str = "hard",
        return_cost_matrix: bool = False,
        return_transport_plan: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if lambda_dir < 0:
            raise ValueError(f"lambda_dir must be non-negative, got {lambda_dir}")
        if distance_weight <= 0:
            raise ValueError(f"distance_weight must be positive, got {distance_weight}")
        if match_batch_size <= 0:
            raise ValueError(f"match_batch_size must be positive, got {match_batch_size}")
        if sinkhorn_temperature <= 0:
            raise ValueError(f"sinkhorn_temperature must be positive, got {sinkhorn_temperature}")
        if sinkhorn_iterations <= 0:
            raise ValueError(f"sinkhorn_iterations must be positive, got {sinkhorn_iterations}")

        alignment_mode = alignment_mode.lower()
        if alignment_mode not in {"hard", "soft"}:
            raise ValueError(f"alignment_mode must be 'hard' or 'soft', got {alignment_mode!r}")

        self.lambda_dir = float(lambda_dir)
        self.distance_weight = float(distance_weight)
        self.distance_metric = distance_metric
        self.chamfer_squared = bool(chamfer_squared)
        self.sinkhorn_blur = float(sinkhorn_blur)
        self.sinkhorn_p = int(sinkhorn_p)
        self.normalize_distance = bool(normalize_distance)
        self.match_batch_size = int(match_batch_size)
        self.sinkhorn_temperature = float(sinkhorn_temperature)
        self.sinkhorn_iterations = int(sinkhorn_iterations)
        self.alignment_mode = alignment_mode
        self.return_cost_matrix = bool(return_cost_matrix)
        self.return_transport_plan = bool(return_transport_plan)
        self.eps = float(eps)

    def forward(
        self,
        source_points: torch.Tensor,
        target_points: torch.Tensor,
    ) -> DistributionAwareAlignmentResult:
        """Align target_points [B, M, C] to source_points [B, N, C].

        Both inputs are detached first and every output is detached, so the
        result only serves as a training target.
        """

        validate_point_cloud_pair(source_points, target_points)

        source_detached = source_points.detach()
        target_detached = target_points.detach()

        hard_assignment_parts = []
        aligned_target_parts = []
        velocity_parts = []
        gradient_parts = []
        distance_parts = []
        directional_consistency_parts = []
        geometric_cost_parts = []
        cost_matrix_parts = []
        transport_plan_parts = []

        batch_size = source_detached.shape[0]
        for start in range(0, batch_size, self.match_batch_size):
            end = min(start + self.match_batch_size, batch_size)
            source_chunk = source_detached[start:end]
            target_chunk = target_detached[start:end]

            # Squared Euclidean cost ||p_i - q_j||^2: [b, N, M]
            diff = target_chunk[:, None, :, :] - source_chunk[:, :, None, :]
            geometric_cost = diff.square().sum(dim=-1)
            del diff

            # Gradient of D(P, Q) and the distribution-aware cost matrix. Chamfer
            # uses the closed-form gradient; other metrics fall back to autograd.
            if self.distance_metric.lower() == "chamfer":
                distribution_gradient, distribution_dist = compute_chamfer_gradient_from_cost(
                    source_chunk,
                    target_chunk,
                    geometric_cost,
                    squared=self.chamfer_squared,
                    eps=self.eps,
                )
                cost_matrix, directional_consistency = build_distribution_aware_cost_from_geometry(
                    source_chunk,
                    target_chunk,
                    distribution_gradient,
                    geometric_cost,
                    lambda_dir=self.lambda_dir,
                    distance_weight=self.distance_weight,
                    normalize_distance=self.normalize_distance,
                    eps=self.eps,
                )
            else:
                distribution_gradient, distribution_dist = compute_distribution_gradient(
                    source_chunk,
                    target_chunk,
                    metric=self.distance_metric,
                    chamfer_squared=self.chamfer_squared,
                    sinkhorn_blur=self.sinkhorn_blur,
                    sinkhorn_p=self.sinkhorn_p,
                    create_graph=False,
                )
                cost_matrix, directional_consistency = build_distribution_aware_cost_from_geometry(
                    source_chunk,
                    target_chunk,
                    distribution_gradient,
                    geometric_cost,
                    lambda_dir=self.lambda_dir,
                    distance_weight=self.distance_weight,
                    normalize_distance=self.normalize_distance,
                    eps=self.eps,
                )

            # Sinkhorn transport plan; its row-wise argmax is the hard assignment sigma.
            transport_plan = solve_sinkhorn_transport(
                cost_matrix,
                temperature=self.sinkhorn_temperature,
                iterations=self.sinkhorn_iterations,
            )
            hard_assignment = transport_plan.argmax(dim=2)

            # Aligned target of every source point, plus the cost statistics at the match.
            if self.alignment_mode == "soft":
                aligned_target_points = align_target_with_transport(target_chunk, transport_plan)
                row_mass = transport_plan.sum(dim=2).clamp_min(self.eps)
                matched_directional_consistency = (transport_plan * directional_consistency).sum(dim=2) / row_mass
                matched_geometric_cost = (transport_plan * geometric_cost).sum(dim=2) / row_mass
            else:
                aligned_target_points = gather_target_by_hard_assignment(target_chunk, hard_assignment)
                matched_index = hard_assignment.unsqueeze(-1)
                matched_directional_consistency = torch.gather(directional_consistency, dim=2, index=matched_index).squeeze(-1)
                matched_geometric_cost = torch.gather(geometric_cost, dim=2, index=matched_index).squeeze(-1)

            # Flow-matching target: u_i = q_{sigma(i)} - p_i
            target_velocity = aligned_target_points - source_chunk

            hard_assignment_parts.append(hard_assignment.detach())
            aligned_target_parts.append(aligned_target_points.detach())
            velocity_parts.append(target_velocity.detach())
            gradient_parts.append(distribution_gradient.detach())
            distance_parts.append(distribution_dist.detach())
            directional_consistency_parts.append(matched_directional_consistency.detach())
            geometric_cost_parts.append(matched_geometric_cost.detach())
            if self.return_cost_matrix:
                cost_matrix_parts.append(cost_matrix.detach())
            if self.return_transport_plan:
                transport_plan_parts.append(transport_plan.detach())

        returned_cost_matrix = torch.cat(cost_matrix_parts, dim=0) if self.return_cost_matrix else None
        returned_transport_plan = (
            torch.cat(transport_plan_parts, dim=0) if self.return_transport_plan else None
        )

        return DistributionAwareAlignmentResult(
            hard_assignment=torch.cat(hard_assignment_parts, dim=0),
            aligned_target_points=torch.cat(aligned_target_parts, dim=0),
            target_velocity=torch.cat(velocity_parts, dim=0),
            distribution_gradient=torch.cat(gradient_parts, dim=0),
            distribution_distance=torch.cat(distance_parts, dim=0),
            directional_consistency=torch.cat(directional_consistency_parts, dim=0),
            geometric_cost=torch.cat(geometric_cost_parts, dim=0),
            cost_matrix=returned_cost_matrix,
            transport_plan=returned_transport_plan,
        )

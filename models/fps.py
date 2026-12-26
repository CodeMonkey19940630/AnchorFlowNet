import torch


def index_points(points, indices):
    """
    Gather points (or per-point features) by index.

    Args:
        points: point features, [B, N, C]
        indices: index tensor, [B, S] or [B, S, K]
    Returns:
        indexed_points:
            if indices is [B, S], return [B, S, C]
            if indices is [B, S, K], return [B, S, K, C]
    """
    batch_size, num_points, num_channels = points.shape

    if indices.dim() == 2:
        # indices: [B, S]
        gather_index = indices.unsqueeze(-1).expand(-1, -1, num_channels)   # [B, S, C]
        indexed_points = torch.gather(points, dim=1, index=gather_index)    # [B, S, C]

    elif indices.dim() == 3:
        # indices: [B, S, K]
        num_samples, num_neighbors = indices.shape[1], indices.shape[2]

        flat_indices = indices.reshape(batch_size, -1)                       # [B, S*K]
        gather_index = flat_indices.unsqueeze(-1).expand(-1, -1, num_channels)  # [B, S*K, C]
        indexed_points = torch.gather(points, dim=1, index=gather_index)    # [B, S*K, C]
        indexed_points = indexed_points.reshape(batch_size, num_samples, num_neighbors, num_channels)  # [B, S, K, C]

    else:
        raise ValueError(f"indices.dim() must be 2 or 3, but got {indices.dim()}")

    return indexed_points


def furthest_sampling(xyz, num_samples):
    """
    Pure-PyTorch farthest point sampling (FPS).

    Args:
        xyz: [B, N, 3]
        num_samples: int
    Returns:
        sampled_indices: [B, num_samples]; the first sample is always point 0
    """
    if xyz.dim() != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must be [B, N, 3], but got shape {tuple(xyz.shape)}")

    if not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError(f"num_samples must be a positive int, but got {num_samples}")

    batch_size, num_points, _ = xyz.shape

    if num_points == 0:
        raise ValueError("xyz must contain at least one point")

    if num_samples > num_points:
        raise ValueError(
            f"num_samples ({num_samples}) cannot be larger than the number of input points ({num_points})"
        )

    sampled_indices = torch.zeros(batch_size, num_samples, device=xyz.device, dtype=torch.long)
    min_distances = torch.full((batch_size, num_points), float("inf"), device=xyz.device, dtype=xyz.dtype)
    batch_indices = torch.arange(batch_size, device=xyz.device)

    # Match the original CUDA kernel's deterministic initialization from point index 0.
    farthest = torch.zeros(batch_size, device=xyz.device, dtype=torch.long)
    sampled_indices[:, 0] = farthest

    # Greedily add the point that is farthest from the already selected set.
    for sample_idx in range(1, num_samples):
        current_centroid = xyz[batch_indices, farthest].unsqueeze(1)  # [B, 1, 3]
        current_distances = torch.sum((xyz - current_centroid) ** 2, dim=-1)
        min_distances = torch.minimum(min_distances, current_distances)
        farthest = torch.max(min_distances, dim=1).indices
        sampled_indices[:, sample_idx] = farthest

    return sampled_indices


def fps(points, num_fps_points):
    """
    Farthest point sampling on the xyz coordinates (first 3 channels) of ``points``.

    Args:
        points: [B, N, C] with C >= 3
        num_fps_points: number of points to keep
    Returns:
        sampled_points: [B, num_fps_points, C]
        sampled_indices: [B, num_fps_points]
    """
    if points.dim() != 3:
        raise ValueError(f"points must be [B, N, C], but got shape {points.shape}")

    if points.shape[-1] < 3:
        raise ValueError("points.shape[-1] must be >= 3 because FPS needs xyz coordinates")

    coords = points[..., :3].contiguous()  # [B, N, 3]

    sampled_indices = furthest_sampling(coords, num_fps_points)  # [B, num_fps_points]
    sampled_points = index_points(points, sampled_indices)  # [B, num_fps_points, C]

    return sampled_points, sampled_indices



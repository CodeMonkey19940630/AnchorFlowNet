import torch
from einops import repeat
from models.fps import index_points, fps


def resolve_up_rate(args_or_up_rate):
    """
    Resolve the upsampling rate from a config object or a raw value.

    Accepts:
        - an int (or any value convertible with ``int()``)
        - an object with an ``up_rate`` attribute
        - a single-element tensor
    """
    if hasattr(args_or_up_rate, "up_rate"):
        up_rate = getattr(args_or_up_rate, "up_rate")
    else:
        up_rate = args_or_up_rate

    if isinstance(up_rate, torch.Tensor):
        if up_rate.numel() != 1:
            raise ValueError(f"up_rate tensor must contain exactly one element, but got shape {tuple(up_rate.shape)}")
        up_rate = up_rate.item()

    if up_rate is None:
        raise ValueError("up_rate is required, but got None")

    try:
        up_rate = int(up_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"up_rate must be an integer-compatible value, but got {up_rate!r}") from exc

    if up_rate <= 0:
        raise ValueError(f"up_rate must be a positive integer, but got {up_rate}")

    return up_rate


def square_distance(src, dst):
    """
    Pairwise squared Euclidean distances between two point sets.

    Args:
        src: [B, N, 3]
        dst: [B, M, 3]
    Returns:
        dist: [B, N, M]
    """
    inner_product = torch.matmul(src, dst.transpose(1, 2))
    src_square = torch.sum(src ** 2, dim=-1).unsqueeze(-1)
    dst_square = torch.sum(dst ** 2, dim=-1).unsqueeze(1)
    dist = src_square + dst_square - 2 * inner_product
    return torch.clamp(dist, min=0.0)


def knn_query(k, pts, center_pts=None):
    """
    Pure-PyTorch k-nearest-neighbor query.

    Args:
        k: number of neighbors
        pts: reference points, [B, N, 3]
        center_pts: query points, [B, M, 3]; defaults to ``pts``
    Returns:
        knn_idx: indices into ``pts`` sorted by increasing distance, [B, M, K].
            If k > N, the nearest index is repeated to pad the result.
    """
    if center_pts is None:
        center_pts = pts

    if pts.dim() != 3 or pts.shape[-1] != 3:
        raise ValueError(f"pts must be [B, N, 3], but got shape {tuple(pts.shape)}")

    if center_pts.dim() != 3 or center_pts.shape[-1] != 3:
        raise ValueError(f"center_pts must be [B, M, 3], but got shape {tuple(center_pts.shape)}")

    if pts.shape[0] != center_pts.shape[0]:
        raise ValueError(
            f"Batch size mismatch: pts.shape[0]={pts.shape[0]} but center_pts.shape[0]={center_pts.shape[0]}"
        )

    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive int, but got {k}")

    num_points = pts.shape[1]
    if num_points == 0:
        raise ValueError("pts must contain at least one point")

    effective_k = min(k, num_points)
    pairwise_dist = square_distance(center_pts.contiguous(), pts.contiguous())  # [B, M, N]
    knn_idx = torch.topk(pairwise_dist, k=effective_k, dim=-1, largest=False, sorted=True).indices.long()

    if effective_k < k:
        pad_idx = knn_idx[..., :1].expand(-1, -1, k - effective_k)
        knn_idx = torch.cat([knn_idx, pad_idx], dim=-1)

    return knn_idx


def index_attributes(attributes, idx):
    """
    Generic gather for per-point attributes.

    Args:
        attributes: [B, N, C] or [B, N]
        idx:        [B, M] or [B, M, K]
    Returns:
        attributes=[B, N, C], idx=[B, M]    -> [B, M, C]
        attributes=[B, N, C], idx=[B, M, K] -> [B, M, K, C]
        attributes=[B, N],    idx=[B, M]    -> [B, M]
        attributes=[B, N],    idx=[B, M, K] -> [B, M, K]
    """
    if attributes.dim() not in [2, 3]:
        raise ValueError(f"attributes must be [B, N] or [B, N, C], got {attributes.shape}")

    if idx.dim() not in [2, 3]:
        raise ValueError(f"idx must be [B, M] or [B, M, K], got {idx.shape}")

    is_2d = (attributes.dim() == 2)
    if is_2d:
        attributes = attributes.unsqueeze(-1)  # [B, N, 1]

    B = attributes.shape[0]
    if idx.shape[0] != B:
        raise ValueError(f"Batch size mismatch: attributes {attributes.shape}, idx {idx.shape}")

    if idx.dim() == 2:
        # idx: [B, M]
        idx_expanded = idx.unsqueeze(-1).expand(-1, -1, attributes.shape[-1])  # [B, M, C]
        gathered = torch.gather(attributes, 1, idx_expanded)  # [B, M, C]
    else:
        # idx: [B, M, K]
        B, M, K = idx.shape
        C = attributes.shape[-1]

        attributes_expand = attributes.unsqueeze(1).expand(-1, M, -1, -1)  # [B, M, N, C]
        idx_expanded = idx.unsqueeze(-1).expand(-1, -1, -1, C)             # [B, M, K, C]
        gathered = torch.gather(attributes_expand, 2, idx_expanded)         # [B, M, K, C]

    if is_2d:
        gathered = gathered.squeeze(-1)

    return gathered


def get_knn_pts(k, pts, center_pts, return_idx=False):
    """
    Gather the k nearest neighbors in ``pts`` of every point in ``center_pts``.

    Args:
        k: number of neighbors
        pts: reference points, [B, N, 3]
        center_pts: query points, [B, M, 3]
        return_idx: also return the neighbor indices
    Returns:
        knn_pts: [B, M, K, 3]
        knn_idx: [B, M, K] (only if return_idx is True)
    """
    if pts.dim() != 3 or center_pts.dim() != 3:
        raise ValueError(
            f"pts and center_pts must be 3D tensors, got {pts.shape} and {center_pts.shape}"
        )

    if pts.size(-1) != 3 or center_pts.size(-1) != 3:
        raise ValueError(
            f"pts and center_pts must have shape [B, N, 3] and [B, M, 3], "
            f"got {pts.shape} and {center_pts.shape}"
        )

    knn_idx = knn_query(
        k, pts.contiguous(), center_pts.contiguous()
    )  # [B, M, K]

    knn_pts = index_points(pts, knn_idx)  # [B, M, K, 3]

    if return_idx:
        return knn_pts, knn_idx
    return knn_pts


def midpoint_interpolate(args_or_up_rate, sparse_pts, sparse_rgb=None, sparse_label=None):
    """
    Training-free midpoint interpolation, used as the upsampling baseline.

    Every point is paired with its 2 * up_rate nearest neighbors (itself
    included), the midpoints of all pairs form the candidate set, and farthest
    point sampling keeps up_pts_num = N * up_rate of them. Optional attributes
    are copied from the nearest original point.

    Args:
        args_or_up_rate: upsampling rate, or an object with an ``up_rate`` attribute
        sparse_pts:   [B, N, 3]
        sparse_rgb:   [B, N, 3] (optional), per-point RGB in 0-255
        sparse_label: [B, N] or [B, N, 1] (optional), per-point semantic label (uint16)

    Returns:
        If both sparse_rgb and sparse_label are None:
            interpolated_pts: [B, up_pts_num, 3]

        Otherwise, a tuple of the coordinates followed by each provided attribute:
            interpolated_pts:   [B, up_pts_num, 3]
            interpolated_rgb:   [B, up_pts_num, 3]
            interpolated_label: [B, up_pts_num] / [B, up_pts_num, 1]
    """
    if sparse_pts.dim() != 3:
        raise ValueError(f"sparse_pts must be [B, N, 3], but got shape {sparse_pts.shape}")

    if sparse_pts.size(-1) != 3:
        raise ValueError(f"sparse_pts must be [B, N, 3], but got shape {sparse_pts.shape}")

    up_rate = resolve_up_rate(args_or_up_rate)

    B, N, _ = sparse_pts.shape

    if sparse_rgb is not None:
        if sparse_rgb.dim() != 3 or sparse_rgb.shape[0] != B or sparse_rgb.shape[1] != N or sparse_rgb.shape[2] != 3:
            raise ValueError(
                f"sparse_rgb must be [B, N, 3], got {sparse_rgb.shape}"
            )

    if sparse_label is not None:
        if sparse_label.shape[0] != B or sparse_label.shape[1] != N:
            raise ValueError(
                f"sparse_label must be [B, N] or [B, N, 1], got {sparse_label.shape}"
            )
        if sparse_label.dim() not in [2, 3]:
            raise ValueError(
                f"sparse_label must be [B, N] or [B, N, 1], got {sparse_label.shape}"
            )
        if sparse_label.dim() == 3 and sparse_label.shape[2] != 1:
            raise ValueError(
                f"sparse_label must be [B, N] or [B, N, 1], got {sparse_label.shape}"
            )

    num_points = N
    up_pts_num = int(num_points * up_rate)  # number of output points
    num_neighbors = int(2 * up_rate)  # K: twice the upsampling rate, so candidates outnumber outputs 2:1

    if num_neighbors < 1:
        raise ValueError(f"num_neighbors must be >= 1, but got {num_neighbors}")

    knn_pts = get_knn_pts(num_neighbors, sparse_pts, sparse_pts)  # [B, N, K, 3]

    repeated_center_pts = repeat(sparse_pts, 'b n c -> b n k c', k=num_neighbors)  # [B, N, K, 3]

    mid_pts = (knn_pts + repeated_center_pts) / 2.0  # midpoint of every (center, neighbor) pair, [B, N, K, 3]

    mid_pts = mid_pts.reshape(B, -1, 3).contiguous()  # all candidates, [B, N*K, 3]

    sampled_mid_pts, _ = fps(mid_pts, up_pts_num)  # keep up_pts_num candidates by FPS, [B, up_pts_num, 3]

    if sparse_rgb is None and sparse_label is None:
        return sampled_mid_pts

    # Nearest original point of every interpolated point; its attributes are copied over.
    nn_idx = knn_query(
        1, sparse_pts.contiguous(), sampled_mid_pts.contiguous()
    ).squeeze(-1)  # [B, up_pts_num]

    outputs = [sampled_mid_pts]

    if sparse_rgb is not None:
        interpolated_rgb = index_attributes(sparse_rgb, nn_idx)  # [B, up_pts_num, 3]
        outputs.append(interpolated_rgb)

    if sparse_label is not None:
        interpolated_label = index_attributes(sparse_label, nn_idx)
        outputs.append(interpolated_label)

    return tuple(outputs)

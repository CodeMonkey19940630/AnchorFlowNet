import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fps import index_points, fps
from einops import repeat


def knn_query(k, xyz, new_xyz=None):
    """
    Pure-PyTorch k-nearest-neighbor query.

    Args:
        k: number of neighbors
        xyz: reference points, [B, N, 3]
        new_xyz: query points, [B, M, 3]; defaults to ``xyz``
    Returns:
        idx: indices into ``xyz`` sorted by increasing distance, [B, M, K].
            If k > N, the nearest index is repeated to pad the result.
    """
    if new_xyz is None:
        new_xyz = xyz

    if xyz.dim() != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must be [B, N, 3], but got shape {tuple(xyz.shape)}")

    if new_xyz.dim() != 3 or new_xyz.shape[-1] != 3:
        raise ValueError(f"new_xyz must be [B, M, 3], but got shape {tuple(new_xyz.shape)}")

    if xyz.shape[0] != new_xyz.shape[0]:
        raise ValueError(
            f"Batch size mismatch: xyz.shape[0]={xyz.shape[0]} but new_xyz.shape[0]={new_xyz.shape[0]}"
        )

    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive int, but got {k}")

    num_points = xyz.shape[1]
    if num_points == 0:
        raise ValueError("xyz must contain at least one point")

    effective_k = min(k, num_points)
    pairwise_dist = square_distance(new_xyz.contiguous(), xyz.contiguous())  # [B, M, N]
    idx = torch.topk(pairwise_dist, k=effective_k, dim=-1, largest=False, sorted=True).indices.long()

    if effective_k < k:
        pad_idx = idx[..., :1].expand(-1, -1, k - effective_k)
        idx = torch.cat([idx, pad_idx], dim=-1)

    return idx


def ball_query(radius, n_sample, xyz, new_xyz):
    """
    Pure-PyTorch ball query.

    Args:
        radius: search radius
        n_sample: number of neighbors returned per query point
        xyz: reference points, [B, N, 3]
        new_xyz: query points, [B, M, 3]
    Returns:
        idx: indices into ``xyz``, [B, M, n_sample]. For each query, the
            in-radius points with the smallest indices are kept; missing slots
            are filled with the first in-radius index, or with index 0 if no
            point lies within the radius.
    """
    if xyz.dim() != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must be [B, N, 3], but got shape {tuple(xyz.shape)}")

    if new_xyz.dim() != 3 or new_xyz.shape[-1] != 3:
        raise ValueError(f"new_xyz must be [B, M, 3], but got shape {tuple(new_xyz.shape)}")

    if xyz.shape[0] != new_xyz.shape[0]:
        raise ValueError(
            f"Batch size mismatch: xyz.shape[0]={xyz.shape[0]} but new_xyz.shape[0]={new_xyz.shape[0]}"
        )

    if not isinstance(n_sample, int) or n_sample <= 0:
        raise ValueError(f"n_sample must be a positive int, but got {n_sample}")

    radius = float(radius)
    if radius < 0:
        raise ValueError(f"radius must be non-negative, but got {radius}")

    batch_size, num_points, _ = xyz.shape
    if num_points == 0:
        raise ValueError("xyz must contain at least one point")

    num_queries = new_xyz.shape[1]
    pairwise_dist = square_distance(new_xyz.contiguous(), xyz.contiguous())   # [B, M, N]
    within_radius = pairwise_dist < (radius * radius)

    # Out-of-radius points get the sentinel index N so that they sort last.
    base_indices = torch.arange(num_points, device=xyz.device, dtype=torch.long).view(1, 1, num_points)
    base_indices = base_indices.expand(batch_size, num_queries, num_points)
    invalid_fill = torch.full_like(base_indices, num_points)
    candidate_indices = torch.where(within_radius, base_indices, invalid_fill)

    if n_sample > num_points:
        padding = torch.full(
            (batch_size, num_queries, n_sample - num_points),
            num_points,
            device=xyz.device,
            dtype=torch.long,
        )
        candidate_indices = torch.cat([candidate_indices, padding], dim=-1)

    # Keep the first n_sample in-radius indices, then replace the remaining
    # sentinel slots with the first valid index (or 0 for an empty ball).
    idx = torch.sort(candidate_indices, dim=-1).values[..., :n_sample]
    has_valid_neighbor = within_radius.any(dim=-1, keepdim=True)
    fallback_idx = torch.where(
        has_valid_neighbor,
        idx[..., :1].clamp_max(num_points - 1),
        torch.zeros_like(idx[..., :1]),
    )
    idx = torch.where(idx == num_points, fallback_idx.expand_as(idx), idx)

    return idx


def get_knn_pts(k, pts, center_pts, return_idx=False):
    """
    Gather the k nearest neighbors in ``pts`` of every point in ``center_pts``.

    Args:
        k: int
            number of neighbors per query point
        pts:        [B, N, 3]
            reference points that are searched
        center_pts: [B, M, 3]
            query points
        return_idx: bool
            also return the neighbor indices

    Returns:
        if return_idx == False:
            knn_pts: [B, M, K, 3]
        else:
            knn_pts: [B, M, K, 3]
            knn_idx: [B, M, K]
    """
    if pts.dim() != 3 or pts.shape[-1] != 3:
        raise ValueError(f"pts should have shape [B, N, 3], but got {tuple(pts.shape)}")

    if center_pts.dim() != 3 or center_pts.shape[-1] != 3:
        raise ValueError(f"center_pts should have shape [B, M, 3], but got {tuple(center_pts.shape)}")

    if pts.shape[0] != center_pts.shape[0]:
        raise ValueError(
            f"Batch size mismatch: pts.shape[0]={pts.shape[0]} but center_pts.shape[0]={center_pts.shape[0]}"
        )

    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive int, but got {k}")

    knn_idx = knn_query(k, pts.contiguous(), center_pts.contiguous())  # [B, M, K]

    knn_pts = index_points(pts, knn_idx)  # [B, M, K, 3]

    if not return_idx:
        return knn_pts
    else:
        return knn_pts, knn_idx


class ConcatSquashLinear(nn.Module):
    """
    Context-conditioned projection: ``proj(x) * sigmoid(gate(ctx)) + bias(ctx)``.

    Used to modulate point features with the time embedding. ``x`` is
    [B, N, dim_in], ``ctx`` is [B, dim_ctx] and the output is [B, N, dim_out].
    With ``cond=False`` it reduces to the plain projection.
    """

    def __init__(self, dim_in, dim_out, dim_ctx, norm=False, cond=True):
        super(ConcatSquashLinear, self).__init__()
        self.proj = nn.Conv1d(dim_in, dim_out, 1, 1, 0)

        self.cond = cond
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.dim_ctx = dim_ctx

        if self.cond:
            self.ctx_to_bias = nn.Linear(dim_ctx, dim_out, bias=False)
            self.ctx_to_gate = nn.Linear(dim_ctx, dim_out)

        self.use_norm = norm
        if self.use_norm:
            self.norm_layer = nn.GroupNorm(32, dim_out)

    def forward(self, ctx, x):
        # Input validation only; the computation below is unaffected.
        if x.dim() != 3:
            raise ValueError(f"x should have shape [B, N, C], but got {tuple(x.shape)}")

        if x.size(-1) != self.dim_in:
            raise ValueError(
                f"x.shape[-1] should be dim_in={self.dim_in}, but got {x.size(-1)}"
            )

        if self.cond:
            if ctx is None:
                raise ValueError("ctx is required when cond=True")

            if ctx.dim() != 2:
                raise ValueError(f"ctx should have shape [B, C_ctx], but got {tuple(ctx.shape)}")

            if ctx.size(-1) != self.dim_ctx:
                raise ValueError(f"ctx.shape[-1] should be dim_ctx={self.dim_ctx}, but got {ctx.size(-1)}")

            if ctx.size(0) != x.size(0):
                raise ValueError(f"Batch size mismatch: ctx.shape[0]={ctx.size(0)} but x.shape[0]={x.size(0)}")

        # x: [B, N, C] -> [B, C, N]
        x = x.transpose(1, 2)

        if self.cond:
            gate = torch.sigmoid(self.ctx_to_gate(ctx))
            bias = self.ctx_to_bias(ctx)

            gate = gate.unsqueeze(-1)   # [B, dim_out, 1]
            bias = bias.unsqueeze(-1)   # [B, dim_out, 1]

            if self.use_norm:
                out = self.norm_layer(self.proj(x) * gate + bias)
            else:
                out = self.proj(x) * gate + bias
        else:
            if self.use_norm:
                out = self.norm_layer(self.proj(x))
            else:
                out = self.proj(x)

        # [B, dim_out, N] -> [B, N, dim_out]
        out = out.transpose(1, 2)
        return out



class PointNetSetAbstractionMsg(nn.Module):
    """
    PointNet++ set abstraction with multi-scale grouping (MSG).

    Samples ``npoint`` centers by FPS, groups the neighbors within each radius,
    applies a shared MLP per scale, max-pools over the neighbors and
    concatenates the scales.

    Args:
        npoint: number of sampled centers S
        radius_list: ball-query radius of each scale
        nsample_list: number of neighbors K per center at each scale
        in_channel: channels D of the input point features
        mlp_list: MLP widths of each scale; the output has D_out channels, the
            sum of the last width of every scale
    """

    def __init__(self, npoint, radius_list, nsample_list, in_channel, mlp_list):
        super(PointNetSetAbstractionMsg, self).__init__()

        if not isinstance(npoint, int) or npoint <= 0:
            raise ValueError(f"npoint must be a positive int, but got {npoint}")

        if not (len(radius_list) == len(nsample_list) == len(mlp_list)):
            raise ValueError("radius_list, nsample_list, and mlp_list must have the same length")

        if not isinstance(in_channel, int) or in_channel < 0:
            raise ValueError(f"in_channel must be >= 0, but got {in_channel}")

        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        self.in_channel = in_channel

        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()

        for scale_idx, mlp_channels in enumerate(mlp_list):
            if len(mlp_channels) == 0:
                raise ValueError(f"mlp_list[{scale_idx}] must not be empty")

            conv_layers = nn.ModuleList()
            bn_layers = nn.ModuleList()

            current_in_channels = self.in_channel + 3

            for out_channels in mlp_channels:
                if not isinstance(out_channels, int) or out_channels <= 0:
                    raise ValueError(f"Each MLP output channel must be a positive int, but got {out_channels}")
                conv_layers.append(nn.Conv2d(current_in_channels, out_channels, kernel_size=1))
                bn_layers.append(nn.BatchNorm2d(out_channels))
                current_in_channels = out_channels

            self.conv_blocks.append(conv_layers)
            self.bn_blocks.append(bn_layers)

    @staticmethod
    def to_bnc_coords(point_coords):
        """
        Convert coordinates to channel-last layout.

        Accept:
            [B, N, 3] or [B, 3, N]
        Return:
            [B, N, 3]
        """
        if not torch.is_tensor(point_coords):
            raise TypeError(f"point_coords must be a torch.Tensor, but got {type(point_coords)}")

        if point_coords.dim() != 3:
            raise ValueError(f"point_coords must be 3D, but got shape {tuple(point_coords.shape)}")

        if point_coords.shape[-1] == 3:
            return point_coords.contiguous()

        if point_coords.shape[1] == 3:
            return point_coords.transpose(1, 2).contiguous()

        raise ValueError(f"point_coords must have shape [B, N, 3] or [B, 3, N], but got {tuple(point_coords.shape)}")

    @staticmethod
    def to_bnd_features(point_features, num_points, in_channel):
        """
        Convert features to channel-last layout and check their width.

        Accept:
            [B, N, D] or [B, D, N] or None
        Return:
            [B, N, D] or None
        """
        if point_features is None:
            return None

        if not torch.is_tensor(point_features):
            raise TypeError(f"point_features must be a torch.Tensor or None, but got {type(point_features)}")

        if point_features.dim() != 3:
            raise ValueError(f"point_features must be 3D, but got shape {tuple(point_features.shape)}")

        if point_features.shape[1] == num_points:
            point_features = point_features.contiguous()
        elif point_features.shape[2] == num_points:
            point_features = point_features.transpose(1, 2).contiguous()
        else:
            raise ValueError(
                f"point_features must have shape [B, N, D] or [B, D, N], "
                f"with N={num_points}, but got {tuple(point_features.shape)}"
            )

        if point_features.shape[2] != in_channel:
            raise ValueError(
                f"point_features last dim must equal in_channel={in_channel}, "
                f"but got {point_features.shape[2]}"
            )

        return point_features



    def forward(self, point_coords, point_features):
        """
        Args:
            point_coords:
                [B, N, 3] or [B, 3, N]
            point_features:
                [B, N, D] or [B, D, N] or None

        Returns:
            sampled_coords:
                [B, S, 3]
            multi_scale_features:
                [B, S, D_out]
        """
        # 1) Bring the coordinates to [B, N, 3]
        all_point_coords = self.to_bnc_coords(point_coords)

        batch_size, num_input_points, coord_dim = all_point_coords.shape

        if coord_dim < 3:
            raise ValueError(f"point_coords must contain at least 3 coordinate channels")

        if self.npoint > num_input_points:
            raise ValueError(
                f"npoint ({self.npoint}) cannot be larger than the number of input points ({num_input_points})"
            )

        # 2) Bring the features to [B, N, D]
        all_point_features = self.to_bnd_features(point_features, num_points=num_input_points, in_channel=self.in_channel)

        if all_point_features is not None and all_point_features.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch between point_coords and point_features: "
                f"{batch_size} vs {all_point_features.shape[0]}"
            )

        num_sampled_points = self.npoint

        # Sample S centers by FPS.
        # sampled_point_coords: [B, S, 3], sampled_point_indices: [B, S]
        sampled_point_coords, sampled_point_indices = fps(all_point_coords, num_sampled_points)

        per_scale_feature_list = []

        for scale_idx, radius in enumerate(self.radius_list):
            num_neighbors = self.nsample_list[scale_idx]

            if not isinstance(num_neighbors, int) or num_neighbors <= 0:
                raise ValueError(f"nsample_list[{scale_idx}] must be a positive int, but got {num_neighbors}")

            # neighbor_indices: [B, S, K]
            neighbor_indices = ball_query(radius, num_neighbors, all_point_coords, sampled_point_coords)

            if not torch.is_tensor(neighbor_indices):
                raise TypeError(f"ball_query must return a torch.Tensor, but got {type(neighbor_indices)}")

            if neighbor_indices.dim() != 3:
                raise ValueError(f"ball_query should return [B, S, K], but got shape {tuple(neighbor_indices.shape)}")

            if neighbor_indices.shape[0] != batch_size or neighbor_indices.shape[1] != num_sampled_points:
                raise ValueError(
                    "ball_query output shape mismatch: "
                    f"expected [B={batch_size}, S={num_sampled_points}, K], "
                    f"but got {tuple(neighbor_indices.shape)}"
                )

            # Neighbor coordinates: [B, S, K, 3]
            grouped_point_coords = index_points(all_point_coords, neighbor_indices)

            if grouped_point_coords.dim() != 4:
                raise ValueError(
                    f"index_points(all_point_coords, neighbor_indices) should return [B, S, K, C], "
                    f"but got {tuple(grouped_point_coords.shape)}"
                )

            # Coordinates relative to the group center: [B, S, K, 3]
            relative_grouped_coords = grouped_point_coords - sampled_point_coords.unsqueeze(2)

            if all_point_features is not None:
                # Neighbor features: [B, S, K, D]
                grouped_point_features = index_points(all_point_features, neighbor_indices)

                if grouped_point_features.dim() != 4:
                    raise ValueError(
                        f"index_points(all_point_features, neighbor_indices) should return [B, S, K, D], "
                        f"but got {tuple(grouped_point_features.shape)}"
                    )

                # Local input: features concatenated with relative coordinates, [B, S, K, D+3]
                grouped_local_inputs = torch.cat([grouped_point_features, relative_grouped_coords], dim=-1)
            else:
                # No input features: use the relative coordinates only, [B, S, K, 3]
                grouped_local_inputs = relative_grouped_coords

            # Channel-first for Conv2d: [B, S, K, Cin] -> [B, Cin, K, S]
            grouped_local_inputs = grouped_local_inputs.permute(0, 3, 2, 1).contiguous()

            # Shared MLP of the current scale
            for conv_layer, bn_layer in zip(self.conv_blocks[scale_idx], self.bn_blocks[scale_idx]):
                grouped_local_inputs = F.relu(bn_layer(conv_layer(grouped_local_inputs)), inplace=True)

            # Max-pool over the neighbor dimension: [B, Cout, K, S] -> [B, Cout, S]
            scale_aggregated_features = torch.max(grouped_local_inputs, dim=2)[0]

            per_scale_feature_list.append(scale_aggregated_features)

        # Center coordinates stay channel-last: [B, S, 3]
        sampled_coords = sampled_point_coords.contiguous()

        # Concatenate the scales along channels, then go channel-last:
        # [B, D_out, S] -> [B, S, D_out]
        multi_scale_features = torch.cat(per_scale_feature_list, dim=1).transpose(1, 2).contiguous()

        return sampled_coords, multi_scale_features





def square_distance(src, dst):
    """
    Pairwise squared Euclidean distances between two point sets.

    Args:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Returns:
        dist: squared distance of every pair, [B, N, M]
    """
    # Uses ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>.
    # Pairwise inner products: [B, N, M]
    inner_product = torch.matmul(src, dst.transpose(1, 2))

    # Squared norm of every src point: [B, N, 1]
    src_square = torch.sum(src ** 2, dim=-1).unsqueeze(-1)

    # Squared norm of every dst point: [B, 1, M]
    dst_square = torch.sum(dst ** 2, dim=-1).unsqueeze(1)

    dist = src_square + dst_square - 2 * inner_product

    # Clamp the tiny negative values caused by floating-point error.
    dist = torch.clamp(dist, min=0.0)

    return dist



class PointNetFeaturePropagation(nn.Module):
    """
    PointNet++ feature propagation.

    Interpolates the sparse features onto the dense points (inverse-distance
    weighting over the 3 nearest sparse points), concatenates them with the
    dense skip features and applies a shared MLP.
    """

    def __init__(self, in_channel, mlp):
        super(PointNetFeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()

        current_in_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(current_in_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            current_in_channel = out_channel

    @staticmethod
    def validate_bnc_tensor(tensor, name, last_dim=None, allow_none=False):
        """
        Check that ``tensor`` is shaped [B, N, C] (with C == last_dim if given)
        and return it as a contiguous tensor.
        """
        if tensor is None:
            if allow_none:
                return None
            raise ValueError(f"{name} must not be None")

        if tensor.ndim != 3:
            raise ValueError(f"{name} must be a 3D tensor shaped [B, N, C], but got {tuple(tensor.shape)}")

        if last_dim is not None and tensor.shape[-1] != last_dim:
            raise ValueError(
                f"{name} must have shape [B, N, {last_dim}], but got {tuple(tensor.shape)}"
            )

        return tensor.contiguous()

    @staticmethod
    def index_points_bnc(points, idx):
        """
        Index points/features in [B, N, C] format.

        Args:
            points: [B, N, C]
            idx: [B, S, K] or [B, S]
        Returns:
            indexed_points:
                [B, S, K, C] if idx is [B, S, K]
                [B, S, C] if idx is [B, S]
        """
        if points.ndim != 3:
            raise ValueError(f"points must be [B, N, C], but got {tuple(points.shape)}")
        if idx.ndim not in (2, 3):
            raise ValueError(f"idx must be [B, S] or [B, S, K], but got {tuple(idx.shape)}")

        B = points.shape[0]
        batch_indices = torch.arange(B, device=points.device).view(B, 1, 1)

        if idx.ndim == 2:
            batch_indices = batch_indices.squeeze(-1)  # [B, 1]
            return points[batch_indices, idx, :]      # [B, S, C]

        batch_indices = batch_indices.expand(-1, idx.shape[1], idx.shape[2])
        return points[batch_indices, idx, :]          # [B, S, K, C]

    def forward(self, xyz1, xyz2, points1, points2):
        """
        Args:
            xyz1: dense point coordinates, [B, N, 3]
            xyz2: sparse point coordinates, [B, S, 3]
            points1: dense point features, [B, N, D1] or None
            points2: sparse point features, [B, S, D2]

        Returns:
            fused_points: propagated features, [B, N, D']
        """
        dense_xyz = self.validate_bnc_tensor(xyz1, name="xyz1", last_dim=3)                  # [B, N, 3]
        sparse_xyz = self.validate_bnc_tensor(xyz2, name="xyz2", last_dim=3)                 # [B, S, 3]
        dense_features = self.validate_bnc_tensor(points1, name="points1", allow_none=True)  # [B, N, D1] or None
        sparse_features = self.validate_bnc_tensor(points2, name="points2")                  # [B, S, D2]

        B, num_dense, coord_dim = dense_xyz.shape
        _, num_sparse, _ = sparse_features.shape

        if sparse_xyz.shape[0] != B:
            raise ValueError("xyz1 and xyz2 must have the same batch size")
        if sparse_xyz.shape[2] != coord_dim:
            raise ValueError("xyz1 and xyz2 must have the same coordinate dimension")
        if sparse_xyz.shape[1] != num_sparse:
            raise ValueError("xyz2 and points2 must have aligned point counts")
        if dense_features is not None and dense_features.shape[1] != num_dense:
            raise ValueError("xyz1 and points1 must have aligned point counts")

        # Case 1: a single sparse point, so its feature is broadcast to every dense point
        if num_sparse == 1:
            interpolated_features = sparse_features.repeat(1, num_dense, 1)  # [B, N, D2]
        else:
            # Pairwise squared distances between dense and sparse points: [B, N, S]
            pairwise_dist = square_distance(dense_xyz, sparse_xyz)

            # The 3 nearest sparse neighbors of every dense point
            sorted_dist, knn_idx = torch.sort(pairwise_dist, dim=-1)
            knn_dist = sorted_dist[:, :, :3]   # [B, N, 3]
            knn_idx = knn_idx[:, :, :3]        # [B, N, 3]

            # Inverse-distance weights, normalized over the 3 neighbors
            inv_dist = 1.0 / (knn_dist + 1e-8)                 # [B, N, 3]
            inv_dist_sum = torch.sum(inv_dist, dim=-1, keepdim=True)
            interp_weight = inv_dist / inv_dist_sum            # [B, N, 3]

            # Features of the 3 nearest sparse points: [B, N, 3, D2]
            knn_features = self.index_points_bnc(sparse_features, knn_idx)

            # Weighted sum over the neighbor dimension
            interpolated_features = torch.sum(knn_features * interp_weight.unsqueeze(-1), dim=2)  # [B, N, D2]

        # Concatenate the dense skip features with the interpolated sparse features
        if dense_features is not None:
            fused_points = torch.cat([dense_features, interpolated_features], dim=-1)  # [B, N, D1 + D2]
        else:
            fused_points = interpolated_features  # [B, N, D2]

        # Conv1d expects [B, C, N], so transpose temporarily
        fused_points = fused_points.transpose(1, 2).contiguous()  # [B, D, N]

        for layer_idx, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[layer_idx]
            fused_points = F.relu(bn(conv(fused_points)))         # [B, D', N]

        # Back to channel-last: [B, N, D']
        fused_points = fused_points.transpose(1, 2).contiguous()  # [B, N, D']
        return fused_points



class Attention(nn.Module):
    """
    Geometry-aware local attention block.

    Inputs:
        pts:      (B, N, 3)
            point coordinates
        feats:    (B, N, C)
            point features
        time_emb: (B, time_dim)
            time embedding

    Output:
        out_feat: (B, N, C)
            attention-refined point features

    Pipeline:
        1) Project feats to query / key / value features.
        2) Run KNN on pts to find the K neighbors of every point.
        3) Embed the relative position between each point and its neighbors.
        4) Compute the attention weights from (query_i - key_j + geo_ij).
        5) Aggregate (value_j + geo_ij) with those weights.
        6) Residual connections and an output projection.
        7) Time-conditioned modulation.
    """
    def __init__(self, encoder_dim, encoder_bn, k, time_dim, geo_dim=3):
        super().__init__()
        self.k = k
        self.encoder_dim = encoder_dim

        # Per-point linear projections to query / key / value.
        # Input and output are both (B, N, C).
        self.query_proj = nn.Linear(encoder_dim, encoder_dim)
        self.key_proj = nn.Linear(encoder_dim, encoder_dim)
        self.value_proj = nn.Linear(encoder_dim, encoder_dim)

        # Relative-geometry encoder.
        # forward() feeds it (B, geo_dim, N, K) and gets (B, C, N, K) back.
        self.geometry_encoder = nn.Sequential(
            nn.Conv2d(geo_dim, encoder_dim // 2, 1),
            nn.BatchNorm2d(encoder_dim // 2) if encoder_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim // 2, encoder_dim, 1)
        )

        # Relation encoder.
        # Input: relation features (B, C, N, K)
        # Output: attention logits (B, C, N, K)
        self.relation_encoder = nn.Sequential(
            nn.Conv2d(encoder_dim, encoder_dim // 2, 1),
            nn.BatchNorm2d(encoder_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(encoder_dim // 2, encoder_dim, 1)
        )

        # Output projection
        self.output_linear1 = nn.Linear(encoder_dim, encoder_dim * 2)
        self.output_bn1 = nn.BatchNorm1d(encoder_dim * 2) if encoder_bn else nn.Identity()
        self.output_linear2 = nn.Linear(encoder_dim * 2, encoder_dim)
        self.output_bn2 = nn.BatchNorm1d(encoder_dim) if encoder_bn else nn.Identity()
        self.output_activation = nn.ReLU(inplace=True)

        # Time-conditioned modulation.
        # ConcatSquashLinear takes and returns (B, N, C).
        self.time_conditioning = ConcatSquashLinear(
            encoder_dim, encoder_dim, time_dim, norm=False
        )

    def forward(self, pts, feats, time_emb):
        """
        Args:
            pts:      (B, N, 3)
                point coordinates
            feats:    (B, N, C)
                point features
            time_emb: (B, time_dim)
                time embedding

        Returns:
            out_feat: (B, N, C)
                attention-refined output features
        """
        # ----------------------------------------------------------
        # Step 1: project to query / key / value features
        # ----------------------------------------------------------
        query_features = self.query_proj(feats)   # (B, N, C)
        key_features = self.key_proj(feats)       # (B, N, C)
        value_features = self.value_proj(feats)   # (B, N, C)

        # ----------------------------------------------------------
        # Step 2: find the K neighbors of every point in pts
        # neighbor_points:  (B, N, K, 3)
        # neighbor_indices: (B, N, K)
        # ----------------------------------------------------------
        neighbor_points, neighbor_indices = get_knn_pts(
            self.k, pts, pts, return_idx=True
        )

        # ----------------------------------------------------------
        # Step 3: gather the key / value features of the neighbors
        # neighbor_key_features:   (B, N, K, C)
        # neighbor_value_features: (B, N, K, C)
        # ----------------------------------------------------------
        neighbor_key_features = index_points(key_features, neighbor_indices)
        neighbor_value_features = index_points(value_features, neighbor_indices)

        # ----------------------------------------------------------
        # Step 4: relative geometry between each center and its neighbors
        # center_points:      (B, N, 1, 3)
        # neighbor_points:    (B, N, K, 3)
        # relative_geometry:  (B, N, K, 3)
        # ----------------------------------------------------------
        center_points = pts.unsqueeze(2)
        relative_geometry = center_points - neighbor_points

        # ----------------------------------------------------------
        # Step 5: embed the relative geometry into feature space
        # geometry_encoder is channel-first, so permute to (B, 3, N, K)
        # and bring the output back to (B, N, K, C)
        # ----------------------------------------------------------
        relative_geometry_embedding = self.geometry_encoder(
            relative_geometry.permute(0, 3, 1, 2).contiguous()
        )
        relative_geometry_embedding = relative_geometry_embedding.permute(
            0, 2, 3, 1
        ).contiguous()   # (B, N, K, C)

        # ----------------------------------------------------------
        # Step 6: build the relation features
        # expanded_query_features: (B, N, K, C)
        # relation_features:       (B, N, K, C)
        #
        # relation_features = query_i - key_j + geo_ij
        # ----------------------------------------------------------
        expanded_query_features = repeat(
            query_features, 'b n c -> b n k c', k=self.k
        )
        relation_features = (
            expanded_query_features
            - neighbor_key_features
            + relative_geometry_embedding
        )

        # ----------------------------------------------------------
        # Step 7: attention weights
        # relation_encoder is channel-first and takes (B, C, N, K);
        # bring the output back to (B, N, K, C), then apply softmax
        # over the neighbor dimension K
        # ----------------------------------------------------------
        attention_logits = self.relation_encoder(
            relation_features.permute(0, 3, 1, 2).contiguous()
        )
        attention_logits = attention_logits.permute(0, 2, 3, 1).contiguous()
        attention_weights = torch.softmax(attention_logits, dim=2)   # (B, N, K, C)

        # ----------------------------------------------------------
        # Step 8: aggregate the neighbors
        # Weighted sum of (neighbor value features + relative-geometry
        # embedding) over the neighbor dimension K, giving (B, N, C);
        # adding the input feats forms the first residual connection
        # ----------------------------------------------------------
        aggregated_features = torch.sum(
            attention_weights * (neighbor_value_features + relative_geometry_embedding),
            dim=2
        ) + feats

        # ----------------------------------------------------------
        # Step 9: output projection with a second residual connection
        # BatchNorm1d expects (B, C, N), hence the temporary transposes
        # ----------------------------------------------------------
        output_features = self.output_linear1(aggregated_features)  # (B, N, 2C)
        output_features = self.output_bn1(
            output_features.transpose(1, 2)
        ).transpose(1, 2)
        output_features = self.output_activation(output_features)
        output_features = self.output_linear2(output_features)      # (B, N, C)
        output_features = self.output_bn2(
            output_features.transpose(1, 2)
        ).transpose(1, 2)
        output_features = output_features + aggregated_features

        # ----------------------------------------------------------
        # Step 10: time-conditioned modulation
        # Input and output stay (B, N, C); no transpose is needed here
        # ----------------------------------------------------------
        output_features = self.time_conditioning(time_emb, output_features)  # (B, N, C)

        return output_features

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from models.fps import index_points
except Exception:
    # Equivalent fallback, used when models.fps cannot be imported.
    def index_points(points, idx):
        device = points.device
        batch_size = points.shape[0]
        view_shape = list(idx.shape)
        view_shape[1:] = [1] * (len(view_shape) - 1)
        repeat_shape = list(idx.shape)
        repeat_shape[0] = 1
        batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)
        batch_indices = batch_indices.view(view_shape).repeat(repeat_shape)
        return points[batch_indices, idx, :]


def probability_to_logit(probability, eps=1e-6):
    """Inverse sigmoid of a probability clamped to [eps, 1 - eps]."""
    probability = min(max(float(probability), eps), 1.0 - eps)
    return math.log(probability / (1.0 - probability))


def square_distance(source_points, target_points):
    """Pairwise squared Euclidean distances: [B, N, C] and [B, M, C] -> [B, N, M]."""
    inner_product = torch.matmul(source_points, target_points.transpose(1, 2))
    source_square = torch.sum(source_points ** 2, dim=-1).unsqueeze(-1)
    target_square = torch.sum(target_points ** 2, dim=-1).unsqueeze(1)
    distances = source_square + target_square - 2.0 * inner_product
    return distances.clamp_min(0.0)


def knn_query(num_neighbors, all_points, center_points=None):
    """
    k-nearest-neighbor query.

    Args:
        num_neighbors: number of neighbors K
        all_points: reference points, [B, N, 3]
        center_points: query points, [B, M, 3]; defaults to ``all_points``
    Returns:
        idx: indices into ``all_points`` sorted by increasing distance,
            [B, M, K]. If K > N, the nearest index is repeated as padding.
    """
    if center_points is None:
        center_points = all_points

    if all_points.dim() != 3 or all_points.shape[-1] != 3:
        raise ValueError(f"all_points must be [B, N, 3], got {tuple(all_points.shape)}")
    if center_points.dim() != 3 or center_points.shape[-1] != 3:
        raise ValueError(f"center_points must be [B, M, 3], got {tuple(center_points.shape)}")
    if all_points.shape[0] != center_points.shape[0]:
        raise ValueError("all_points and center_points must have the same batch size")

    num_neighbors = int(num_neighbors)
    if num_neighbors <= 0:
        raise ValueError(f"num_neighbors must be positive, got {num_neighbors}")

    point_count = all_points.shape[1]
    if point_count == 0:
        raise ValueError("all_points must contain at least one point")

    effective_neighbors = min(num_neighbors, point_count)
    distances = square_distance(center_points.contiguous(), all_points.contiguous())
    idx = torch.topk(
        distances,
        k=effective_neighbors,
        dim=-1,
        largest=False,
        sorted=True,
    ).indices.long()

    if effective_neighbors < num_neighbors:
        padding = idx[..., :1].expand(-1, -1, num_neighbors - effective_neighbors)
        idx = torch.cat([idx, padding], dim=-1)

    return idx


class AnchorPatchEncoder(nn.Module):
    """Encode an anchor-centered local patch into its patch token."""

    def __init__(self, in_channels, hidden_dim):
        super().__init__()
        self.first_conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, 1),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(hidden_dim * 2, hidden_dim * 2, 1),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden_dim * 2, hidden_dim, 1),
        )

    def forward(self, patch_features):
        """patch_features: [B, N, K, C_in] -> patch tokens: [B, N, hidden_dim]."""
        batch_size, point_count, group_size, channels = patch_features.shape
        # Encode every patch independently: [B * N, K, C_in]
        features = patch_features.reshape(batch_size * point_count, group_size, channels)
        features = self.first_conv(features.transpose(2, 1))
        # Append the max-pooled patch feature to every point of the patch.
        global_features = features.max(dim=2, keepdim=True).values
        features = torch.cat([global_features.expand(-1, -1, group_size), features], dim=1)
        features = self.second_conv(features)
        # Max-pool over the K points: one token per patch.
        features = features.max(dim=2).values
        return features.reshape(batch_size, point_count, -1)


class Mlp(nn.Module):
    """Feed-forward block of a Transformer layer."""

    def __init__(self, dim, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention over the anchor tokens: [B, N, C] -> [B, N, C]."""

    def __init__(self, dim, num_heads=4, dropout=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"hidden_dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, token_count, channels = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, token_count, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]

        attention = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention = F.softmax(attention, dim=-1)
        attention = self.attn_drop(attention)

        x = torch.matmul(attention, value).transpose(1, 2).reshape(batch_size, token_count, channels)
        x = self.proj(x)
        return self.proj_drop(x)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: self-attention and MLP, each with a residual connection."""

    def __init__(self, dim, num_heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SupportDeformationBlock(nn.Module):
    """Residual MLP block that updates the support-slot deformation state."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class PointAnchoredLocalSupportCompletion(nn.Module):
    """
    Point-anchored Local Support Completion (PLSC), Stage I of AnchorFlowNet.

    Sparse observations are preserved as anchors. Anchor-centered patches are
    encoded and contextually modeled before support slots complete the local
    surface through cross-patch attention and residual support deformation.

    Args:
        max_up_rate: largest supported upsampling rate, i.e. the number of
            learnable support slots per anchor.
        num_neighbors: size K of the anchor-centered KNN patches; defaults to
            max(3 * max_up_rate, 16) when None or non-positive.
        hidden_dim: width H of the patch, context and slot tokens.
        residual_scale: bound of each residual deformation update, relative to
            the local point spacing.
        slot_attention_temperature: softmax temperature of the slot-to-neighbor
            attention.
        transformer_depth, num_heads: size of the anchor-context Transformer.
        context_mask_ratio: probability of replacing a patch token by the mask
            token during training.
        completion_scale: bound of the slot-wise offset, relative to the local
            point spacing.
        preserve_anchor_slot: keep slot 0 exactly at the input anchor.
        dropout: dropout rate of the anchor-context Transformer.
    """

    def __init__(
        self,
        max_up_rate=8,
        num_neighbors=None,
        hidden_dim=128,
        residual_scale=0.05,
        slot_attention_temperature=1.0,
        transformer_depth=3,
        num_heads=4,
        context_mask_ratio=0.20,
        completion_scale=0.35,
        preserve_anchor_slot=True,
        dropout=0.0,
    ):
        super().__init__()

        self.max_up_rate = int(max_up_rate)
        if self.max_up_rate <= 0:
            raise ValueError(f"max_up_rate must be positive, got {max_up_rate}")

        if num_neighbors is None or int(num_neighbors) <= 0:
            num_neighbors = max(3 * self.max_up_rate, 16)
        self.num_neighbors = int(num_neighbors)
        if self.num_neighbors < 2:
            raise ValueError("num_neighbors must be at least 2")

        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if self.hidden_dim % int(num_heads) != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.slot_attention_temperature = float(slot_attention_temperature)
        if self.slot_attention_temperature <= 0:
            raise ValueError("slot_attention_temperature must be positive")

        self.residual_scale = float(residual_scale)
        if self.residual_scale < 0:
            raise ValueError("residual_scale must be non-negative")

        self.completion_scale = float(completion_scale)
        if self.completion_scale < 0:
            raise ValueError("completion_scale must be non-negative")

        self.context_mask_ratio = float(context_mask_ratio)
        if not 0.0 <= self.context_mask_ratio < 1.0:
            raise ValueError("context_mask_ratio must be in [0, 1)")

        self.preserve_anchor_slot = bool(preserve_anchor_slot)

        # Anchor-centered patch encoding; the 8 input channels are built in
        # _build_patch_features.
        self.patch_encoder = AnchorPatchEncoder(in_channels=8, hidden_dim=self.hidden_dim)
        # Masked anchor-context modeling: positional embedding, Transformer
        # blocks and the learnable mask token.
        self.anchor_pos_embedding = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.anchor_context_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    self.hidden_dim,
                    num_heads=num_heads,
                    mlp_ratio=4.0,
                    dropout=dropout,
                )
                for _ in range(int(transformer_depth))
            ]
        )
        self.anchor_context_norm = nn.LayerNorm(self.hidden_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))

        # Support-slot cross-patch completion: relative-geometry embedding
        # (normalized offset and its norm), slot embeddings and queries, and
        # the key / value projections of the neighbor context.
        self.relative_geometry_embedding = nn.Sequential(
            nn.Linear(4, self.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.support_slot_embedding = nn.Parameter(torch.zeros(self.max_up_rate, self.hidden_dim))
        self.support_slot_query = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.context_key_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.context_value_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.support_slot_norm = nn.LayerNorm(self.hidden_dim)

        # Offset prediction: slot-wise offset head, two rounds of residual
        # support deformation, and the gate of the attention-weighted base
        # direction.
        self.slot_wise_offset_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_dim, 3),
        )
        self.offset_embedding = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.support_deformation_blocks = nn.ModuleList([SupportDeformationBlock(self.hidden_dim) for _ in range(2)])
        self.residual_update_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(inplace=True),
                    nn.Linear(self.hidden_dim, 3),
                )
                for _ in range(2)
            ]
        )
        self.main_offset_gate_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_dim, 1),
        )

        # Attention prior: slot r initially favors neighbor r of the KNN list
        # (neighbor 0 is the anchor itself).
        neighbor_prior = torch.full((self.max_up_rate, self.num_neighbors), -4.0)
        for slot_index in range(self.max_up_rate):
            preferred = 0 if slot_index == 0 else min(slot_index, self.num_neighbors - 1)
            neighbor_prior[slot_index, preferred] = 4.0
        self.slot_neighbor_attention_bias = nn.Parameter(neighbor_prior)

        # Gate prior: 0.5 for the support slots and 0.02 for the anchor slot.
        direction_gate_prior = torch.full((self.max_up_rate,), probability_to_logit(0.50))
        direction_gate_prior[0] = probability_to_logit(0.02)
        self.support_slot_gate_bias = nn.Parameter(direction_gate_prior)

        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialize the slot embeddings and the mask token, and zero-initialize
        the last layer of the slot query, gate and offset heads.

        Training then starts from the priors alone: the attention follows the
        neighbor prior and each support slot sits about halfway (gate 0.5)
        toward its preferred neighbor.
        """
        nn.init.trunc_normal_(self.support_slot_embedding, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        nn.init.zeros_(self.support_slot_query[-1].weight)
        nn.init.zeros_(self.support_slot_query[-1].bias)
        nn.init.zeros_(self.main_offset_gate_head[-1].weight)
        nn.init.zeros_(self.main_offset_gate_head[-1].bias)

        nn.init.zeros_(self.slot_wise_offset_head[-1].weight)
        nn.init.zeros_(self.slot_wise_offset_head[-1].bias)
        for head in self.residual_update_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def resolve_up_rate(self, up_rate):
        """Return up_rate (int or single-element tensor) as an int; it must lie in [1, max_up_rate]."""
        if isinstance(up_rate, torch.Tensor):
            if up_rate.numel() != 1:
                raise ValueError(f"up_rate tensor must contain one value, got {tuple(up_rate.shape)}")
            up_rate = up_rate.item()

        up_rate = int(up_rate)
        if up_rate <= 0:
            raise ValueError(f"up_rate must be positive, got {up_rate}")
        if up_rate > self.max_up_rate:
            raise ValueError(f"up_rate={up_rate} is larger than max_up_rate={self.max_up_rate}")
        return up_rate

    def _build_patch_features(self, anchor_points, neighbor_points, neighbor_offsets):
        """
        Build the per-neighbor input features of the patch encoder.

        Returns:
            patch_features: [B, N, K, 8], the concatenation of the offset
                normalized by the local spacing (3), the unit offset direction
                (3), the normalized distance (1) and the norm of the neighbor's
                absolute position (1)
            distances: anchor-to-neighbor distances, [B, N, K, 1]
            local_spacing: mean distance to the non-self neighbors, [B, N, 1]
        """
        distances = neighbor_offsets.norm(dim=-1, keepdim=True)
        unit_offsets = neighbor_offsets / distances.clamp_min(1e-8)

        if self.num_neighbors > 1:
            local_spacing = distances[:, :, 1:, :].mean(dim=2).clamp_min(1e-6)
        else:
            local_spacing = distances.mean(dim=2).clamp_min(1e-6)

        normalized_offsets = neighbor_offsets / local_spacing.unsqueeze(2)
        patch_features = torch.cat(
            [
                normalized_offsets,
                unit_offsets,
                distances / local_spacing.unsqueeze(2),
                neighbor_points.norm(dim=-1, keepdim=True),
            ],
            dim=-1,
        )
        return patch_features, distances, local_spacing

    def _mask_patch_tokens(self, patch_tokens):
        """
        Randomly replace patch tokens by the mask token (training only).

        Returns the tokens and the boolean mask [B, N], or None in place of
        the mask when no masking is applied.
        """
        if not self.training or self.context_mask_ratio <= 0.0 or patch_tokens.shape[1] <= 1:
            return patch_tokens, None

        batch_size, token_count, _ = patch_tokens.shape
        context_mask = torch.rand(batch_size, token_count, device=patch_tokens.device) < self.context_mask_ratio
        masked_tokens = torch.where(
            context_mask.unsqueeze(-1),
            self.mask_token.expand(batch_size, token_count, -1),
            patch_tokens,
        )
        return masked_tokens, context_mask

    def _encode_context(self, anchor_points, patch_tokens):
        """Masked anchor-context modeling: returns the context tokens [B, N, H] and the token mask."""
        patch_tokens, context_mask = self._mask_patch_tokens(patch_tokens)
        tokens = patch_tokens + self.anchor_pos_embedding(anchor_points)
        for block in self.anchor_context_blocks:
            tokens = block(tokens)
        return self.anchor_context_norm(tokens), context_mask

    def _cross_patch_completion(
        self,
        context_tokens,
        support_slot_context,
        neighbor_indices,
        neighbor_offsets,
        local_spacing,
        upsampling_ratio,
    ):
        """
        Support-slot cross-patch completion and residual support deformation.

        Args:
            context_tokens: anchor context tokens, [B, N, H]
            support_slot_context: context token plus slot embedding, [B, N, R, H]
            neighbor_indices: KNN indices of every anchor, [B, N, K]
            neighbor_offsets: neighbor position minus anchor position, [B, N, K, 3]
            local_spacing: local point spacing, [B, N, 1]
            upsampling_ratio: number of support slots R in use
        Returns:
            offset: final offset of every slot from its anchor, [B, N, R, 3]
            direction_gate: gate of the base direction, [B, N, R]
            attention_weights: slot-to-neighbor attention, [B, N, R, K]
            slot_offset: slot-wise offset term, [B, N, R, 3]
            accumulated_residual_updates: sum of the residual deformation
                updates, [B, N, R, 3]
        """
        batch_size, point_count, _, _ = neighbor_offsets.shape

        # Neighbor context: context tokens of the K neighbors plus an embedding
        # of their relative geometry, [B, N, K, H].
        neighbor_context = index_points(context_tokens, neighbor_indices)
        relative_centers = neighbor_offsets / local_spacing.unsqueeze(2)
        relative_dist = relative_centers.norm(dim=-1, keepdim=True)
        relative_context = self.relative_geometry_embedding(torch.cat([relative_centers, relative_dist], dim=-1))
        neighbor_context = neighbor_context + relative_context

        # Every support slot attends to the K neighbors of its anchor; the
        # learned slot-neighbor prior is added to the attention logits.
        query = self.support_slot_query(support_slot_context)
        key = self.context_key_projection(neighbor_context)
        value = self.context_value_projection(neighbor_context)

        logits = torch.einsum("bnrh,bnkh->bnrk", query, key) / math.sqrt(float(self.hidden_dim))
        logits = logits + self.slot_neighbor_attention_bias[:upsampling_ratio, : self.num_neighbors].view(
            1,
            1,
            upsampling_ratio,
            self.num_neighbors,
        )
        attention_weights = F.softmax(logits / self.slot_attention_temperature, dim=-1)

        recovered_context = torch.einsum("bnrk,bnkh->bnrh", attention_weights, value)
        decoder_state = self.support_slot_norm(support_slot_context + recovered_context)

        # Base direction: attention-weighted mean of the neighbor offsets,
        # scaled by a per-slot gate in (0, 1).
        base_direction = (attention_weights.unsqueeze(-1) * neighbor_offsets.unsqueeze(2)).sum(dim=3)
        direction_gate = torch.sigmoid(
            self.main_offset_gate_head(decoder_state).squeeze(-1)
            + self.support_slot_gate_bias[:upsampling_ratio].view(1, 1, upsampling_ratio)
        )
        gated_base_direction = direction_gate.unsqueeze(-1) * base_direction

        # Slot-wise offset, bounded by completion_scale times the local spacing.
        scale = local_spacing.unsqueeze(2)
        slot_offset = torch.tanh(self.slot_wise_offset_head(decoder_state)) * self.completion_scale * scale
        offset = gated_base_direction + slot_offset

        # Residual support deformation: every round re-embeds the current
        # offset and adds an update bounded by residual_scale times the local
        # spacing.
        accumulated_residual_updates = torch.zeros(batch_size, point_count, upsampling_ratio, 3, device=offset.device, dtype=offset.dtype)
        deformation_state = decoder_state
        for block, head in zip(self.support_deformation_blocks, self.residual_update_heads):
            normalized_offset = offset / scale.clamp_min(1e-6)
            deformation_state = block(deformation_state + self.offset_embedding(normalized_offset))
            delta = torch.tanh(head(deformation_state)) * self.residual_scale * scale
            offset = offset + delta
            accumulated_residual_updates = accumulated_residual_updates + delta

        # Slot 0 reproduces the input anchor: zero its offset terms and gate,
        # and make its attention one-hot on neighbor 0 (the anchor itself).
        if self.preserve_anchor_slot and upsampling_ratio > 0:
            offset = offset.clone()
            slot_offset = slot_offset.clone()
            accumulated_residual_updates = accumulated_residual_updates.clone()
            direction_gate = direction_gate.clone()
            attention_weights = attention_weights.clone()
            offset[:, :, 0, :] = 0.0
            slot_offset[:, :, 0, :] = 0.0
            accumulated_residual_updates[:, :, 0, :] = 0.0
            direction_gate[:, :, 0] = 0.0
            attention_weights[:, :, 0, :] = 0.0
            attention_weights[:, :, 0, 0] = 1.0

        return offset, direction_gate, attention_weights, slot_offset, accumulated_residual_updates

    def forward(self, anchor_points, up_rate, return_aux=False):
        """
        Complete R = up_rate support points around every input anchor.

        Args:
            anchor_points: sparse input point cloud, [B, N, 3]
            up_rate: upsampling rate R, an int or a single-element tensor
            return_aux: also return the dictionary of intermediate results
        Returns:
            support_points: [B, N * R, 3], ordered anchor by anchor with the
                R slots of one anchor stored consecutively (slot 0 first)
            aux (only if ``return_aux``): dict with
                direction_gate: [B, N * R]
                residual: accumulated residual updates, [B, N * R, 3]
                slot_offset: [B, N * R, 3]
                attention_weights: [B, N, R, K]
                context_mask: [B, N] bool mask of the masked tokens, or None
                local_spacing: [B, N, 1]
        """
        if anchor_points.dim() != 3 or anchor_points.size(-1) != 3:
            raise ValueError(f"anchor_points must be [B, N, 3], got {tuple(anchor_points.shape)}")

        upsampling_ratio = self.resolve_up_rate(up_rate)
        batch_size, point_count, _ = anchor_points.shape

        # Anchor-centered KNN patches; neighbor 0 is the anchor itself.
        neighbor_indices = knn_query(self.num_neighbors, anchor_points, anchor_points)
        neighbor_points = index_points(anchor_points, neighbor_indices)
        center_points = anchor_points.unsqueeze(2)
        neighbor_offsets = neighbor_points - center_points

        # Patch tokens and masked anchor-context modeling.
        patch_features, _, local_spacing = self._build_patch_features(
            anchor_points,
            neighbor_points,
            neighbor_offsets,
        )
        patch_tokens = self.patch_encoder(patch_features)
        context_tokens, token_mask = self._encode_context(anchor_points, patch_tokens)

        # One query per (anchor, slot) pair: [B, N, R, H].
        support_slot_context = (
            context_tokens.unsqueeze(2)
            + self.support_slot_embedding[:upsampling_ratio].view(1, 1, upsampling_ratio, self.hidden_dim)
        )
        offsets, direction_gate, attention_weights, slot_offset, residual_updates = self._cross_patch_completion(
            context_tokens,
            support_slot_context,
            neighbor_indices,
            neighbor_offsets,
            local_spacing,
            upsampling_ratio,
        )

        # Support points = anchor + offset, flattened to [B, N * R, 3].
        support_points = anchor_points.unsqueeze(2) + offsets
        support_points = support_points.reshape(batch_size, point_count * upsampling_ratio, 3).contiguous()

        if not return_aux:
            return support_points

        aux = {
            "direction_gate": direction_gate.reshape(batch_size, point_count * upsampling_ratio),
            "residual": residual_updates.reshape(batch_size, point_count * upsampling_ratio, 3),
            "slot_offset": slot_offset.reshape(batch_size, point_count * upsampling_ratio, 3),
            "attention_weights": attention_weights,
            "context_mask": token_mask,
            "local_spacing": local_spacing,
        }
        return support_points, aux



# Short alias used by the training, evaluation and inference scripts.
PLSC = PointAnchoredLocalSupportCompletion

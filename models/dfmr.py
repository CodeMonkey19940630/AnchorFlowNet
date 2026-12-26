import torch
import torch.nn as nn
import torch.nn.functional as F
from models.modules import get_knn_pts, ConcatSquashLinear, PointNetSetAbstractionMsg, PointNetFeaturePropagation, Attention

class DFMRVelocityField(nn.Module):
    """
    Time-conditioned velocity field v_phi(X_t, t) used by DFMR (Stage II).

    A PointNet++-style encoder-decoder: four multi-scale set-abstraction levels
    followed by four feature-propagation levels. The time embedding
    (t, sin t, cos t) modulates the features after every encoder level and
    after the first three decoder levels.

    Args:
        sa1_npoint, sa2_npoint, sa3_npoint, sa4_npoint: number of points kept
            by each set-abstraction level (S1..S4 below). Each value must not
            exceed the number of points entering that level.
    """

    def __init__(self, sa1_npoint=1024, sa2_npoint=256, sa3_npoint=64, sa4_npoint=16):
        super(DFMRVelocityField, self).__init__()
        self.k = 3
        self.time_dim = 3

        sa1_npoint = int(sa1_npoint)
        sa2_npoint = int(sa2_npoint)
        sa3_npoint = int(sa3_npoint)
        sa4_npoint = int(sa4_npoint)
        if min(sa1_npoint, sa2_npoint, sa3_npoint, sa4_npoint) <= 0:
            raise ValueError(
                "DFMR velocity-field set-abstraction npoint values must be positive, got "
                f"{sa1_npoint}, {sa2_npoint}, {sa3_npoint}, {sa4_npoint}"
            )

        # Encoder: multi-scale set abstraction. The level-0 input has 3 * 16
        # channels: the flattened coordinates of each point's 16 nearest neighbors.
        self.sa1 = PointNetSetAbstractionMsg(sa1_npoint, [0.05, 0.1], [16, 32], 3 * 16, [[16, 16, 32], [32, 32, 64]])
        self.sa2 = PointNetSetAbstractionMsg(sa2_npoint, [0.1, 0.2], [16, 32], 32 + 64, [[64, 64, 128], [64, 96, 128]])
        self.sa3 = PointNetSetAbstractionMsg(sa3_npoint, [0.2, 0.4], [16, 32], 128 + 128, [[128, 196, 256], [128, 196, 256]])
        self.sa4 = PointNetSetAbstractionMsg(sa4_npoint, [0.4, 0.8], [16, 32], 256 + 256, [[256, 256, 512], [256, 384, 512]])

        # Decoder: feature propagation with skip connections
        self.fp4 = PointNetFeaturePropagation(512 + 512 + 256 + 256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(128 + 128 + 256, [256, 256])
        self.fp2 = PointNetFeaturePropagation(32 + 64 + 256, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])

        # Output head: per-point 3-D velocity
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.conv2 = nn.Conv1d(128, 3, 1)

        # Time-conditioned feature modulation (cond1-4 follow sa1-4, cond5-7 follow fp4-2)
        self.cond1 = ConcatSquashLinear(96, 96, self.time_dim, norm=False)
        self.cond2 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond3 = ConcatSquashLinear(512, 512, self.time_dim, norm=False)
        self.cond4 = ConcatSquashLinear(1024, 1024, self.time_dim, norm=False)
        self.cond5 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond6 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond7 = ConcatSquashLinear(128, 128, self.time_dim, norm=False)

        self.act = nn.ReLU()

    def forward(self, points_at_t, t):
        """
        Args:
            points_at_t: [B, N, 3]
                point cloud X_t at flow time t
            t: [B] or [B, 1]
                flow time used as the condition

        Returns:
            predicted_velocity: [B, N, 3]
                predicted velocity of every point
        """
        if points_at_t.dim() != 3 or points_at_t.size(-1) != 3:
            raise ValueError(f"points_at_t should have shape [B, N, 3], but got {tuple(points_at_t.shape)}")

        batch_size, num_points, _ = points_at_t.shape

        if t.dim() == 1:
            t = t.unsqueeze(-1)
        elif t.dim() == 2 and t.size(-1) == 1:
            pass
        else:
            raise ValueError(f"t should have shape [B] or [B, 1], but got {tuple(t.shape)}")

        if t.size(0) != batch_size:
            raise ValueError(f"Batch size mismatch: points_at_t has B={batch_size}, but t has B={t.size(0)}")

        t = t.float()

        # Time embedding (t, sin t, cos t): [B, 1] -> [B, 3]
        time_embedding = torch.cat([t, torch.sin(t), torch.cos(t)], dim=-1)

        # ------------------------------------------------------------------
        # Level 0: build local KNN features for each input point
        # ------------------------------------------------------------------
        # knn_neighbors: [B, N, 16, 3]
        knn_neighbors = get_knn_pts(16, points_at_t, points_at_t, return_idx=False)

        # [B, N, 16, 3] -> [B, N, 3, 16] -> [B, N, 48]
        level0_features = knn_neighbors.permute(0, 1, 3, 2).reshape(batch_size, num_points, -1)
        level0_coords = points_at_t  # [B, N, 3]

        # ------------------------------------------------------------------
        # Encoder (S1..S4 = sa1_npoint..sa4_npoint, 1024/256/64/16 by default)
        # ------------------------------------------------------------------
        # level1_coords:   [B, S1, 3]
        # level1_features: [B, S1, 96]
        level1_coords, level1_features = self.sa1(level0_coords, level0_features)
        level1_features = self.cond1(time_embedding, level1_features)

        # level2_coords:   [B, S2, 3]
        # level2_features: [B, S2, 256]
        level2_coords, level2_features = self.sa2(level1_coords, level1_features)
        level2_features = self.cond2(time_embedding, level2_features)

        # level3_coords:   [B, S3, 3]
        # level3_features: [B, S3, 512]
        level3_coords, level3_features = self.sa3(level2_coords, level2_features)
        level3_features = self.cond3(time_embedding, level3_features)

        # level4_coords:   [B, S4, 3]
        # level4_features: [B, S4, 1024]
        level4_coords, level4_features = self.sa4(level3_coords, level3_features)
        level4_features = self.cond4(time_embedding, level4_features)

        # ------------------------------------------------------------------
        # Decoder
        # ------------------------------------------------------------------
        # [B, S3, 256]
        level3_features = self.fp4(level3_coords, level4_coords, level3_features, level4_features)
        level3_features = self.cond5(time_embedding, level3_features)

        # [B, S2, 256]
        level2_features = self.fp3(level2_coords, level3_coords, level2_features, level3_features)
        level2_features = self.cond6(time_embedding, level2_features)

        # [B, S1, 128]
        level1_features = self.fp2(level1_coords, level2_coords, level1_features, level2_features)
        level1_features = self.cond7(time_embedding, level1_features)

        # [B, N, 128]
        propagated_features = self.fp1(level0_coords, level1_coords, None, level1_features)

        # Conv1d expects [B, C, N]
        propagated_features = propagated_features.transpose(1, 2).contiguous()  # [B, 128, N]

        output_features = F.relu(self.conv1(propagated_features), inplace=True)  # [B, 128, N]
        predicted_velocity = self.conv2(output_features)                         # [B, 3, N]

        # Convert back to [B, N, 3]
        predicted_velocity = predicted_velocity.transpose(1, 2).contiguous()

        return predicted_velocity



class DFMRVelocityFieldWithAttention(nn.Module):
    """
    Experimental DFMR velocity field with bottleneck attention.

    Same layout as DFMRVelocityField with the set-abstraction sizes fixed to
    1024/256/64/16, except that a geometry-aware attention block, which also
    applies the time conditioning, replaces the cond4 modulation after sa4.
    """

    def __init__(self):
        super(DFMRVelocityFieldWithAttention, self).__init__()
        self.k = 3
        self.time_dim = 3

        # Encoder: multi-scale set abstraction (see DFMRVelocityField)
        self.sa1 = PointNetSetAbstractionMsg(1024, [0.05, 0.1], [16, 32], 3 * 16, [[16, 16, 32], [32, 32, 64]])
        self.sa2 = PointNetSetAbstractionMsg(256, [0.1, 0.2], [16, 32], 32 + 64, [[64, 64, 128], [64, 96, 128]])
        self.sa3 = PointNetSetAbstractionMsg(64, [0.2, 0.4], [16, 32], 128 + 128, [[128, 196, 256], [128, 196, 256]])
        self.sa4 = PointNetSetAbstractionMsg(16, [0.4, 0.8], [16, 32], 256 + 256, [[256, 256, 512], [256, 384, 512]])

        # Decoder: feature propagation with skip connections
        self.fp4 = PointNetFeaturePropagation(512 + 512 + 256 + 256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(128 + 128 + 256, [256, 256])
        self.fp2 = PointNetFeaturePropagation(32 + 64 + 256, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])

        # Output head: per-point 3-D velocity
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.conv2 = nn.Conv1d(128, 3, 1)

        # Bottleneck attention block, applied right after sa4
        self.attn = Attention(encoder_dim=1024, encoder_bn=True, k=16, time_dim=self.time_dim, geo_dim=3)

        # Time-conditioned feature modulation. There is no cond4 here: the
        # attention block applies its own time conditioning at that level.
        self.cond1 = ConcatSquashLinear(96, 96, self.time_dim, norm=False)
        self.cond2 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond3 = ConcatSquashLinear(512, 512, self.time_dim, norm=False)
        self.cond5 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond6 = ConcatSquashLinear(256, 256, self.time_dim, norm=False)
        self.cond7 = ConcatSquashLinear(128, 128, self.time_dim, norm=False)

        self.act = nn.ReLU()

    def forward(self, points_at_t, t):
        """
        Args:
            points_at_t: [B, N, 3]
            t: [B] or [B, 1]

        Returns:
            predicted_velocity: [B, N, 3]
        """
        if points_at_t.dim() != 3 or points_at_t.size(-1) != 3:
            raise ValueError(f"points_at_t should have shape [B, N, 3], but got {tuple(points_at_t.shape)}")

        batch_size, num_points, _ = points_at_t.shape

        if t.dim() == 1:
            t = t.unsqueeze(-1)
        elif t.dim() == 2 and t.size(-1) == 1:
            pass
        else:
            raise ValueError(f"t should have shape [B] or [B, 1], but got {tuple(t.shape)}")

        if t.size(0) != batch_size:
            raise ValueError(f"Batch size mismatch: points_at_t has B={batch_size}, but t has B={t.size(0)}")

        t = t.float()

        # Time embedding (t, sin t, cos t): [B, 1] -> [B, 3]
        time_embedding = torch.cat([t, torch.sin(t), torch.cos(t)], dim=-1)

        # ------------------------------------------------------------------
        # Level 0: build local KNN features for each input point
        # ------------------------------------------------------------------
        # knn_neighbors: [B, N, 16, 3]
        knn_neighbors = get_knn_pts(16, points_at_t, points_at_t, return_idx=False)

        # [B, N, 16, 3] -> [B, N, 3, 16] -> [B, N, 48]
        level0_features = knn_neighbors.permute(0, 1, 3, 2).reshape(batch_size, num_points, -1)
        level0_coords = points_at_t  # [B, N, 3]

        # ------------------------------------------------------------------
        # Encoder
        # ------------------------------------------------------------------
        # level1_coords:   [B, 1024, 3]
        # level1_features: [B, 1024, 96]
        level1_coords, level1_features = self.sa1(level0_coords, level0_features)
        level1_features = self.cond1(time_embedding, level1_features)

        # level2_coords:   [B, 256, 3]
        # level2_features: [B, 256, 256]
        level2_coords, level2_features = self.sa2(level1_coords, level1_features)
        level2_features = self.cond2(time_embedding, level2_features)

        # level3_coords:   [B, 64, 3]
        # level3_features: [B, 64, 512]
        level3_coords, level3_features = self.sa3(level2_coords, level2_features)
        level3_features = self.cond3(time_embedding, level3_features)

        # level4_coords:   [B, 16, 3]
        # level4_features: [B, 16, 1024]
        level4_coords, level4_features = self.sa4(level3_coords, level3_features)

        # ------------------------------------------------------------------
        # Attention at the bottleneck (takes the place of cond4)
        # ------------------------------------------------------------------
        level4_features = self.attn(level4_coords, level4_features, time_embedding)

        # ------------------------------------------------------------------
        # Decoder
        # ------------------------------------------------------------------
        # [B, 64, 256]
        level3_features = self.fp4(level3_coords, level4_coords, level3_features, level4_features)
        level3_features = self.cond5(time_embedding, level3_features)

        # [B, 256, 256]
        level2_features = self.fp3(level2_coords, level3_coords, level2_features, level3_features)
        level2_features = self.cond6(time_embedding, level2_features)

        # [B, 1024, 128]
        level1_features = self.fp2(level1_coords, level2_coords, level1_features, level2_features)
        level1_features = self.cond7(time_embedding, level1_features)

        # [B, N, 128]
        propagated_features = self.fp1(level0_coords, level1_coords, None, level1_features)

        # Conv1d expects [B, C, N]
        propagated_features = propagated_features.transpose(1, 2).contiguous()  # [B, 128, N]

        output_features = F.relu(self.conv1(propagated_features), inplace=True)  # [B, 128, N]
        predicted_velocity = self.conv2(output_features)                         # [B, 3, N]

        # Convert back to [B, N, 3]
        predicted_velocity = predicted_velocity.transpose(1, 2).contiguous()

        return predicted_velocity

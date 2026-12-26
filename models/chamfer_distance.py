import torch
from torch import nn


def validate_point_clouds(xyz1, xyz2):
    # Only batched point clouds are supported: both tensors must be shaped
    # (batch, num_points, point_dim) and share the same batch size and
    # point dimension.
    if xyz1.ndim != 3 or xyz2.ndim != 3:
        raise ValueError(
            f"Chamfer distance expects 3D tensors shaped (B, N, C) and (B, M, C), "
            f"got {tuple(xyz1.shape)} and {tuple(xyz2.shape)}"
        )
    if xyz1.shape[0] != xyz2.shape[0]:
        raise ValueError(f"Batch size mismatch: {xyz1.shape[0]} vs {xyz2.shape[0]}")
    if xyz1.shape[-1] != xyz2.shape[-1]:
        raise ValueError(f"Point dimension mismatch: {xyz1.shape[-1]} vs {xyz2.shape[-1]}")


def batched_chunked_min_distances(src, dst, chunk_size):
    # For every point in src, find its nearest neighbor in dst.
    # Distances are computed chunk by chunk so the full N x M distance matrix
    # is never materialized, which keeps memory bounded for large point clouds.
    # Returns the squared distances (B, N) and the indices into dst (B, N).
    batch_size, src_points, _ = src.shape
    dst_points = dst.shape[1]

    min_dists = torch.empty(batch_size, src_points, device=src.device, dtype=src.dtype)
    min_indices = torch.empty(batch_size, src_points, device=src.device, dtype=torch.long)

    for batch_idx in range(batch_size):
        src_batch = src[batch_idx:batch_idx + 1]
        dst_batch = dst[batch_idx:batch_idx + 1]

        for start in range(0, src_points, chunk_size):
            end = min(start + chunk_size, src_points)
            src_chunk = src_batch[:, start:end, :]

            best_dists = None
            best_indices = None

            for dst_start in range(0, dst_points, chunk_size):
                dst_end = min(dst_start + chunk_size, dst_points)
                dst_chunk = dst_batch[:, dst_start:dst_end, :]

                # torch.cdist returns Euclidean distances; square them to match
                # the squared-distance output of the original chamfer3D extension.
                dist_chunk = torch.cdist(src_chunk, dst_chunk, p=2) ** 2
                chunk_dists, chunk_indices = torch.min(dist_chunk, dim=2)
                chunk_indices = chunk_indices + dst_start

                if best_dists is None:
                    best_dists = chunk_dists
                    best_indices = chunk_indices
                else:
                    # Keep the running nearest neighbor across all dst chunks.
                    update_mask = chunk_dists < best_dists
                    best_dists = torch.where(update_mask, chunk_dists, best_dists)
                    best_indices = torch.where(update_mask, chunk_indices, best_indices)

            min_dists[batch_idx, start:end] = best_dists.squeeze(0)
            min_indices[batch_idx, start:end] = best_indices.squeeze(0)

    return min_dists, min_indices


class ChamferDistance(nn.Module):
    def __init__(self, chunk_size=1024):
        super().__init__()
        # Larger chunks are usually faster but use more memory.
        self.chunk_size = chunk_size

    def forward(self, input1, input2):
        input1 = input1.contiguous()
        input2 = input2.contiguous()

        validate_point_clouds(input1, input2)

        # dist1/idx1: squared distance and index of the nearest input2 point for each input1 point.
        # dist2/idx2: squared distance and index of the nearest input1 point for each input2 point.
        dist1, idx1 = batched_chunked_min_distances(input1, input2, self.chunk_size)
        dist2, idx2 = batched_chunked_min_distances(input2, input1, self.chunk_size)
        return dist1, dist2, idx1, idx2

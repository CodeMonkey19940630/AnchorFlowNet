#!/usr/bin/env python3
"""
Generate sparse point-cloud inputs with the GeoHard protocol.

GeoHard scores hard regions with three geometry-sensitive signals:

    curvature
    normal_variation
    density_difficulty

It keeps the existing engineering shell for PLY read/write, ShapeNet-style
directory mirroring, multiprocessing, metadata, and coarse anchors. Each component is rank-normalized, and
curvature/normal_variation can be merged automatically when their Spearman
correlation is high.

Default input layout:

    ShapeNet_PCS/<synset>/<model>/model_normalized.ply

Default output layout mirrors the input root:

    ShapeNet_PCS_GeoHard_2048/<synset>/<model>/model_normalized.ply

The pkl-driven mode mirrors generate_legacy_dse_dadg.py:

    processed_data/ShapeNet_PCS_GeoHard/<synset>/<model>/input.ply
    processed_data/ShapeNet_PCS_GeoHard/<synset>/<model>/GT.ply

and writes a new pkl whose input_path points to the GeoHard sparse input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import shutil
import sys
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree


DEFAULT_DATA_ROOT = Path("/mnt/scratch/dwdh0363/PUDM_Data")
DEFAULT_INPUT_PKL = DEFAULT_DATA_ROOT / "pkl_of_data" / "shapenet_train.pkl"
DEFAULT_PROCESSED_ROOT = DEFAULT_DATA_ROOT / "processed_data"
DEFAULT_PKL_OUTPUT_DIR = DEFAULT_DATA_ROOT / "pkl_of_data"
DEFAULT_SOURCE_DATASET_NAME = "ShapeNet_PCS"
DEFAULT_GEOHARD_DATASET_NAME = "ShapeNet_PCS_GeoHard"
DEFAULT_OUTPUT_PKL_NAME = "shapenet_train_geohard.pkl"


PLY_TYPES_TO_DTYPE = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


@dataclass(frozen=True)
class PlySpec:
    fmt: str
    vertex_count: int
    vertex_properties: tuple[tuple[str, str], ...]

    @property
    def dtype(self) -> np.dtype:
        endian = "<" if self.fmt == "binary_little_endian" else ">"
        fields = []
        for ply_type, name in self.vertex_properties:
            dtype_code = PLY_TYPES_TO_DTYPE[ply_type]
            if dtype_code.endswith("1"):
                fields.append((name, dtype_code))
            else:
                fields.append((name, endian + dtype_code))
        return np.dtype(fields)


def stable_seed(base_seed: int, text: str) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "little")
    return (int(base_seed) + offset) % (2**32)


def parse_ply_header(handle) -> PlySpec:
    first = handle.readline().decode("ascii", errors="strict").strip()
    if first != "ply":
        raise ValueError("not a PLY file")

    fmt = None
    vertex_count = None
    vertex_properties: list[tuple[str, str]] = []
    current_element = None

    while True:
        raw = handle.readline()
        if not raw:
            raise ValueError("PLY header ended unexpectedly")
        line = raw.decode("ascii", errors="strict").strip()
        if line == "end_header":
            break
        if not line or line.startswith("comment"):
            continue
        parts = line.split()
        if parts[0] == "format":
            fmt = parts[1]
            if fmt not in {"binary_little_endian", "binary_big_endian", "ascii"}:
                raise ValueError(f"unsupported PLY format: {fmt}")
        elif parts[0] == "element":
            current_element = parts[1]
            if current_element == "vertex":
                vertex_count = int(parts[2])
        elif parts[0] == "property" and current_element == "vertex":
            if parts[1] == "list":
                raise ValueError("list properties on vertex are not supported")
            ply_type = parts[1]
            name = parts[2]
            if ply_type not in PLY_TYPES_TO_DTYPE:
                raise ValueError(f"unsupported PLY property type: {ply_type}")
            vertex_properties.append((ply_type, name))

    if fmt is None or vertex_count is None or not vertex_properties:
        raise ValueError("missing PLY format, vertex count, or vertex properties")
    return PlySpec(fmt=fmt, vertex_count=vertex_count, vertex_properties=tuple(vertex_properties))


def read_ply_vertices(path: Path) -> tuple[np.ndarray, PlySpec]:
    with path.open("rb") as handle:
        spec = parse_ply_header(handle)
        if spec.fmt == "ascii":
            data = np.loadtxt(handle, max_rows=spec.vertex_count)
            arr = np.empty(spec.vertex_count, dtype=spec.dtype)
            for col, (_, name) in enumerate(spec.vertex_properties):
                arr[name] = data[:, col]
            return arr, spec
        arr = np.fromfile(handle, dtype=spec.dtype, count=spec.vertex_count)
    if len(arr) != spec.vertex_count:
        raise ValueError(f"expected {spec.vertex_count} vertices, got {len(arr)}")
    return arr, spec


def write_ply_vertices(path: Path, vertices: np.ndarray, spec: PlySpec) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "ply",
        f"format {spec.fmt} 1.0",
        "comment Created by GeoHard simple hard thinning",
        f"element vertex {len(vertices)}",
    ]
    for ply_type, name in spec.vertex_properties:
        header.append(f"property {ply_type} {name}")
    header.append("end_header")

    with path.open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        if spec.fmt == "ascii":
            cols = [vertices[name] for _, name in spec.vertex_properties]
            np.savetxt(handle, np.column_stack(cols), fmt="%.10g")
        else:
            vertices.astype(spec.dtype, copy=False).tofile(handle)


def xyz_from_vertices(vertices: np.ndarray) -> np.ndarray:
    names = set(vertices.dtype.names or ())
    missing = {"x", "y", "z"} - names
    if missing:
        raise ValueError(f"PLY is missing coordinate properties: {sorted(missing)}")
    return np.column_stack(
        [
            vertices["x"].astype(np.float64, copy=False),
            vertices["y"].astype(np.float64, copy=False),
            vertices["z"].astype(np.float64, copy=False),
        ]
    )


def normals_from_vertices(vertices: np.ndarray) -> np.ndarray | None:
    names = set(vertices.dtype.names or ())
    if not {"nx", "ny", "nz"} <= names:
        return None
    normals = np.column_stack(
        [
            vertices["nx"].astype(np.float64, copy=False),
            vertices["ny"].astype(np.float64, copy=False),
            vertices["nz"].astype(np.float64, copy=False),
        ]
    )
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lengths, 1e-12)


def robust_unit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    fill = float(np.nanmedian(values[finite]))
    clean = np.where(finite, values, fill)
    lo, hi = np.quantile(clean, [0.02, 0.98])
    if hi <= lo + 1e-12:
        return np.zeros_like(clean)
    return np.clip((clean - lo) / (hi - lo), 0.0, 1.0)


def rank_unit(values: np.ndarray) -> np.ndarray:
    """Rank-normalize values into [0, 1], using average ranks for ties."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    finite = np.isfinite(values)
    fill = float(np.nanmedian(values[finite])) if finite.any() else 0.0
    clean = np.where(finite, values, fill)
    order = np.argsort(clean, kind="mergesort")
    sorted_values = clean[order]
    sorted_ranks = np.empty(n, dtype=np.float64)

    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_values[end] == sorted_values[start]:
            end += 1
        sorted_ranks[start:end] = 0.5 * (start + end - 1)
        start = end

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks / max(1, n - 1)


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2:
        return 0.0
    x = x[finite] - x[finite].mean()
    y = y[finite] - y[finite].mean()
    denom = x.std() * y.std()
    if denom <= 1e-12:
        return 0.0
    return float((x * y).mean() / denom)


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(rank_unit(x), rank_unit(y))


def pairwise_correlations(parts: dict[str, np.ndarray]) -> dict:
    pairs = (
        ("curvature", "normal_variation"),
        ("curvature", "density_difficulty"),
        ("normal_variation", "density_difficulty"),
    )
    return {
        "pearson": {f"{a}__{b}": pearson_corr(parts[a], parts[b]) for a, b in pairs},
        "spearman": {f"{a}__{b}": spearman_corr(parts[a], parts[b]) for a, b in pairs},
    }


def batch_cov_eigvals(points: np.ndarray, neighbor_idx: np.ndarray) -> np.ndarray:
    neighborhoods = points[neighbor_idx]
    centered = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
    denom = max(neighbor_idx.shape[1] - 1, 1)
    cov = np.einsum("nki,nkj->nij", centered, centered, optimize=True) / denom
    cov += np.eye(3, dtype=np.float64)[None, :, :] * 1e-10
    return np.linalg.eigvalsh(cov)


def voxel_ids(points: np.ndarray, resolution: int) -> np.ndarray:
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    span = np.maximum(hi - lo, 1e-12)
    scaled = (points - lo) / span
    ijk = np.floor(scaled * resolution).astype(np.int32)
    ijk = np.clip(ijk, 0, resolution - 1)
    return ijk[:, 0] * resolution * resolution + ijk[:, 1] * resolution + ijk[:, 2]


def compute_geohard_scores(
    points: np.ndarray,
    normals: np.ndarray | None,
    k_neighbors: int,
    curvature_weight: float,
    normal_weight: float,
    density_weight: float,
    smooth_lambda: float,
    auto_merge_geometry: bool,
    geometry_corr_threshold: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict]:
    n = len(points)
    if n <= 4:
        score = np.zeros(n, dtype=np.float64)
        return score, np.arange(n)[:, None], {
            "curvature": score,
            "normal_variation": score,
            "density_difficulty": score,
        }, {
            "normal_source": "provided" if normals is not None else "curvature_proxy",
            "normalization": "rank",
            "score_mode": "direct_three_term",
            "correlations": pairwise_correlations(
                {
                    "curvature": score,
                    "normal_variation": score,
                    "density_difficulty": score,
                }
            ),
            "geometry_corr_threshold": float(geometry_corr_threshold),
            "auto_merge_geometry": bool(auto_merge_geometry),
        }

    k = min(max(2, k_neighbors), n)
    tree = cKDTree(points)
    dists, neighbor_idx = tree.query(points, k=k, workers=1)
    if neighbor_idx.ndim == 1:
        neighbor_idx = neighbor_idx[:, None]
        dists = dists[:, None]

    eigvals = batch_cov_eigvals(points, neighbor_idx)
    curvature_raw = eigvals[:, 0] / np.maximum(eigvals.sum(axis=1), 1e-12)

    if normals is not None:
        local_normals = normals[neighbor_idx]
        normal_raw = 1.0 - np.linalg.norm(local_normals.mean(axis=1), axis=1)
    else:
        # If normals are unavailable, curvature is the closest stable proxy for
        # local normal instability without introducing normal-estimation sign issues.
        normal_raw = curvature_raw

    kth_radius = dists[:, -1]
    density_raw = kth_radius

    raw_parts = {
        "curvature": curvature_raw,
        "normal_variation": normal_raw,
        "density_difficulty": density_raw,
    }
    correlations = pairwise_correlations(raw_parts)

    curvature = rank_unit(curvature_raw)
    normal_variation = rank_unit(normal_raw)
    density_difficulty = rank_unit(density_raw)

    total_weight = curvature_weight + normal_weight + density_weight
    if total_weight <= 0:
        raise ValueError("at least one score weight must be positive")
    cn_spearman = correlations["spearman"]["curvature__normal_variation"]
    merge_geometry = auto_merge_geometry and cn_spearman >= geometry_corr_threshold
    if merge_geometry:
        geometry_weight = curvature_weight + normal_weight
        geometry_complexity = rank_unit(0.5 * curvature + 0.5 * normal_variation)
        score = (geometry_weight * geometry_complexity + density_weight * density_difficulty) / total_weight
        score_mode = "merged_geometry_plus_density"
    else:
        geometry_complexity = rank_unit(0.5 * curvature + 0.5 * normal_variation)
        score = (
            curvature_weight * curvature
            + normal_weight * normal_variation
            + density_weight * density_difficulty
        ) / total_weight
        score_mode = "direct_three_term"

    if k > 2 and smooth_lambda > 0:
        nb_idx = neighbor_idx[:, 1:]
        nb_dists = np.maximum(dists[:, 1:], 0.0)
        sigma = np.median(nb_dists[:, -1]) + 1e-12
        weights = np.exp(-(nb_dists**2) / (sigma * sigma))
        neighbor_mean = (weights * score[nb_idx]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
        score = (score + smooth_lambda * neighbor_mean) / (1.0 + smooth_lambda)

    parts = {
        "curvature": curvature,
        "normal_variation": normal_variation,
        "density_difficulty": density_difficulty,
        "geometry_complexity": geometry_complexity,
    }
    diagnostics = {
        "normal_source": "provided" if normals is not None else "curvature_proxy",
        "normalization": "rank",
        "score_mode": score_mode,
        "auto_merge_geometry": bool(auto_merge_geometry),
        "geometry_corr_threshold": float(geometry_corr_threshold),
        "curvature_normal_spearman": float(cn_spearman),
        "correlations": correlations,
    }
    return rank_unit(score), neighbor_idx, parts, diagnostics


def grouped_anchor_indices(
    points: np.ndarray,
    score: np.ndarray,
    candidate_mask: np.ndarray,
    resolution: int,
    prefer: str,
) -> np.ndarray:
    candidates = np.flatnonzero(candidate_mask)
    if len(candidates) == 0:
        return np.empty(0, dtype=np.int32)

    ids = voxel_ids(points, resolution)
    if prefer == "high":
        order = candidates[np.lexsort((-score[candidates], ids[candidates]))]
    elif prefer == "low":
        order = candidates[np.lexsort((score[candidates], ids[candidates]))]
    else:
        raise ValueError(f"unknown anchor preference: {prefer}")

    anchors = []
    seen = set()
    for index in order:
        voxel = int(ids[index])
        if voxel in seen:
            continue
        anchors.append(int(index))
        seen.add(voxel)
    return np.array(anchors, dtype=np.int32)


def select_geohard_sparse_indices(
    points: np.ndarray,
    score: np.ndarray,
    target_points: int,
    hard_region_ratio: float,
    detail_anchor_ratio: float,
    min_detail_anchors: int,
    support_resolution: int,
    detail_resolution: int,
    gamma: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    n = len(points)
    target_points = min(max(1, target_points), n)
    if target_points == n:
        return np.arange(n, dtype=np.int32), {"mode": "identity"}

    gamma = float(np.clip(gamma, 0.0, 1.0))
    hard_region_ratio = float(np.clip(hard_region_ratio, 0.0, 1.0))
    threshold = np.quantile(score, max(0.0, min(1.0, 1.0 - hard_region_ratio)))
    hard_mask = score >= threshold

    protected_kind = np.zeros(n, dtype=np.int8)

    support = grouped_anchor_indices(
        points=points,
        score=score,
        candidate_mask=np.ones(n, dtype=bool),
        resolution=support_resolution,
        prefer="low",
    )
    protected_kind[support] = np.maximum(protected_kind[support], 1)

    detail_candidates = grouped_anchor_indices(
        points=points,
        score=score,
        candidate_mask=hard_mask,
        resolution=detail_resolution,
        prefer="high",
    )
    wanted_detail = max(min_detail_anchors, int(math.ceil(hard_mask.sum() * detail_anchor_ratio)))
    wanted_detail = min(wanted_detail, len(detail_candidates), target_points)
    detail_anchors = detail_candidates[np.argsort(-score[detail_candidates])[:wanted_detail]]
    protected_kind[detail_anchors] = np.maximum(protected_kind[detail_anchors], 2)

    keep = np.ones(n, dtype=bool)
    random_priority = rng.random(n)
    delete_priority = gamma * score + (1.0 - gamma) * random_priority
    delete_priority += rng.random(n) * 1e-9
    delete_order = np.argsort(-delete_priority)

    remaining = n
    for index in delete_order:
        if remaining <= target_points:
            break
        if protected_kind[index] > 0:
            continue
        keep[index] = False
        remaining -= 1

    if remaining > target_points:
        for index in delete_order:
            if remaining <= target_points:
                break
            if not keep[index] or protected_kind[index] == 2:
                continue
            keep[index] = False
            remaining -= 1

    if remaining > target_points:
        for index in delete_order:
            if remaining <= target_points:
                break
            if not keep[index]:
                continue
            keep[index] = False
            remaining -= 1

    selected = np.flatnonzero(keep).astype(np.int32)
    selected.sort()
    deleted_mask = ~keep

    meta = {
        "mode": "geohard_thinning",
        "gamma": gamma,
        "hard_region_ratio": hard_region_ratio,
        "num_support_anchors": int(len(support)),
        "num_detail_anchors": int(len(detail_anchors)),
        "hard_region_keep_ratio": float(keep[hard_mask].sum() / max(1, hard_mask.sum())),
        "mean_score_kept": float(score[selected].mean()) if len(selected) else 0.0,
        "mean_score_deleted": float(score[deleted_mask].mean()) if deleted_mask.any() else 0.0,
    }
    return selected, meta


def histogram_divergence(points: np.ndarray, selected: np.ndarray, resolutions: Iterable[int]) -> dict:
    out = {}
    selected_points = points[selected]
    for resolution in resolutions:
        ids_full = voxel_ids(points, resolution)
        ids_sparse = voxel_ids(selected_points, resolution)
        bins = resolution**3
        p = np.bincount(ids_full, minlength=bins).astype(np.float64) + 1e-6
        q = np.bincount(ids_sparse, minlength=bins).astype(np.float64) + 1e-6
        p /= p.sum()
        q /= q.sum()
        m = 0.5 * (p + q)
        kl = float(np.sum(p * np.log(p / q)))
        js = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
        out[str(resolution)] = {"kl": kl, "js": js}
    return out


def score_summary(values: np.ndarray, selected: np.ndarray) -> dict:
    keep = np.zeros(len(values), dtype=bool)
    keep[selected] = True
    deleted = ~keep
    return {
        "mean_kept": float(values[keep].mean()) if keep.any() else 0.0,
        "mean_deleted": float(values[deleted].mean()) if deleted.any() else 0.0,
        "p95": float(np.quantile(values, 0.95)) if len(values) else 0.0,
    }


def process_one(task: tuple[str, str, dict]) -> tuple[str, bool, str]:
    src_file_s, dst_file_s, cfg = task
    src_file = Path(src_file_s)
    dst_file = Path(dst_file_s)
    try:
        vertices, spec = read_ply_vertices(src_file)
        points = xyz_from_vertices(vertices)
        normals = normals_from_vertices(vertices)
        target = min(int(cfg["target_points"]), len(points))
        rng = np.random.default_rng(stable_seed(cfg["seed"], src_file_s))

        score, _, parts, diagnostics = compute_geohard_scores(
            points=points,
            normals=normals,
            k_neighbors=int(cfg["k_neighbors"]),
            curvature_weight=float(cfg["curvature_weight"]),
            normal_weight=float(cfg["normal_weight"]),
            density_weight=float(cfg["density_weight"]),
            smooth_lambda=float(cfg["smooth_lambda"]),
            auto_merge_geometry=bool(cfg["auto_merge_geometry"]),
            geometry_corr_threshold=float(cfg["geometry_corr_threshold"]),
        )
        selected, meta = select_geohard_sparse_indices(
            points=points,
            score=score,
            target_points=target,
            hard_region_ratio=float(cfg["hard_region_ratio"]),
            detail_anchor_ratio=float(cfg["detail_anchor_ratio"]),
            min_detail_anchors=int(cfg["min_detail_anchors"]),
            support_resolution=int(cfg["support_resolution"]),
            detail_resolution=int(cfg["detail_resolution"]),
            gamma=float(cfg["gamma"]),
            rng=rng,
        )

        write_ply_vertices(dst_file, vertices[selected], spec)

        if cfg["save_meta"]:
            meta.update(
                {
                    "source": str(src_file),
                    "target": str(dst_file),
                    "original_points": int(len(points)),
                    "target_points": int(target),
                    "weights": {
                        "curvature": float(cfg["curvature_weight"]),
                        "normal_variation": float(cfg["normal_weight"]),
                        "density_difficulty": float(cfg["density_weight"]),
                    },
                    "score_diagnostics": diagnostics,
                    "score_parts": {
                        "curvature": score_summary(parts["curvature"], selected),
                        "normal_variation": score_summary(parts["normal_variation"], selected),
                        "density_difficulty": score_summary(parts["density_difficulty"], selected),
                        "geometry_complexity": score_summary(parts["geometry_complexity"], selected),
                    },
                    "histogram_divergence": histogram_divergence(points, selected, cfg["report_resolutions"]),
                }
            )
            with dst_file.with_name("geohard_metadata.json").open("w", encoding="utf-8") as handle:
                json.dump(meta, handle, ensure_ascii=False, indent=2)
        return str(src_file), True, ""
    except Exception as exc:  # noqa: BLE001
        return str(src_file), False, repr(exc)


def load_pkl_records(pkl_path: Path) -> list[dict]:
    with pkl_path.open("rb") as handle:
        records = pickle.load(handle)

    if not isinstance(records, list):
        raise TypeError(f"Expected list[dict] in {pkl_path}, got {type(records)}")

    out = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Record {index} is not a dict: {type(record)}")
        if not record.get("gt_path"):
            raise KeyError(f"Record {index} does not contain gt_path")
        out.append(record)
    return out


def sample_name_from_record(record: dict, index: int) -> str:
    sample_name = record.get("sample_name")
    if sample_name:
        return str(sample_name)

    for key in ("input_path", "gt_path"):
        value = record.get(key)
        if value:
            path = Path(value)
            if len(path.parts) >= 2:
                return "_".join(path.parts[-3:-1]) if len(path.parts) >= 3 else path.parent.name
            return path.stem

    return f"sample_{index:06d}"


def path_relative_to_dataset(path: Path, dataset_root: Path) -> Path | None:
    try:
        return path.relative_to(dataset_root)
    except ValueError:
        pass

    try:
        return path.expanduser().resolve().relative_to(dataset_root.expanduser().resolve())
    except ValueError:
        return None


def relative_sample_dir_from_record(record: dict, index: int, source_dataset_root: Path) -> Path:
    for key in ("input_path", "gt_path"):
        value = record.get(key)
        if not value:
            continue
        rel = path_relative_to_dataset(Path(value), source_dataset_root)
        if rel is None:
            continue
        return rel.parent if rel.suffix else rel

    sample_name = sample_name_from_record(record, index)
    if "_" in sample_name:
        synset, model_id = sample_name.split("_", 1)
        if synset and model_id:
            return Path(synset) / model_id
    return Path(f"{index:06d}_{sample_name}")


def unique_pkl_path(output_dir: Path, requested_name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = Path(requested_name)
    if requested.suffix != ".pkl":
        requested = requested.with_suffix(".pkl")

    candidate = output_dir / requested.name
    if not candidate.exists():
        return candidate

    for suffix_id in range(1, 10000):
        next_candidate = output_dir / f"{candidate.stem}_{suffix_id:03d}{candidate.suffix}"
        if not next_candidate.exists():
            return next_candidate

    raise RuntimeError(f"Could not find a free pkl name under {output_dir}")


def infer_target_points(record: dict, cfg: dict) -> int:
    explicit_target = cfg.get("target_points")
    if explicit_target is not None:
        return int(explicit_target)

    for key in ("input_points", "input_points_num"):
        value = record.get(key)
        if value is not None:
            return int(value)

    raise KeyError("target_points is not set and record does not contain input_points")


def process_record(task: tuple[int, dict, str, str, dict]) -> tuple[int, bool, dict, str]:
    index, record, dst_input_s, dst_gt_s, cfg = task
    dst_input = Path(dst_input_s)
    dst_gt = Path(dst_gt_s)
    gt_file = Path(record["gt_path"])
    try:
        if not gt_file.exists():
            raise FileNotFoundError(f"GT file does not exist: {gt_file}")

        vertices, spec = read_ply_vertices(gt_file)
        points = xyz_from_vertices(vertices)
        normals = normals_from_vertices(vertices)
        target = min(max(1, infer_target_points(record, cfg)), len(points))

        seed = (int(cfg["seed"]) + int(index)) % (2**32)
        rng = np.random.default_rng(seed)

        score, _, parts, diagnostics = compute_geohard_scores(
            points=points,
            normals=normals,
            k_neighbors=int(cfg["k_neighbors"]),
            curvature_weight=float(cfg["curvature_weight"]),
            normal_weight=float(cfg["normal_weight"]),
            density_weight=float(cfg["density_weight"]),
            smooth_lambda=float(cfg["smooth_lambda"]),
            auto_merge_geometry=bool(cfg["auto_merge_geometry"]),
            geometry_corr_threshold=float(cfg["geometry_corr_threshold"]),
        )
        selected, meta = select_geohard_sparse_indices(
            points=points,
            score=score,
            target_points=target,
            hard_region_ratio=float(cfg["hard_region_ratio"]),
            detail_anchor_ratio=float(cfg["detail_anchor_ratio"]),
            min_detail_anchors=int(cfg["min_detail_anchors"]),
            support_resolution=int(cfg["support_resolution"]),
            detail_resolution=int(cfg["detail_resolution"]),
            gamma=float(cfg["gamma"]),
            rng=rng,
        )

        write_ply_vertices(dst_input, vertices[selected], spec)
        if cfg["copy_gt"]:
            dst_gt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(gt_file, dst_gt)
            out_gt_path = dst_gt
        else:
            out_gt_path = gt_file

        meta_path = None
        if cfg["save_meta"]:
            meta.update(
                {
                    "record_index": int(index),
                    "sample_name": sample_name_from_record(record, index),
                    "source_input": record.get("input_path", ""),
                    "source_gt": str(gt_file),
                    "target_input": str(dst_input),
                    "target_gt": str(out_gt_path),
                    "original_points": int(len(points)),
                    "target_points": int(target),
                    "weights": {
                        "curvature": float(cfg["curvature_weight"]),
                        "normal_variation": float(cfg["normal_weight"]),
                        "density_difficulty": float(cfg["density_weight"]),
                    },
                    "score_diagnostics": diagnostics,
                    "score_parts": {
                        "curvature": score_summary(parts["curvature"], selected),
                        "normal_variation": score_summary(parts["normal_variation"], selected),
                        "density_difficulty": score_summary(parts["density_difficulty"], selected),
                        "geometry_complexity": score_summary(parts["geometry_complexity"], selected),
                    },
                    "histogram_divergence": histogram_divergence(points, selected, cfg["report_resolutions"]),
                }
            )
            meta_path = dst_input.with_name("geohard_metadata.json")
            with meta_path.open("w", encoding="utf-8") as handle:
                json.dump(meta, handle, ensure_ascii=False, indent=2)

        out_record = dict(record)
        out_record.setdefault("sample_name", sample_name_from_record(record, index))
        out_record["source_input_path"] = record.get("input_path", "")
        out_record["source_gt_path"] = str(gt_file)
        out_record["input_path"] = str(dst_input)
        out_record["gt_path"] = str(out_gt_path)
        out_record["input_points"] = int(target)
        out_record["gt_points"] = int(len(points))
        if out_record.get("up_rate") is None and target > 0 and len(points) % target == 0:
            out_record["up_rate"] = int(len(points) // target)
        if meta_path is not None:
            out_record["geohard_metadata_path"] = str(meta_path)

        return index, True, out_record, ""
    except Exception as exc:  # noqa: BLE001
        failure_record = {
            "record_index": int(index),
            "sample_name": sample_name_from_record(record, index),
            "gt_path": str(gt_file),
        }
        return index, False, failure_record, repr(exc)


def copy_sidecar_files(src_root: Path, dst_root: Path) -> None:
    for path in src_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".ply" or path.name == ".DS_Store":
            continue
        rel = path.relative_to(src_root)
        target = dst_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def build_tasks(src_root: Path, dst_root: Path, cfg: dict, limit: int | None) -> list[tuple[str, str, dict]]:
    ply_files = sorted(src_root.rglob("*.ply"))
    if limit is not None:
        ply_files = ply_files[:limit]
    return [(str(path), str(dst_root / path.relative_to(src_root)), cfg) for path in ply_files]


def parse_resolutions(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("at least one resolution is required")
    if any(v <= 1 for v in values):
        raise argparse.ArgumentTypeError("voxel resolutions must be greater than 1")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate sparse point-cloud data with the GeoHard protocol from a base pkl or a PLY root."
    )
    parser.add_argument("--input-pkl", type=Path, default=DEFAULT_INPUT_PKL, help="Base train pkl used by the pkl-driven mode.")
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT, help="Root containing processed_data datasets.")
    parser.add_argument("--source-dataset-name", type=str, default=DEFAULT_SOURCE_DATASET_NAME, help="Existing processed dataset name used for relative path mapping.")
    parser.add_argument("--source-dataset-root", type=Path, default=None, help="Override source processed dataset root.")
    parser.add_argument("--hard-dataset-name", type=str, default=DEFAULT_GEOHARD_DATASET_NAME, help="New hard dataset directory name under --processed-root.")
    parser.add_argument("--hard-dataset-root", type=Path, default=None, help="Override hard dataset output root.")
    parser.add_argument("--pkl-output-dir", type=Path, default=DEFAULT_PKL_OUTPUT_DIR, help="Directory for the generated GeoHard pkl.")
    parser.add_argument("--output-pkl-name", type=str, default=DEFAULT_OUTPUT_PKL_NAME, help="Requested GeoHard pkl filename; a numeric suffix is added if it exists.")
    parser.add_argument("--no-copy-gt", action="store_true", help="Do not copy GT.ply into the hard dataset root; keep original gt_path in the pkl.")
    parser.add_argument("--src", type=Path, default=None, help="Legacy mode: source ShapeNet_PCS root.")
    parser.add_argument("--dst", type=Path, default=None, help="Legacy mode: destination dataset root.")
    parser.add_argument("--target-points", type=int, default=None, help="Sparse input size per point cloud. In pkl mode, defaults to each record's input_points.")
    parser.add_argument("--k-neighbors", type=int, default=24, help="Local neighborhood size for GeoHard scores.")
    parser.add_argument("--curvature-weight", type=float, default=0.50, help="Weight for local curvature.")
    parser.add_argument("--normal-weight", type=float, default=0.30, help="Weight for normal variation.")
    parser.add_argument("--density-weight", type=float, default=0.20, help="Weight for kNN density difficulty.")
    parser.add_argument(
        "--disable-auto-merge-geometry",
        action="store_true",
        help="Do not merge curvature and normal variation when they are highly correlated.",
    )
    parser.add_argument(
        "--geometry-corr-threshold",
        type=float,
        default=0.75,
        help="Spearman threshold for merging curvature and normal variation into geometry_complexity.",
    )
    parser.add_argument(
        "--gamma",
        "--difficulty",
        dest="gamma",
        type=float,
        default=1.0,
        help="GeoHard mixing coefficient gamma: 0=random thinning, 1=geometry-prioritized thinning.",
    )
    parser.add_argument(
        "--hard-region-ratio",
        "--top-ratio",
        dest="hard_region_ratio",
        type=float,
        default=0.25,
        help="GeoHard hard-region ratio r_h.",
    )
    parser.add_argument(
        "--detail-anchor-ratio",
        "--anchor-ratio",
        dest="detail_anchor_ratio",
        type=float,
        default=0.08,
        help="GeoHard detail/recovery-anchor ratio r_d.",
    )
    parser.add_argument("--min-detail-anchors", type=int, default=8, help="Minimum hard-region anchors per shape.")
    parser.add_argument("--support-resolution", type=int, default=8, help="Coarse voxel support anchor grid.")
    parser.add_argument("--detail-resolution", type=int, default=16, help="Voxel grid for hard-region anchors.")
    parser.add_argument("--smooth-lambda", type=float, default=0.25, help="kNN score smoothing strength.")
    parser.add_argument("--report-resolutions", type=parse_resolutions, default=(8, 16, 32), help="Metadata JS/KL resolutions.")
    parser.add_argument("--workers", type=int, default=max(1, min(cpu_count() - 1, 8)), help="Parallel worker count.")
    parser.add_argument("--seed", type=int, default=20260530, help="Random seed.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N PLY files for testing.")
    parser.add_argument("--save-meta", action="store_true", help="Save per-sample GeoHard metadata JSON.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing destination root.")
    return parser.parse_args()


def run_directory_mode(args: argparse.Namespace) -> int:
    src_root = args.src.expanduser().resolve()
    dst_root = args.dst.expanduser().resolve()

    if not src_root.exists():
        print(f"Source root does not exist: {src_root}", file=sys.stderr)
        return 2
    if dst_root.exists() and not args.overwrite:
        print(f"Destination already exists, pass --overwrite to continue: {dst_root}", file=sys.stderr)
        return 2
    dst_root.mkdir(parents=True, exist_ok=True)
    copy_sidecar_files(src_root, dst_root)

    cfg = {
        "target_points": args.target_points if args.target_points is not None else 2048,
        "k_neighbors": args.k_neighbors,
        "curvature_weight": args.curvature_weight,
        "normal_weight": args.normal_weight,
        "density_weight": args.density_weight,
        "auto_merge_geometry": not args.disable_auto_merge_geometry,
        "geometry_corr_threshold": args.geometry_corr_threshold,
        "gamma": args.gamma,
        "hard_region_ratio": args.hard_region_ratio,
        "detail_anchor_ratio": args.detail_anchor_ratio,
        "min_detail_anchors": args.min_detail_anchors,
        "support_resolution": args.support_resolution,
        "detail_resolution": args.detail_resolution,
        "smooth_lambda": args.smooth_lambda,
        "report_resolutions": args.report_resolutions,
        "seed": args.seed,
        "save_meta": args.save_meta,
    }

    readme = {
        "name": dst_root.name,
        "source": str(src_root),
        "method": "GeoHard simple hard sparse input generation",
        "principle": "hardness = rank-normalized curvature + normal_variation + density_difficulty",
        "notes": [
            "High GeoHard-score points are preferentially removed to create hard sparse inputs.",
            "Each score component is rank-normalized before weighting, because top-hard ordering matters most.",
            "If curvature and normal variation are highly correlated, they are merged into geometry_complexity before combining with density.",
            "Low-score coarse voxel anchors preserve global support.",
            "A small number of high-score detail anchors are retained so the task remains upsampling, not completion.",
            "The gamma parameter blends score-based deletion with random deletion.",
        ],
        "config": cfg,
    }
    with (dst_root / "GEOHARD_README.json").open("w", encoding="utf-8") as handle:
        json.dump(readme, handle, ensure_ascii=False, indent=2)

    tasks = build_tasks(src_root, dst_root, cfg, args.limit)
    total = len(tasks)
    print(f"Processing {total} PLY files -> {dst_root}")
    if total == 0:
        return 0

    failures: list[tuple[str, str]] = []
    done = 0
    if args.workers <= 1:
        iterator = map(process_one, tasks)
        for src_file, ok, message in iterator:
            done += 1
            if not ok:
                failures.append((src_file, message))
            if done == 1 or done % 100 == 0 or done == total:
                print(f"[{done}/{total}] failures={len(failures)}", flush=True)
    else:
        with Pool(processes=args.workers) as pool:
            for src_file, ok, message in pool.imap_unordered(process_one, tasks, chunksize=8):
                done += 1
                if not ok:
                    failures.append((src_file, message))
                if done == 1 or done % 100 == 0 or done == total:
                    print(f"[{done}/{total}] failures={len(failures)}", flush=True)

    if failures:
        fail_path = dst_root / "GEOHARD_FAILURES.json"
        with fail_path.open("w", encoding="utf-8") as handle:
            json.dump([{"file": f, "error": e} for f, e in failures], handle, ensure_ascii=False, indent=2)
        print(f"Completed with {len(failures)} failures. See {fail_path}", file=sys.stderr)
        return 1

    print("Completed successfully.")
    return 0


def run_pkl_mode(args: argparse.Namespace) -> int:
    input_pkl = args.input_pkl.expanduser().resolve()
    processed_root = args.processed_root.expanduser().resolve()
    source_dataset_root = (
        args.source_dataset_root.expanduser().resolve()
        if args.source_dataset_root is not None
        else processed_root / args.source_dataset_name
    )
    hard_root = (
        args.hard_dataset_root.expanduser().resolve()
        if args.hard_dataset_root is not None
        else processed_root / args.hard_dataset_name
    )
    pkl_output_dir = args.pkl_output_dir.expanduser().resolve()

    if not input_pkl.exists():
        print(f"Input pkl does not exist: {input_pkl}", file=sys.stderr)
        return 2
    if not source_dataset_root.exists():
        print(f"Source dataset root does not exist: {source_dataset_root}", file=sys.stderr)
        return 2
    if hard_root.exists() and any(hard_root.iterdir()) and not args.overwrite:
        print(f"Hard dataset root already exists, pass --overwrite to continue: {hard_root}", file=sys.stderr)
        return 2

    records = load_pkl_records(input_pkl)
    selected_records = records[: args.limit] if args.limit is not None else records
    if not selected_records:
        print("Input pkl has no records to process.", file=sys.stderr)
        return 2

    cfg = {
        "target_points": args.target_points,
        "k_neighbors": args.k_neighbors,
        "curvature_weight": args.curvature_weight,
        "normal_weight": args.normal_weight,
        "density_weight": args.density_weight,
        "auto_merge_geometry": not args.disable_auto_merge_geometry,
        "geometry_corr_threshold": args.geometry_corr_threshold,
        "gamma": args.gamma,
        "hard_region_ratio": args.hard_region_ratio,
        "detail_anchor_ratio": args.detail_anchor_ratio,
        "min_detail_anchors": args.min_detail_anchors,
        "support_resolution": args.support_resolution,
        "detail_resolution": args.detail_resolution,
        "smooth_lambda": args.smooth_lambda,
        "report_resolutions": args.report_resolutions,
        "seed": args.seed,
        "save_meta": args.save_meta,
        "copy_gt": not args.no_copy_gt,
    }

    hard_root.mkdir(parents=True, exist_ok=True)
    output_pkl = unique_pkl_path(pkl_output_dir, args.output_pkl_name)

    readme = {
        "name": hard_root.name,
        "source_pkl": str(input_pkl),
        "source_dataset_root": str(source_dataset_root),
        "method": "GeoHard simple hard sparse input generation from existing GT point clouds",
        "principle": "hardness = rank-normalized curvature + normal_variation + density_difficulty",
        "notes": [
            "Directory layout mirrors the source processed ShapeNet_PCS dataset.",
            "input.ply is regenerated from the GT point cloud using GeoHard thinning.",
            "GT.ply is copied from the base processed dataset unless --no-copy-gt is used.",
            "The generated pkl points input_path to the new GeoHard sparse input.",
        ],
        "output_pkl": str(output_pkl),
        "config": cfg,
    }
    with (hard_root / "GEOHARD_README.json").open("w", encoding="utf-8") as handle:
        json.dump(readme, handle, ensure_ascii=False, indent=2)

    tasks: list[tuple[int, dict, str, str, dict]] = []
    seen_inputs: set[Path] = set()
    for index, record in enumerate(selected_records):
        rel_dir = relative_sample_dir_from_record(record, index, source_dataset_root)
        dst_input = hard_root / rel_dir / "input.ply"
        dst_gt = hard_root / rel_dir / "GT.ply"
        if dst_input in seen_inputs:
            print(f"Duplicate hard output path inferred from pkl: {dst_input}", file=sys.stderr)
            return 2
        seen_inputs.add(dst_input)
        tasks.append((index, record, str(dst_input), str(dst_gt), cfg))

    total = len(tasks)
    print(f"Reading base pkl: {input_pkl}")
    print(f"Source dataset root: {source_dataset_root}")
    print(f"Writing GeoHard dataset: {hard_root}")
    print(f"Planned output pkl: {output_pkl}")
    print(f"Processing {total} records from GT point clouds")

    failures: list[dict] = []
    done = 0
    success_records: dict[int, dict] = {}
    if args.workers <= 1:
        iterator = map(process_record, tasks)
        for index, ok, payload, message in iterator:
            done += 1
            if ok:
                success_records[index] = payload
            else:
                payload["error"] = message
                failures.append(payload)
            if done == 1 or done % 100 == 0 or done == total:
                print(f"[{done}/{total}] failures={len(failures)}", flush=True)
    else:
        with Pool(processes=args.workers) as pool:
            for index, ok, payload, message in pool.imap_unordered(process_record, tasks, chunksize=8):
                done += 1
                if ok:
                    success_records[index] = payload
                else:
                    payload["error"] = message
                    failures.append(payload)
                if done == 1 or done % 100 == 0 or done == total:
                    print(f"[{done}/{total}] failures={len(failures)}", flush=True)

    if failures:
        fail_path = hard_root / "GEOHARD_FAILURES.json"
        with fail_path.open("w", encoding="utf-8") as handle:
            json.dump(failures, handle, ensure_ascii=False, indent=2)
        print(f"Completed with {len(failures)} failures. See {fail_path}", file=sys.stderr)
        return 1

    hard_records = [success_records[index] for index in sorted(success_records)]
    with output_pkl.open("wb") as handle:
        pickle.dump(hard_records, handle)

    print(f"Saved GeoHard pkl: {output_pkl}")
    print("Completed successfully.")
    return 0


def main() -> int:
    args = parse_args()
    if args.src is not None or args.dst is not None:
        if args.src is None or args.dst is None:
            print("Legacy directory mode requires both --src and --dst.", file=sys.stderr)
            return 2
        return run_directory_mode(args)
    return run_pkl_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())

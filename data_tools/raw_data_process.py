import os
import argparse
import csv
import pickle
import random
from pathlib import Path

import open3d as o3d
import numpy as np
from plyfile import PlyData, PlyElement
from tqdm import tqdm


def load_point_cloud_with_attributes(pcd_path):
    """
    读取 .ply 点云文件，并返回：
    1. Open3D PointCloud（用于 FPS 和 KDTree）
    2. xyz 点坐标
    3. normal 法向量（如果存在）
    4. label 语义标签（如果存在）
    """
    pcd_path = Path(pcd_path)

    ply = PlyData.read(str(pcd_path))
    vertex = ply["vertex"]
    names = vertex.data.dtype.names

    required_xyz = ("x", "y", "z")
    if not all(k in names for k in required_xyz):
        raise ValueError(f"{pcd_path} 中缺少 xyz 字段")

    points = np.vstack([
        vertex["x"],
        vertex["y"],
        vertex["z"]
    ]).T.astype(np.float32)

    if points.size == 0:
        raise ValueError(f"读取失败或空点云: {pcd_path}")

    labels = None
    if "label" in names:
        labels = np.asarray(vertex["label"]).astype(np.uint16)

    normals = None
    if all(k in names for k in ("nx", "ny", "nz")):
        normals = np.vstack([
            vertex["nx"],
            vertex["ny"],
            vertex["nz"]
        ]).T.astype(np.float32)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    if normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    return {
        "pcd": pcd,
        "points": points,
        "normals": normals,
        "labels": labels,
    }


def fps_sample_indices(pcd, original_points, num_points):
    """
    使用 Open3D 的 FPS 对点云采样，并返回对应到原始点云中的索引
    """
    n = len(original_points)
    if n < num_points:
        raise ValueError(f"点数不足: 当前 {n}，目标 {num_points}")

    sampled_pcd = pcd.farthest_point_down_sample(num_points)
    sampled_points = np.asarray(sampled_pcd.points)

    tree = o3d.geometry.KDTreeFlann(pcd)

    indices = []
    used = set()

    for p in sampled_points:
        k = min(8, n)
        _, idx, _ = tree.search_knn_vector_3d(p, k)

        chosen = None
        for candidate in idx:
            if candidate not in used:
                chosen = candidate
                break

        if chosen is None:
            chosen = idx[0]

        indices.append(chosen)
        used.add(chosen)

    indices = np.array(indices, dtype=np.int64)

    if len(indices) != num_points:
        raise RuntimeError(f"采样索引数量错误: {len(indices)} != {num_points}")

    return indices


def save_ply_by_indices(points, labels, indices, save_path, normals=None, text=False):
    """
    根据索引保存采样结果为 .ply 文件
    """
    sampled_points = points[indices]
    sampled_normals = normals[indices] if normals is not None else None

    dtype_list = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
    ]

    data_dict = {
        "x": sampled_points[:, 0].astype(np.float32),
        "y": sampled_points[:, 1].astype(np.float32),
        "z": sampled_points[:, 2].astype(np.float32),
    }

    if sampled_normals is not None:
        dtype_list.extend([
            ("nx", "f4"),
            ("ny", "f4"),
            ("nz", "f4"),
        ])
        data_dict["nx"] = sampled_normals[:, 0].astype(np.float32)
        data_dict["ny"] = sampled_normals[:, 1].astype(np.float32)
        data_dict["nz"] = sampled_normals[:, 2].astype(np.float32)

    if labels is not None:
        sampled_labels = labels[indices].astype(np.uint16)
        dtype_list.append(("label", "u2"))
        data_dict["label"] = sampled_labels

    vertex_data = np.empty(len(sampled_points), dtype=dtype_list)
    for name in vertex_data.dtype.names:
        vertex_data[name] = data_dict[name]

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    vertex_element = PlyElement.describe(vertex_data, "vertex")
    PlyData([vertex_element], text=text).write(str(save_path))

    return str(save_path)


def load_csv_mapping(csv_path):
    """
    读取 CSV，构建:
        {file_stem: {"text": text_description, "text_label": text_label}}
    其中 file_stem 不包含 .ply 后缀
    """
    mapping = {}

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)

        for row_idx, row in enumerate(reader, start=1):
            if not row:
                continue

            if len(row) < 2:
                print(f"[Warning] 第 {row_idx} 行列数不足 2，已跳过: {row}")
                continue

            file_name = row[0].strip()
            text_desc = row[1].strip()
            text_label = row[2].strip() if len(row) >= 3 else ""

            if file_name.endswith(".ply"):
                file_name = Path(file_name).stem

            if not file_name:
                print(f"[Warning] 第 {row_idx} 行文件名为空，已跳过")
                continue

            mapping[file_name] = {
                "text": text_desc,
                "text_label": text_label,
            }

    return mapping


def get_shapenet_sample_name(ply_path, raw_ply_dir):
    """
    ShapeNet_PCS 当前结构为:
        <category>/<model_id>/model_normalized.ply
    CSV 中对应键为:
        <category>_<model_id>
    """
    ply_path = Path(ply_path)
    raw_ply_dir = Path(raw_ply_dir)

    try:
        rel_path = ply_path.relative_to(raw_ply_dir)
    except ValueError:
        rel_path = ply_path

    parts = rel_path.parts
    if len(parts) >= 3:
        return f"{parts[0]}_{parts[1]}"
    if len(parts) >= 2:
        return f"{parts[0]}_{Path(parts[1]).stem}"
    return ply_path.stem


def get_processed_sample_dir(ply_path, raw_ply_dir, processed_root):
    """
    输出目录保留 ShapeNet_PCS 的目录结构。
    例如:
        raw/03001627/xxx/model_normalized.ply
    保存为:
        processed/03001627/xxx/input.ply
        processed/03001627/xxx/GT.ply
    """
    ply_path = Path(ply_path)
    raw_ply_dir = Path(raw_ply_dir)
    processed_root = Path(processed_root)

    try:
        rel_path = ply_path.relative_to(raw_ply_dir)
    except ValueError:
        rel_path = Path(ply_path.name)

    if rel_path.parent == Path("."):
        return processed_root / ply_path.stem
    return processed_root / rel_path.parent


def process_single_shapenet_ply(
    ply_path,
    raw_ply_dir,
    processed_root,
    input_pts_num=2048,
    up_rate=4,
    sample_name=None,
):
    """
    对单个 ShapeNet ply 执行嵌套 FPS：
    1) 从完整点云采样 gt_idx
    2) 再从 gt_idx 中采样 input_idx，保证 input_idx ⊂ gt_idx
    3) 保存 input ply 和 gt ply
    """
    ply_path = Path(ply_path)
    sample_name = sample_name or get_shapenet_sample_name(ply_path, raw_ply_dir)
    gt_pts_num = input_pts_num * up_rate

    data = load_point_cloud_with_attributes(ply_path)
    pcd = data["pcd"]
    points = data["points"]
    normals = data["normals"]
    labels = data["labels"]

    gt_idx = fps_sample_indices(pcd, points, gt_pts_num)

    gt_points = points[gt_idx]
    gt_sub_pcd = o3d.geometry.PointCloud()
    gt_sub_pcd.points = o3d.utility.Vector3dVector(gt_points.astype(np.float64))

    input_idx_in_gt = fps_sample_indices(gt_sub_pcd, gt_points, input_pts_num)
    input_idx = gt_idx[input_idx_in_gt]

    save_dir = get_processed_sample_dir(
        ply_path=ply_path,
        raw_ply_dir=raw_ply_dir,
        processed_root=processed_root
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    input_ply_path = save_dir / "input.ply"
    gt_ply_path = save_dir / "GT.ply"

    saved_input_ply = save_ply_by_indices(
        points=points,
        labels=labels,
        normals=normals,
        indices=input_idx,
        save_path=input_ply_path,
        text=False
    )

    saved_gt_ply = save_ply_by_indices(
        points=points,
        labels=labels,
        normals=normals,
        indices=gt_idx,
        save_path=gt_ply_path,
        text=False
    )

    return {
        "sample_name": sample_name,
        "input_path": str(saved_input_ply),
        "gt_path": str(saved_gt_ply),
        "input_points": input_pts_num,
        "gt_points": gt_pts_num,
        "up_rate": up_rate,
    }


def build_data_list_with_fps(raw_ply_dir, processed_ply_dir, csv_mapping, input_pts_num=2048, up_rate=4):
    """
    遍历原始 ply，先做 FPS 采样并保存，再构建:
        [
            {
                "input_path": "...",
                "gt_path": "...",
                "text": "...",
                "text_label": "..."
            },
            ...
        ]
    """
    data_list = []
    missing_text = []
    failed_files = []

    raw_ply_dir = Path(raw_ply_dir)
    processed_ply_dir = Path(processed_ply_dir)

    ply_files = sorted(raw_ply_dir.rglob("*.ply"))

    for ply_path in tqdm(ply_files, desc="Processing ShapeNet ply with nested FPS"):
        sample_name = get_shapenet_sample_name(ply_path, raw_ply_dir)

        if sample_name not in csv_mapping:
            missing_text.append(str(ply_path))
            continue

        text_record = csv_mapping[sample_name]
        text_desc = text_record.get("text", "")
        text_label = text_record.get("text_label", "")

        try:
            result = process_single_shapenet_ply(
                ply_path=ply_path,
                raw_ply_dir=raw_ply_dir,
                processed_root=processed_ply_dir,
                input_pts_num=input_pts_num,
                up_rate=up_rate,
                sample_name=sample_name
            )

            data_list.append({
                "input_path": result["input_path"],
                "gt_path": result["gt_path"],
                "text": text_desc,
                "text_label": text_label,
                "sample_name": result["sample_name"],
                "input_points": result["input_points"],
                "gt_points": result["gt_points"],
                "up_rate": result["up_rate"],
            })

        except Exception as e:
            failed_files.append({
                "file": str(ply_path),
                "error": str(e)
            })

    return data_list, missing_text, failed_files


def save_pkl(data, output_pkl_path):
    output_pkl_path = Path(output_pkl_path)
    output_pkl_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_pkl_path, "wb") as f:
        pickle.dump(data, f)

    print(f"[Info] PKL 已保存到: {output_pkl_path}")


def split_data_list(data_list, train_ratio=0.8, valid_ratio=0.1, test_ratio=0.1, split_seed=21):
    """
    按比例随机划分数据集，并保证 test 集接收取整后的剩余样本。
    """
    ratios = [train_ratio, valid_ratio, test_ratio]
    if any(r < 0 for r in ratios):
        raise ValueError(f"划分比例不能为负数: train={train_ratio}, valid={valid_ratio}, test={test_ratio}")

    ratio_sum = sum(ratios)
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"划分比例之和必须为 1.0，当前为 {ratio_sum}")

    shuffled_data = list(data_list)
    rng = random.Random(split_seed)
    rng.shuffle(shuffled_data)

    total_count = len(shuffled_data)
    train_count = int(total_count * train_ratio)
    valid_count = int(total_count * valid_ratio)

    train_list = shuffled_data[:train_count]
    valid_list = shuffled_data[train_count:train_count + valid_count]
    test_list = shuffled_data[train_count + valid_count:]

    return train_list, valid_list, test_list


def main():
    parser = argparse.ArgumentParser(description="Process ShapeNet .ply files and build pkl dataset.")
    parser.add_argument("--data-root", type=str, default="/mnt/scratch/dwdh0363/PUDM_Data", help="数据根目录（默认: /mnt/scratch/dwdh0363/PUDM_Data）")
    parser.add_argument("--raw-ply-dir", type=str, default=None, help="原始 .ply 目录，覆盖 --data-root 默认设置")
    parser.add_argument("--processed-ply-dir", type=str, default=None, help="保存处理后 .ply 的目录，覆盖 --data-root 默认设置")
    parser.add_argument("--csv-path", type=str, default=None, help="CSV 映射文件路径，覆盖 --data-root 默认设置")
    parser.add_argument("--output-dir", type=str, default=None, help="输出 pkl 目录，覆盖 --data-root 默认设置")
    parser.add_argument("--input-pts-num", type=int, default=512, help="输入点云的点数（默认: 512）")
    parser.add_argument("--up-rate", type=int, default=4, help="上采样率（默认: 4）")
    parser.add_argument("--train-ratio", type=float, default=0.95, help="训练集比例（默认: 0.95）")
    parser.add_argument("--valid-ratio", type=float, default=0.025, help="验证集比例（默认: 0.025）")
    parser.add_argument("--test-ratio", type=float, default=0.025, help="测试集比例（默认: 0.025）")
    parser.add_argument("--split-seed", type=int, default=21, help="数据划分随机种子（默认: 21）")

    args = parser.parse_args()

    data_root = args.data_root
    raw_ply_dir = args.raw_ply_dir or os.path.join(data_root, "raw_data/ShapeNet/ShapeNet_PCS")
    processed_ply_dir = args.processed_ply_dir or os.path.join(data_root, "processed_data/ShapeNet_PCS")
    csv_path = args.csv_path or os.path.join(data_root, "raw_data/ShapeNet/Cap3D_automated_ShapeNet.csv")
    output_dir = args.output_dir or os.path.join(data_root, "pkl_of_data")

    input_pts_num = args.input_pts_num
    up_rate = args.up_rate
    gt_pts_num = input_pts_num * up_rate

    output_pkl_path = os.path.join(output_dir, f"shapenet.pkl")
    train_pkl_path = os.path.join(output_dir, f"shapenet_train.pkl")
    valid_pkl_path = os.path.join(output_dir, f"shapenet_valid.pkl")
    test_pkl_path = os.path.join(output_dir, f"shapenet_test.pkl")

    print(f"[Info] 使用数据根目录: {data_root}")
    print(f"[Info] 原始 ply 目录: {raw_ply_dir}")
    print(f"[Info] 处理后 ply 保存到: {processed_ply_dir}")
    print(f"[Info] CSV 路径: {csv_path}")
    print(f"[Info] 输出目录: {output_dir}")
    print(f"[Info] 划分比例: train={args.train_ratio}, valid={args.valid_ratio}, test={args.test_ratio}, seed={args.split_seed}")

    csv_mapping = load_csv_mapping(csv_path)
    print(f"[Info] CSV 中读取到 {len(csv_mapping)} 条映射")

    data_list, missing_text, failed_files = build_data_list_with_fps(raw_ply_dir=raw_ply_dir, processed_ply_dir=processed_ply_dir, csv_mapping=csv_mapping, input_pts_num=input_pts_num, up_rate=up_rate)

    print(f"[Info] 成功处理并匹配到 {len(data_list)} 个样本")

    if missing_text:
        print(f"[Warning] 有 {len(missing_text)} 个 .ply 文件在 CSV 中没有找到对应描述")
        for p in missing_text[:10]:
            print("  未匹配:", p)

    if failed_files:
        print(f"[Warning] 有 {len(failed_files)} 个 .ply 文件处理失败")
        for item in failed_files[:10]:
            print(f"  失败文件: {item['file']}")
            print(f"  错误原因: {item['error']}")

    save_pkl(data_list, output_pkl_path)

    train_list, valid_list, test_list = split_data_list(
        data_list=data_list,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        split_seed=args.split_seed,
    )
    print(f"[Info] 数据划分数量: train={len(train_list)}, valid={len(valid_list)}, test={len(test_list)}")
    save_pkl(train_list, train_pkl_path)
    save_pkl(valid_list, valid_pkl_path)
    save_pkl(test_list, test_pkl_path)

    if data_list:
        print("[Info] 示例数据:")
        print(data_list[0])


if __name__ == "__main__":
    main()

import math
import random
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.utils.data as data
import transforms3d
from plyfile import PlyData


NORMAL_FIELDS = ("nx", "ny", "nz")


def normalize_point_cloud_pair(input_points, gt_points):
    """
    对 input / gt 做归一化：
    1. 以 input 的质心为中心
    2. 用 input 的最远距离归一化到单位球

    参数:
        input_points: np.ndarray, shape=(N, 3)
        gt_points: np.ndarray, shape=(M, 3)

    返回:
        norm_input_points: np.ndarray, shape=(N, 3)
        norm_gt_points: np.ndarray, shape=(M, 3)
        sample_radius: np.ndarray, shape=(1,)
    """
    input_centroid = np.mean(input_points, axis=0, keepdims=True)
    input_points = input_points - input_centroid

    furthest_distance = np.amax(np.sqrt(np.sum(input_points ** 2, axis=-1)), keepdims=True)

    furthest_distance = np.maximum(furthest_distance, 1e-12)
    sample_radius = furthest_distance.astype(np.float32)

    input_points = input_points / np.expand_dims(furthest_distance, axis=-1)
    gt_points = gt_points - input_centroid
    gt_points = gt_points / np.expand_dims(furthest_distance, axis=-1)

    return input_points.astype(np.float32), gt_points.astype(np.float32), sample_radius


def load_ply_points(ply_path, return_normals=False):
    """
    从 .ply 文件中读取点云坐标，可选读取法向量

    参数:
        ply_path: str 或 Path
        return_normals: 是否同时返回 nx/ny/nz

    返回:
        points: np.ndarray, shape=(N, 3), float32
        normals: np.ndarray, shape=(N, 3), float32, if return_normals=True
    """
    ply_path = Path(ply_path)
    if not ply_path.exists():
        raise FileNotFoundError(f"找不到 ply 文件: {ply_path}")

    ply = PlyData.read(str(ply_path))
    vertex = ply["vertex"]
    names = vertex.data.dtype.names

    required_xyz = ("x", "y", "z")
    if not all(k in names for k in required_xyz):
        raise ValueError(f"{ply_path} 中缺少 xyz 字段")

    points = np.vstack([vertex["x"], vertex["y"], vertex["z"]]).T.astype(np.float32)

    if points.size == 0:
        raise ValueError(f"空点云文件: {ply_path}")

    if return_normals:
        if not all(k in names for k in NORMAL_FIELDS):
            raise ValueError(f"{ply_path} 中缺少法向量字段 nx/ny/nz")
        normals = np.vstack([vertex["nx"], vertex["ny"], vertex["nz"]]).T.astype(np.float32)
        return points, normals

    return points


def load_records_from_pkl(pkl_file_path):
    """
    读取新的 pkl 索引文件

    pkl 格式应为:
    [
        {
            "sample_name": "...",
            "input_path": "...",
            "gt_path": "...",
            "input_points": 2048,
            "gt_points": 8192,
            "up_rate": 4,
        },
        ...
    ]

    返回:
        records: list[dict]
    """
    with open(pkl_file_path, "rb") as f:
        pkl_data = pickle.load(f)

    if not isinstance(pkl_data, list):
        raise TypeError(
            f"新的 pkl 应该是 list[dict] 格式，但当前类型为: {type(pkl_data)}"
        )

    valid_records = []
    for idx, record in enumerate(pkl_data):
        if not isinstance(record, dict):
            raise TypeError(f"第 {idx} 个元素不是 dict，而是 {type(record)}")

        if "input_path" not in record or "gt_path" not in record:
            raise KeyError(
                f"第 {idx} 个样本缺少 input_path 或 gt_path，当前键为: {list(record.keys())}"
            )

        valid_records.append(record)

    return valid_records


def get_record_paths(record):
    input_path = record.get("input_path")
    gt_path = record.get("gt_path")

    if input_path is None or gt_path is None:
        raise KeyError(
            f"样本缺少输入或 GT 路径，当前键为: {list(record.keys())}"
        )

    return input_path, gt_path


def get_record_sample_name(record):
    sample_name = record.get("sample_name")
    if sample_name:
        return sample_name

    input_path = record.get("input_path")
    if input_path:
        return Path(input_path).stem

    return ""


def transform_normals(normals, transform_mat):
    normals = np.dot(normals[:, :3], transform_mat.T)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    return (normals / norm).astype(np.float32)


def augment_point_cloud(input_points, gt_points, input_normals=None, gt_normals=None, pc_augm_scale=1.05, pc_augm_rot=True, pc_rot_scale=45, pc_augm_mirror_prob=0.2, translation_magnitude=0.02, pc_augm_jitter=False):
    """
    数据增强，仅对坐标做变换：
    - scale
    - rotation (绕 y 轴)
    - mirror
    - translation
    - optional jitter

    参数:
        input_points: np.ndarray, shape=(N, 3)
        gt_points: np.ndarray, shape=(M, 3)

    返回:
        input_points, gt_points
    """
    transform_mat = transforms3d.zooms.zfdir2mat(1)

    if pc_augm_scale > 1:
        scale_factor = random.uniform(1 / pc_augm_scale, pc_augm_scale)
        transform_mat = np.dot(transforms3d.zooms.zfdir2mat(scale_factor), transform_mat)

    if pc_augm_rot:
        rot_scale = pc_rot_scale
        if rot_scale > 0:
            angle = random.uniform(-math.pi, math.pi) * rot_scale / 180.0
            transform_mat = np.dot(transforms3d.axangles.axangle2mat([0, 1, 0], angle), transform_mat)

    if pc_augm_mirror_prob > 0:
        if random.random() < pc_augm_mirror_prob / 2:
            transform_mat = np.dot(transforms3d.zooms.zfdir2mat(-1, [1, 0, 0]), transform_mat)
        if random.random() < pc_augm_mirror_prob / 2:
            transform_mat = np.dot(transforms3d.zooms.zfdir2mat(-1, [0, 0, 1]), transform_mat)

    translation_sigma = max(pc_augm_scale, 1) * translation_magnitude
    noise = None
    if translation_sigma > 0:
        noise = np.random.normal(scale=translation_sigma, size=(1, 3)).astype(np.float32)

    input_points[:, :3] = np.dot(input_points[:, :3], transform_mat.T)
    gt_points[:, :3] = np.dot(gt_points[:, :3], transform_mat.T)

    if input_normals is not None:
        input_normals = transform_normals(input_normals, transform_mat)
    if gt_normals is not None:
        gt_normals = transform_normals(gt_normals, transform_mat)

    if noise is not None:
        input_points[:, :3] = input_points[:, :3] + noise
        gt_points[:, :3] = gt_points[:, :3] + noise

    if pc_augm_jitter:
        sigma = 0.02
        input_points = input_points + sigma * np.random.randn(*input_points.shape).astype(np.float32)

    input_points = input_points.astype(np.float32)
    gt_points = gt_points.astype(np.float32)

    if input_normals is not None or gt_normals is not None:
        return input_points, gt_points, input_normals, gt_normals

    return input_points, gt_points


class DatasetTrain(data.Dataset):
    """
    训练数据集：
    - 读取 pkl 中的 input_path / gt_path
    - 加载 xyz 和 nx/ny/nz
    - 对 xyz 做归一化、增强
    - 对 normals 做与增强一致的方向变换

    返回 dict，字段如下：
        {
            "input_points": Tensor(N, 3),
            "gt_points": Tensor(M, 3),
            "input_normals": Tensor(N, 3),
            "gt_normals": Tensor(M, 3),
            "sample_radius": Tensor(1),

            "sample_name": str,
            "up_rate": int or None,
            "input_points_num": int or None,
            "gt_points_num": int or None,
        }
    """
    def __init__(self, args):
        super(DatasetTrain, self).__init__()
        self.args = args

        self.pkl_file_path = getattr(args, "train_pkl_path", None) or getattr(args, "pkl_file_path", None)
        if self.pkl_file_path is None:
            raise ValueError("DatasetTrain requires args.train_pkl_path or args.pkl_file_path")
        self.records = load_records_from_pkl(pkl_file_path=self.pkl_file_path)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        input_path, gt_path = get_record_paths(record)
        input_points, input_normals = load_ply_points(input_path, return_normals=True)
        gt_points, gt_normals = load_ply_points(gt_path, return_normals=True)
        input_points = input_points.copy()
        gt_points = gt_points.copy()
        input_normals = input_normals.copy()
        gt_normals = gt_normals.copy()

        input_points, gt_points, sample_radius = normalize_point_cloud_pair(input_points, gt_points)

        input_points, gt_points, input_normals, gt_normals = augment_point_cloud(
            input_points=input_points,
            gt_points=gt_points,
            input_normals=input_normals,
            gt_normals=gt_normals,
            pc_augm_jitter=False
        )

        input_points = torch.from_numpy(input_points).float()
        gt_points = torch.from_numpy(gt_points).float()
        input_normals = torch.from_numpy(input_normals).float()
        gt_normals = torch.from_numpy(gt_normals).float()
        sample_radius = torch.from_numpy(sample_radius).float()

        return {
            "input_points": input_points,
            "gt_points": gt_points,
            "input_normals": input_normals,
            "gt_normals": gt_normals,
            "sample_radius": sample_radius,

            "sample_name": get_record_sample_name(record),
            "text": record.get("text", ""),
            "text_label": record.get("text_label", ""),
            "up_rate": record.get("up_rate", None),
            "input_points_num": record.get("input_points", None),
            "gt_points_num": record.get("gt_points", None),
        }


class DatasetValid(data.Dataset):
    """
    验证数据集：
    - 同样从 pkl 索引文件中读取 input_path / gt_path
    - 加载 xyz 和 nx/ny/nz
    - 默认不加噪
    - 默认不做增强
    - 默认也做与训练一致的归一化，保证输入分布一致

    返回 dict，字段如下：
        {
            "input_points": Tensor(N, 3),
            "gt_points": Tensor(M, 3),
            "input_normals": Tensor(N, 3),
            "gt_normals": Tensor(M, 3),
            "sample_radius": Tensor(1),

            "sample_name": str,
            "up_rate": int or None,
            "input_points_num": int or None,
            "gt_points_num": int or None,
        }
    """
    def __init__(self, args):
        super(DatasetValid, self).__init__()
        self.args = args

        self.pkl_file_path = getattr(args, "valid_pkl_path", None) or getattr(args, "pkl_file_path", None)
        if self.pkl_file_path is None:
            raise ValueError("DatasetValid requires args.valid_pkl_path or args.pkl_file_path")

        self.normalize = getattr(args, "valid_normalize", True)
        self.records = load_records_from_pkl(pkl_file_path=self.pkl_file_path)

        self.sample_names = [
            get_record_sample_name(item) or f"sample_{i}" for i, item in enumerate(self.records)
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        input_path, gt_path = get_record_paths(record)
        input_points, input_normals = load_ply_points(input_path, return_normals=True)
        gt_points, gt_normals = load_ply_points(gt_path, return_normals=True)
        input_points = input_points.copy()
        gt_points = gt_points.copy()
        input_normals = input_normals.copy()
        gt_normals = gt_normals.copy()

        if self.normalize:
            input_points, gt_points, sample_radius = normalize_point_cloud_pair(input_points, gt_points)
        else:
            sample_radius = np.ones((1,), dtype=np.float32)

        input_points = torch.from_numpy(input_points).float()
        gt_points = torch.from_numpy(gt_points).float()
        input_normals = torch.from_numpy(input_normals).float()
        gt_normals = torch.from_numpy(gt_normals).float()
        sample_radius = torch.from_numpy(sample_radius).float()

        return {
            "input_points": input_points,
            "gt_points": gt_points,
            "input_normals": input_normals,
            "gt_normals": gt_normals,
            "sample_radius": sample_radius,

            "sample_name": get_record_sample_name(record),
            "text": record.get("text", ""),
            "text_label": record.get("text_label", ""),
            "up_rate": record.get("up_rate", None),
            "input_points_num": record.get("input_points", None),
            "gt_points_num": record.get("gt_points", None),
        }


class DatasetTest(data.Dataset):
    """
    测试数据集：
    - 同样从 pkl 索引文件中读取 input_path / gt_path
    - 加载 xyz 和 nx/ny/nz
    - 默认不加噪
    - 默认不做增强
    - 默认也做与训练一致的归一化，保证输入分布一致
    """
    def __init__(self, args):
        super(DatasetTest, self).__init__()
        self.args = args

        self.pkl_file_path = getattr(args, "test_pkl_path", None) or getattr(args, "pkl_file_path", None)
        if self.pkl_file_path is None:
            raise ValueError("DatasetTest requires args.test_pkl_path or args.pkl_file_path")

        self.normalize = getattr(args, "test_normalize", True)
        self.records = load_records_from_pkl(pkl_file_path=self.pkl_file_path)

        self.sample_names = [
            get_record_sample_name(item) or f"sample_{i}" for i, item in enumerate(self.records)
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        input_path, gt_path = get_record_paths(record)
        input_points, input_normals = load_ply_points(input_path, return_normals=True)
        gt_points, gt_normals = load_ply_points(gt_path, return_normals=True)
        input_points = input_points.copy()
        gt_points = gt_points.copy()
        input_normals = input_normals.copy()
        gt_normals = gt_normals.copy()

        if self.normalize:
            input_points, gt_points, sample_radius = normalize_point_cloud_pair(input_points, gt_points)
        else:
            sample_radius = np.ones((1,), dtype=np.float32)

        input_points = torch.from_numpy(input_points).float()
        gt_points = torch.from_numpy(gt_points).float()
        input_normals = torch.from_numpy(input_normals).float()
        gt_normals = torch.from_numpy(gt_normals).float()
        sample_radius = torch.from_numpy(sample_radius).float()

        return {
            "input_points": input_points,
            "gt_points": gt_points,
            "input_normals": input_normals,
            "gt_normals": gt_normals,
            "sample_radius": sample_radius,

            "sample_name": get_record_sample_name(record),
            "text": record.get("text", ""),
            "text_label": record.get("text_label", ""),
            "up_rate": record.get("up_rate", None),
            "input_points_num": record.get("input_points", None),
            "gt_points_num": record.get("gt_points", None),
        }


if __name__ == "__main__":
    class Args:
        train_pkl_path = "/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_train.pkl"
        valid_pkl_path = "/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_valid.pkl"
        test_pkl_path = "/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_test.pkl"
        valid_normalize = True
        test_normalize = True

    args = Args()

    train_dataset = DatasetTrain(args)
    print(f"训练集长度: {len(train_dataset)}")

    first_train = train_dataset[0]
    print("训练样本字段:")
    for k, v in first_train.items():
        if torch.is_tensor(v):
            print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")

    valid_dataset = DatasetValid(args)
    print(f"\n验证集长度: {len(valid_dataset)}")

    first_valid = valid_dataset[0]
    print("验证样本字段:")
    for k, v in first_valid.items():
        if torch.is_tensor(v):
            print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")

    test_dataset = DatasetTest(args)
    print(f"\n测试集长度: {len(test_dataset)}")

    first_test = test_dataset[0]
    print("测试样本字段:")
    for k, v in first_test.items():
        if torch.is_tensor(v):
            print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}")
        else:
            print(f"  {k}: {v}")

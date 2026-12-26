import argparse
import pickle
import shutil
from pathlib import Path


DEFAULT_TEST_PKL = Path("/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet_test.pkl")
DEFAULT_OUTPUT_DIR = Path("/users/dwdh0363/Projects/AnchorFlowNet/example")


def load_records(pkl_path):
    pkl_path = Path(pkl_path)
    if not pkl_path.exists():
        raise FileNotFoundError(f"Test pkl does not exist: {pkl_path}")

    with pkl_path.open("rb") as f:
        records = pickle.load(f)

    if not isinstance(records, list):
        raise TypeError(f"Expected a list in {pkl_path}, but got {type(records)}")

    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Record {idx} should be a dict, but got {type(record)}")
        if "input_path" not in record or "gt_path" not in record:
            raise KeyError(f"Record {idx} is missing input_path or gt_path")

    return records


def record_sort_key(record):
    sample_name = record.get("sample_name")
    if sample_name:
        return str(sample_name)
    return Path(record["input_path"]).stem


def copy_sample(record, output_dir):
    sample_name = record_sort_key(record)
    input_path = Path(record["input_path"])
    gt_path = Path(record["gt_path"])

    if not input_path.exists():
        raise FileNotFoundError(f"Input point cloud does not exist: {input_path}")
    if not gt_path.exists():
        raise FileNotFoundError(f"GT point cloud does not exist: {gt_path}")

    output_input_path = output_dir / input_path.name
    output_gt_path = output_dir / gt_path.name
    shutil.copy2(input_path, output_input_path)
    shutil.copy2(gt_path, output_gt_path)

    copied_record = dict(record)
    copied_record["source_input_path"] = str(input_path)
    copied_record["source_gt_path"] = str(gt_path)
    copied_record["input_path"] = str(output_input_path)
    copied_record["gt_path"] = str(output_gt_path)
    copied_record["sample_name"] = sample_name
    return copied_record


def write_point_cloud_text_label_files(record):
    text_label = str(record.get("text_label", "")).strip()
    text_label = text_label.replace("\t", " ").replace("\n", " ")

    label_paths = []
    for path_key in ("input_path", "gt_path"):
        point_cloud_path = Path(record[path_key])
        label_path = point_cloud_path.with_suffix(".txt")
        label_path.write_text(f"{text_label}\n", encoding="utf-8")
        label_paths.append(label_path)

    return label_paths


def generate_examples(test_pkl, output_dir, count):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(test_pkl)
    selected_records = sorted(records, key=record_sort_key)[:count]

    if len(selected_records) < count:
        raise ValueError(f"Requested {count} examples, but only found {len(selected_records)} records")

    copied_records = [copy_sample(record, output_dir) for record in selected_records]
    for record in copied_records:
        write_point_cloud_text_label_files(record)
    return copied_records


def parse_args():
    parser = argparse.ArgumentParser(description="Create fixed example samples from the ShapeNet test split.")
    parser.add_argument("--test-pkl", default=str(DEFAULT_TEST_PKL), type=str, help="Path to shapenet_test.pkl")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), type=str, help="Directory to save examples")
    parser.add_argument("--count", default=3, type=int, help="Number of fixed examples to copy")
    return parser.parse_args()


def main():
    args = parse_args()
    copied_records = generate_examples(
        test_pkl=args.test_pkl,
        output_dir=args.output_dir,
        count=args.count,
    )

    print(f"Saved {len(copied_records)} fixed examples to: {args.output_dir}")
    for record in copied_records:
        print(f"- {record['sample_name']} ({record.get('text_label', '')})")


if __name__ == "__main__":
    main()

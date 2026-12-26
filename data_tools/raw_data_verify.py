import os
import argparse
import pickle
import json
import csv
import random
from collections import Counter
from pathlib import Path

from plyfile import PlyData


NORMAL_FIELDS = {'nx', 'ny', 'nz'}


def safe_read_ply(ply_path):
    try:
        ply = PlyData.read(str(ply_path))
        vertex = ply['vertex']
        names = vertex.data.dtype.names
        count = len(vertex.data)
        return {
            'ok': True,
            'count': count,
            'names': list(names),
        }
    except Exception as e:
        return {
            'ok': False,
            'error': str(e),
        }


def infer_sample_name_from_processed_path(ply_path):
    """
    新版 processed ShapeNet_PCS 结构:
        <processed_root>/<category>/<model_id>/input.ply
        <processed_root>/<category>/<model_id>/GT.ply
    对应 sample_name:
        <category>_<model_id>
    """
    ply_path = Path(ply_path)
    if len(ply_path.parents) < 2:
        return None
    model_id = ply_path.parent.name
    category = ply_path.parent.parent.name
    if not category or not model_id:
        return None
    return f'{category}_{model_id}'


def verify_ply_layout(entry, input_path, gt_path, require_normals=True, require_new_layout=True):
    problems = []
    sample_name = entry.get('sample_name', '')

    input_path = Path(input_path)
    gt_path = Path(gt_path)

    if require_new_layout:
        if input_path.name != 'input.ply':
            problems.append(f'input_name_mismatch:{input_path.name}!=input.ply')
        if gt_path.name != 'GT.ply':
            problems.append(f'gt_name_mismatch:{gt_path.name}!=GT.ply')
        if input_path.parent != gt_path.parent:
            problems.append('input_gt_parent_mismatch')

        inferred_sample_name = infer_sample_name_from_processed_path(input_path)
        if inferred_sample_name is None:
            problems.append('cannot_infer_sample_name_from_path')
        elif sample_name and inferred_sample_name != sample_name:
            problems.append(f'sample_name_path_mismatch:{sample_name}!={inferred_sample_name}')

    input_info = safe_read_ply(input_path)
    if not input_info['ok']:
        problems.append('input_read_error:' + input_info.get('error', ''))
    else:
        if input_info['count'] != int(entry.get('input_points', -1)):
            problems.append(f"input_count_mismatch:{input_info['count']}!={entry.get('input_points')}")
        if require_normals and not NORMAL_FIELDS.issubset(set(input_info['names'])):
            missing = sorted(NORMAL_FIELDS - set(input_info['names']))
            problems.append(f"input_missing_normals:{','.join(missing)}")

    gt_info = safe_read_ply(gt_path)
    if not gt_info['ok']:
        problems.append('gt_read_error:' + gt_info.get('error', ''))
    else:
        if gt_info['count'] != int(entry.get('gt_points', -1)):
            problems.append(f"gt_count_mismatch:{gt_info['count']}!={entry.get('gt_points')}")
        if require_normals and not NORMAL_FIELDS.issubset(set(gt_info['names'])):
            missing = sorted(NORMAL_FIELDS - set(gt_info['names']))
            problems.append(f"gt_missing_normals:{','.join(missing)}")

    return problems, input_info, gt_info


def verify_entry(entry, verbose=False, require_normals=True, require_new_layout=True):
    required_keys = ['input_path', 'gt_path', 'input_points', 'gt_points', 'sample_name']
    problems = []

    for k in required_keys:
        if k not in entry:
            problems.append(f"missing_field:{k}")

    input_path = entry.get('input_path')
    gt_path = entry.get('gt_path')

    input_info = None
    gt_info = None

    input_exists = input_path is not None and os.path.exists(input_path)
    gt_exists = gt_path is not None and os.path.exists(gt_path)

    if not input_exists:
        problems.append('input_missing')

    if not gt_exists:
        problems.append('gt_missing')

    if input_exists and gt_exists:
        layout_problems, input_info, gt_info = verify_ply_layout(
            entry=entry,
            input_path=input_path,
            gt_path=gt_path,
            require_normals=require_normals,
            require_new_layout=require_new_layout,
        )
        problems.extend(layout_problems)

    return {
        'sample_name': entry.get('sample_name', '<noname>'),
        'problems': problems,
        'input_info': input_info,
        'gt_info': gt_info,
        'text': entry.get('text', ''),
        'text_label': entry.get('text_label', ''),
    }


def load_csv_mapping(csv_path):
    mapping = {}

    with open(csv_path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)

        for row_idx, row in enumerate(reader, start=1):
            if not row or len(row) < 2:
                continue

            sample_name = row[0].strip()
            if sample_name.endswith('.ply'):
                sample_name = Path(sample_name).stem

            if not sample_name:
                continue

            mapping[sample_name] = {
                'text': row[1].strip(),
                'text_label': row[2].strip() if len(row) >= 3 else '',
                'row': row_idx,
            }

    return mapping


def random_csv_checks(data, csv_mapping, sample_count=1, seed=None):
    if sample_count <= 0 or not data:
        return []

    rng = random.Random(seed)
    indexed_data = list(enumerate(data, start=1))
    selected = rng.sample(indexed_data, min(sample_count, len(indexed_data)))

    checks = []
    for pkl_index, entry in selected:
        sample_name = entry.get('sample_name', '')
        csv_record = csv_mapping.get(sample_name)
        pkl_text = entry.get('text', '')
        pkl_text_label = entry.get('text_label', '')

        if csv_record is None:
            checks.append({
                'pkl_index': pkl_index,
                'sample_name': sample_name,
                'csv_found': False,
                'text_match': False,
                'text_label_match': False,
                'pkl_text': pkl_text,
                'pkl_text_label': pkl_text_label,
            })
            continue

        checks.append({
            'pkl_index': pkl_index,
            'sample_name': sample_name,
            'csv_found': True,
            'csv_row': csv_record['row'],
            'text_match': pkl_text == csv_record['text'],
            'text_label_match': pkl_text_label == csv_record['text_label'],
            'pkl_text': pkl_text,
            'csv_text': csv_record['text'],
            'pkl_text_label': pkl_text_label,
            'csv_text_label': csv_record['text_label'],
        })

    return checks


def print_random_csv_checks(checks):
    if not checks:
        return

    print('\n随机样本与 CSV 核对:')
    for item in checks:
        print(f"  pkl 序号: {item['pkl_index']}")
        print(f"  sample_name: {item['sample_name']}")

        if not item['csv_found']:
            print('  CSV 匹配: 未找到对应行')
            print(f"  pkl text_label: {item['pkl_text_label']}")
            print(f"  pkl text: {item['pkl_text']}")
            continue

        print(f"  CSV 行号: {item['csv_row']}")
        print(f"  text 是否一致: {'是' if item['text_match'] else '否'}")
        print(f"  text_label 是否一致: {'是' if item['text_label_match'] else '否'}")
        print(f"  pkl text_label: {item['pkl_text_label']}")
        print(f"  csv text_label: {item['csv_text_label']}")
        print(f"  pkl text: {item['pkl_text']}")
        print(f"  csv text: {item['csv_text']}")


def main():
    parser = argparse.ArgumentParser(description='Verify shapenet.pkl 内容及 raw_data_process_v1.py 产物完整性')
    parser.add_argument('--pkl-path', type=str, default='/mnt/scratch/dwdh0363/PUDM_Data/pkl_of_data/shapenet.pkl')
    parser.add_argument('--csv-path', type=str, default='/mnt/scratch/dwdh0363/PUDM_Data/raw_data/ShapeNet/Cap3D_automated_ShapeNet.csv')
    parser.add_argument('--limit', type=int, default=0, help='只检查前 N 个样本（0 为全部）')
    parser.add_argument('--report', type=str, default=None, help='可选：保存 JSON 报告到指定路径')
    parser.add_argument('--sample-errors', type=int, default=10, help='显示的问题样本上限')
    parser.add_argument('--random-samples', type=int, default=1, help='随机打印并核对的样本数（0 为不打印）')
    parser.add_argument('--seed', type=int, default=None, help='随机样本种子，便于复现')
    parser.add_argument('--skip-normal-check', action='store_true', help='跳过 nx/ny/nz 法向量字段检查')
    parser.add_argument('--skip-layout-check', action='store_true', help='跳过 input.ply/GT.ply 文件名和目录结构检查')
    args = parser.parse_args()

    pkl_path = Path(args.pkl_path)
    if not pkl_path.exists():
        print(f"[Error] PKL 文件不存在: {pkl_path}")
        return 2

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    if not isinstance(data, list):
        print(f"[Error] PKL 内容不是列表 (len={len(data) if hasattr(data,'__len__') else 'NA'})")
        return 3

    total = len(data)
    limit = args.limit if args.limit > 0 else total
    checked_data = data[:limit]

    results = []
    summary_counter = Counter()
    for i, entry in enumerate(checked_data, start=1):
        res = verify_entry(
            entry,
            require_normals=not args.skip_normal_check,
            require_new_layout=not args.skip_layout_check,
        )
        results.append(res)
        if res['problems']:
            for p in res['problems']:
                summary_counter[p] += 1

    print('===== 验证摘要 =====')
    print(f'输入样本总数: {total}')
    print(f'实际检查样本数: {len(results)}')
    print('问题汇总:')
    if summary_counter:
        for k, v in summary_counter.most_common():
            print(f'  {k}: {v}')
    else:
        print('  未发现问题')

    print('\n文本描述统计:')
    text_missing = sum(1 for r in results if not r.get('text'))
    text_label_missing = sum(1 for r in results if not r.get('text_label'))
    print(f'  缺失 text: {text_missing}')
    print(f'  缺失 text_label: {text_label_missing}')

    csv_check_results = []
    if args.random_samples > 0:
        csv_path = Path(args.csv_path)
        if csv_path.exists():
            csv_mapping = load_csv_mapping(csv_path)
            csv_check_results = random_csv_checks(
                checked_data,
                csv_mapping,
                sample_count=args.random_samples,
                seed=args.seed,
            )
            print_random_csv_checks(csv_check_results)
        else:
            print(f'\n[Warning] CSV 文件不存在，跳过随机样本核对: {csv_path}')

    if summary_counter:
        print('\n部分问题样本示例:')
        shown = 0
        for r in results:
            if r['problems']:
                print(f"  {r['sample_name']}: {r['problems']}")
                shown += 1
                if shown >= args.sample_errors:
                    break

    report = {
        'pkl_path': str(pkl_path),
        'total': total,
        'checked': len(results),
        'problems': dict(summary_counter),
        'text_missing': text_missing,
        'text_label_missing': text_label_missing,
        'random_csv_checks': csv_check_results,
    }

    if args.report:
        outp = Path(args.report)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n[Info] 报告已保存到: {outp}")

    print('\n验证完成')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""
标定矩阵验证工具 — 用 C 矩阵从数据点的 dWl 计算预测力，与实测 dF 逐点对比。

直接使用 diagnose_experiment_v6.py 标定的离散数据点，无需时间对齐。

Usage:
    python validate_calibration_v2.py <calibration_matrix> <datapoints_dir>

Example:
    python validate_calibration_v2.py "E:/529test/数据点/calibration_matrices_v2.txt" "E:/529test/数据点"
"""

import csv, os, re, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

for fname in ['Microsoft YaHei', 'SimHei', 'SimSun']:
    try:
        fm.findfont(fname, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [fname, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        pass

def clean_name(name):
    """Strip (栅N) suffix for display."""
    return re.sub(r'\(栅\d\)', '', name)


def load_c_matrix(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        text = f.read()
    m = re.search(r"Directions:\s*(\[.*?\])", text)
    dir_labels_raw = eval(m.group(1)) if m else ['d1', 'd2', 'd3']
    dir_labels_clean = [clean_name(d) for d in dir_labels_raw]

    c_start = text.find('C (N/pm)')
    lines = text[c_start:].strip().split('\n')
    data_start = next(i for i, ln in enumerate(lines)
                      if ln.strip().startswith(('径向', '轴', 'd')))

    C_rows, n_fb = [], 0
    for i in range(len(dir_labels_raw)):
        vals = lines[data_start + i].split(':')[-1].strip().split()
        row = [0.0 if v == '~0' else float(v) for v in vals]
        C_rows.append(row)
        n_fb = max(n_fb, len(row))

    C = np.zeros((len(dir_labels_raw), n_fb))
    for i, row in enumerate(C_rows):
        for j, v in enumerate(row):
            C[i, j] = v
    return C, dir_labels_raw, dir_labels_clean, n_fb


def load_datapoints_from_dir(dirpath):
    """Load all per-file CSVs from a datapoints direction folder.
    Returns list of (dF_N, dWl_vector, filename, pair_id)."""
    points = []
    for fname in sorted(os.listdir(dirpath)):
        if not fname.endswith('.csv') or fname in ('all_pairs_master.csv', 'initial_states.csv', 'optimized_fit.csv'):
            continue
        path = os.path.join(dirpath, fname)
        with open(path, 'r', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                dF = float(row.get('dF_N', 0) or 0)
                dWl = []
                for fb in range(1, 4):  # FBG1-3
                    key = f'FBG{fb}_dWl_pm'
                    v = row.get(key, '') or '0'
                    dWl.append(float(v))
                points.append((dF, np.array(dWl), fname, int(row.get('pair', 0) or 0)))
    return points


def collect_all_datapoints(root_dir):
    """Find all direction subdirs and load datapoints from each."""
    skip = {'calibration_output', 'diagnostic_binning', 'diagnostic_v2', '角度力校核'}
    all_data = {}
    for dname in sorted(os.listdir(root_dir)):
        dpath = os.path.join(root_dir, dname)
        if dname in skip or not os.path.isdir(dpath):
            continue
        points = load_datapoints_from_dir(dpath)
        if points:
            all_data[dname] = points
            print(f"  {dname}: {len(points)} pairs")
    return all_data


def detect_load_direction(dir_name):
    """Map test direction to clean label matching C matrix columns."""
    cname = clean_name(dir_name)
    if 'x' in cname:
        return 'x'
    elif 'y' in cname:
        return 'y'
    else:
        return '轴'


def main():
    if len(sys.argv) < 3:
        print("Usage: python validate_calibration_v2.py <calibration_matrix> <datapoints_root>")
        print("\nExample:")
        print('  python validate_calibration_v2.py '
              '"E:/529test/数据点/calibration_matrices_v2.txt" '
              '"E:/529test/数据点"')
        sys.exit(1)

    calib_path, data_root = sys.argv[1], sys.argv[2]

    # ── Load calibration ──
    C, dir_labels_raw, dir_labels_clean, n_fb = load_c_matrix(calib_path)
    print(f"C matrix ({C.shape[0]} dirs, {C.shape[1]} FBGs)")
    print(f"  Directions: {dir_labels_clean}")

    # ── Load datapoints from all directions ──
    print(f"\nLoading datapoints from: {data_root}")
    all_data_raw = collect_all_datapoints(data_root)
    if not all_data_raw:
        print("No datapoints found")
        sys.exit(1)

    # Use clean names for display — only keep calibration-selected directions
    all_data_clean = {clean_name(k): v for k, v in all_data_raw.items()}
    all_data = {k: v for k, v in all_data_clean.items() if k in dir_labels_clean}
    dir_labels = dir_labels_clean
    if not all_data:
        print("No datapoints match calibration directions")
        sys.exit(1)

    # ── Predict forces for all points ──
    results = {}  # {dir_name: {dir_label: (dF_actual, F_pred, filename, pair)}}
    for dir_name, points in all_data.items():
        dir_results = {label: ([], [], []) for label in dir_labels}
        for dF, dWl, fname, pid in points:
            if len(dWl) < n_fb:
                continue
            F_pred = C @ dWl[:n_fb]  # predicted force vector (n_dirs)
            for j, label in enumerate(dir_labels):
                dir_results[label][0].append(dF)       # actual dF
                dir_results[label][1].append(F_pred[j])  # predicted F_j
                dir_results[label][2].append(f'{fname}:p{pid}')
        results[dir_name] = dir_results

    # ── Plot ──
    n_dirs = len(all_data)
    fig, axes = plt.subplots(n_dirs, len(dir_labels),
                             figsize=(5 * len(dir_labels), 4 * n_dirs))
    if n_dirs == 1:
        axes = axes.reshape(1, -1)
    if len(dir_labels) == 1:
        axes = axes.reshape(-1, 1)

    for i, (dir_name, dir_results) in enumerate(results.items()):
        load_type = detect_load_direction(dir_name)
        if load_type == 'x':
            test_label = 'Fx'
        elif load_type == 'y':
            test_label = 'Fy'
        else:
            test_label = 'Fz'

        for j, label in enumerate(dir_labels):
            ax = axes[i, j]
            dF_arr = np.array(dir_results[label][0])
            F_arr = np.array(dir_results[label][1])

            label_type = 'x' if 'x' in label.lower() else ('y' if 'y' in label.lower() else '轴')
            is_load = (load_type == label_type)

            if len(dF_arr) == 0:
                ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center')
                ax.set_title(f'{test_label} vs {label}', fontsize=10)
                continue

            # Blue points only
            ax.scatter(dF_arr, F_arr,
                      c='#2980B9', s=45, alpha=0.75, edgecolors='white',
                      linewidth=0.3, zorder=3)

            # Unity line on every subplot + manual axis range
            lim_min = min(dF_arr.min(), F_arr.min())
            lim_max = max(dF_arr.max(), F_arr.max())
            margin = (lim_max - lim_min) * 0.1 if lim_max != lim_min else 0.1
            ax.plot([lim_min - margin, lim_max + margin],
                   [lim_min - margin, lim_max + margin],
                   '--', color='gray', alpha=0.5, linewidth=1)
            ax.set_xlim(lim_min - margin, lim_max + margin)
            ax.set_ylim(lim_min - margin, lim_max + margin)

            # R²
            ss_res = np.sum((dF_arr - F_arr) ** 2)
            ss_tot = np.sum((dF_arr - np.mean(dF_arr)) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-15)

            # Single-line title
            title = f'{test_label} vs {label}  |  R2={r2:.3f}  |  n={len(dF_arr)}'
            if is_load:
                ax.set_facecolor('#FFF8E1')
                ax.set_title(title, fontsize=10, fontweight='bold', color='#BF360C')
            else:
                ax.set_title(title, fontsize=9, color='#666666')

            ax.set_xlabel('Actual dF (N)', fontsize=9)
            ax.set_ylabel('Predicted F (N)', fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25)
            ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3)
            ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3)

    fig.suptitle(f'Calibration Validation  |  C * dWl  vs  Actual dF\n'
                 f'Matrix: {", ".join(dir_labels)}  |  '
                 f'{n_dirs} test directions',
                 fontsize=12, fontweight='bold')

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == '__main__':
    main()

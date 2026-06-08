#!/usr/bin/env python3
"""
标定矩阵构建器 — 合并 fit_optimize 优化结果与 run.py 粗标定。

x/y 径向各有两个方向 (±方向)，自动选 R2 较高的那个方向。
轴向始终保留。

每个方向依次检测:
  1. 有 optimized_fit.csv -> 取 R2>0.3 且 |k|>10 的 FBG 使用优化斜率
  2. 无 optimized_fit.csv 或优化失败的 FBG -> 回退到 run.py 的 K 值
  3. 两者都没有的 FBG -> 留空

输出合并后的 K 矩阵 (pm/N) 和 C 矩阵 (N/pm)。

Usage:
    python build_calibration_v2.py <data_root> [--output <output_dir>]

Examples:
    python build_calibration_v2.py "E:/529test/数据点"
    python build_calibration_v2.py "E:/529test/数据点" --output "E:/529test/数据点/标定结果"
"""
import csv, os, re, sys
import numpy as np

MIN_R2 = 0.3
MIN_SLOPE = 10  # pm/N


def read_optimized_fit(path):
    """读取 fit_optimize 输出的 optimized_fit.csv。
    返回 ({fb: (k, r2)}, avg_r2) 只保留质量好的 FBG。avg_r2 为所有 FBG 的 R2 均值。"""
    if not os.path.isfile(path):
        return None, 0.0
    best = {}
    r2s = []
    with open(path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            fb = int(row['FBG'][3])
            k = float(row['k_pm_per_N'])
            r2 = float(row['R2'])
            r2s.append(r2)
            if r2 > MIN_R2 and abs(k) > MIN_SLOPE:
                best[fb] = (k, r2)
    r2s_clean = [r for r in r2s if np.isfinite(r)]
    avg_r2 = float(np.mean(r2s_clean)) if r2s_clean else 0.0
    return (best if best else None), avg_r2


def read_run_k_values(calib_path):
    """从 run.py 的 calibration_matrices.txt 提取 K 值。
    返回 {fb: k}。"""
    if not os.path.isfile(calib_path):
        return None
    k_dict = {}
    with open(calib_path, 'r', encoding='utf-8-sig') as f:
        inside = False
        for line in f:
            if 'K (pm/N)' in line:
                inside = True
                continue
            if inside:
                if line.strip() == '' or '---' in line:
                    break
                m = re.match(r'FBG\s*(\d+):\s+([-\d.]+)', line)
                if m:
                    fb = int(m.group(1))
                    k = float(m.group(2))
                    if abs(k) > MIN_SLOPE:
                        k_dict[fb] = k
    return k_dict if k_dict else None


def select_directions(all_dirs, root):
    """Group x/y radial directions and pick the one with higher avg R2 per axis.
    Returns list of selected direction names."""
    # Separate into groups
    x_dirs = [d for d in all_dirs if 'x' in d.lower()]
    y_dirs = [d for d in all_dirs if 'y' in d.lower()]
    other = [d for d in all_dirs if 'x' not in d.lower() and 'y' not in d.lower()]

    def dir_score(dname):
        """Read optimized_fit.csv and return the average R2 across FBGs."""
        opt_path = os.path.join(root, dname, 'optimized_fit.csv')
        _, avg_r2 = read_optimized_fit(opt_path)
        return avg_r2

    selected = []

    if x_dirs:
        scores = [(d, dir_score(d)) for d in x_dirs]
        best = max(scores, key=lambda s: s[1])
        print(f"  X directions: {scores} -> picked [{best[0]}] (avg R2={best[1]:.4f})")
        selected.append(best[0])
    else:
        selected.extend(x_dirs)

    if y_dirs:
        scores = [(d, dir_score(d)) for d in y_dirs]
        best = max(scores, key=lambda s: s[1])
        print(f"  Y directions: {scores} -> picked [{best[0]}] (avg R2={best[1]:.4f})")
        selected.append(best[0])
    else:
        selected.extend(y_dirs)

    # Always keep non-x/y directions (like 轴向)
    selected.extend(other)

    return sorted(selected)


def main():
    if len(sys.argv) < 2:
        print("Usage: python build_calibration_v2.py <data_root> [--output <output_dir>]")
        sys.exit(1)

    data_root = sys.argv[1]
    output_dir = data_root
    if '--output' in sys.argv:
        idx = sys.argv.index('--output')
        output_dir = sys.argv[idx + 1]

    if not os.path.isdir(data_root):
        print(f"Not a directory: {data_root}")
        sys.exit(1)

    all_dirs = sorted(
        [d for d in os.listdir(data_root)
         if os.path.isdir(os.path.join(data_root, d))
         and not d.startswith('.')
         and d not in ('calibration_output', 'diagnostic_binning', 'diagnostic_v2', '角度力校核')])

    print(f"Found {len(all_dirs)} direction(s): {all_dirs}")

    # Select best x/y radial direction per axis
    directions = select_directions(all_dirs, data_root)
    print(f"Selected directions for K matrix: {directions}\n")

    dir_k = {}       # {dir: {fb: k}}
    dir_source = {}  # {dir: {fb: 'optimized'|'run'}}
    optimized_count = 0
    run_count = 0

    for d in directions:
        dpath = os.path.join(data_root, d)
        opt_path = os.path.join(dpath, 'optimized_fit.csv')
        calib_path = os.path.join(dpath, 'calibration_matrices.txt')

        opt, _ = read_optimized_fit(opt_path)
        run = read_run_k_values(calib_path)

        if not opt and not run:
            continue

        dir_k[d] = {}
        dir_source[d] = {}

        # 1) 优先使用 fit_optimize 的优化值
        if opt:
            for fb, (k, _r2) in opt.items():
                dir_k[d][fb] = k
                dir_source[d][fb] = 'optimized'
                optimized_count += 1

        # 2) 优化缺失的 FBG 用 run.py 的值补充
        if run:
            for fb, k in run.items():
                if fb not in dir_k[d]:
                    dir_k[d][fb] = k
                    dir_source[d][fb] = 'run'
                    run_count += 1

    if not dir_k:
        print("No calibration data found in any direction.")
        sys.exit(1)

    print(f"Data root: {data_root}")
    print(f"K values used: {optimized_count} optimized + {run_count} run\n")

    # Build K matrix (n_fb × n_dirs, pm/N)
    all_fbs = sorted(set(fb for kd in dir_k.values() for fb in kd))
    dir_list = sorted(dir_k.keys())
    n_fb = max(all_fbs)
    n_dirs = len(dir_list)

    K = np.full((n_fb, n_dirs), np.nan)
    for j, d in enumerate(dir_list):
        for fb, k in dir_k[d].items():
            K[fb - 1, j] = k

    # C = pinv(K) — damped pseudo-inverse
    K_filled = np.nan_to_num(K, nan=0.0)
    try:
        C = np.linalg.pinv(K_filled, rcond=1e-3)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(K_filled, rcond=1e-2)

    # === Output ===
    print("=" * 70)
    print("K Matrix (pm/N): dWl = K @ F")
    print("-" * 70)
    hdr = f"{'':>10}" + ''.join(f'{d:>16}' for d in dir_list)
    print(hdr)
    for fb in range(n_fb):
        row = f"  FBG{fb+1}:  "
        for j in range(n_dirs):
            if np.isfinite(K[fb, j]):
                src = dir_source[dir_list[j]].get(fb + 1, '')
                mark = '*' if src == 'optimized' else '' if src == 'run' else ''
                row += f'{K[fb, j]:15.2f}{mark}'
            else:
                row += f'{"N/A":>16}'
        print(row)
    print("  * = fit_optimize optimized, others = run.py coarse")

    print(f"\n{'=' * 70}")
    print("C Matrix (N/pm): F = C @ dWl")
    print("-" * 70)
    fb_hdr = f"{'':>12}" + ''.join(f'FBG{fb+1:>14}' for fb in range(n_fb))
    print(fb_hdr)
    for j, d in enumerate(dir_list):
        row = f"  {d:<10}:  "
        for fb in range(n_fb):
            if abs(C[j, fb]) > 1e-8:
                row += f'{C[j, fb]:14.6f}'
            else:
                row += f'{"~0":>14}'
        print(row)

    # C @ K check
    CK = C @ K_filled
    print(f"\n{'=' * 70}")
    print("C@K check (diagnostic):")
    print("-" * 70)
    print(f"{'':>10}" + ''.join(f'{d:>16}' for d in dir_list))
    for j, d in enumerate(dir_list):
        row = f"  {d:<10}:  "
        for j2 in range(n_dirs):
            idx_used = [fb for fb in range(n_fb) if abs(K_filled[fb, j2]) > 1e-6]
            if idx_used:
                dot = sum(C[j, idx] * K_filled[idx, j2] for idx in idx_used)
                row += f'{dot:16.6f}'
            else:
                row += f'{"N/A":>16}'
        print(row)

    # Force resolution
    print(f"\n{'=' * 70}")
    print("Force resolution (1pm wavelength -> mN):")
    print("-" * 70)
    for j, d in enumerate(dir_list):
        print(f"\n  [{d}]")
        for fb in range(n_fb):
            k = K[fb, j]
            if np.isfinite(k) and abs(k) > 1:
                src = dir_source[d].get(fb + 1, '')
                mark = ' *' if src == 'optimized' else ''
                res = 1.0 / abs(k) * 1000  # mN
                print(f"    FBG{fb+1}: K={k:.1f} pm/N, 1pm->{res:.1f} mN{mark}")
            else:
                print(f"    FBG{fb+1}: no data")
        fb_ks = [K[fb, j] for fb in range(n_fb)
                 if np.isfinite(K[fb, j]) and abs(K[fb, j]) > 1]
        if fb_ks:
            combined = 1.0 / np.sqrt(sum(k**2 for k in fb_ks)) * 1000
            print(f"    combined: {combined:.1f} mN")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'calibration_matrices_v2.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("FBG Force Sensor Calibration (v2)\n")
        f.write(f"FBGs: {list(range(1, n_fb + 1))}, Directions: {dir_list}\n")
        f.write(f"Optimized: {optimized_count} values from fit_optimize\n")
        f.write(f"Coarse:    {run_count} values from run.py\n")
        f.write("=" * 70 + "\n\n")

        f.write("K (pm/N): dWl = K @ F\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'':>10}" + ''.join(f'{d:>16}' for d in dir_list) + "\n")
        for fb in range(n_fb):
            row = f"  FBG{fb+1}:  "
            for j in range(n_dirs):
                if np.isfinite(K[fb, j]):
                    src = dir_source[dir_list[j]].get(fb + 1, '')
                    mark = '*' if src == 'optimized' else ''
                    row += f'{K[fb, j]:15.2f}{mark}'
                else:
                    row += f'{"N/A":>16}'
            f.write(row + "\n")
        f.write("* = fit_optimize optimized\n\n")

        f.write("C (N/pm): F = C @ dWl\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'':>12}" + ''.join(f'FBG{fb+1:>14}' for fb in range(n_fb)) + "\n")
        for j, d in enumerate(dir_list):
            row = f"  {d:<10}:  "
            for fb in range(n_fb):
                if abs(C[j, fb]) > 1e-8:
                    row += f'{C[j, fb]:14.6f}'
                else:
                    row += f'{"~0":>14}'
            f.write(row + "\n")

    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()

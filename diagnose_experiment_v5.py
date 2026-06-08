#!/usr/bin/env python3
"""
Single-experiment raw data diagnostic viewer.
Detects force & wavelength plateaus directly from raw data, overlays them.
Interactive: click plateau regions to select/deselect.
Previously saved data points are shown as hollow markers for comparison.
Initial baseline detected from pre-first-step region (force & wavelength).

三种运行模式 / Three modes:
  1. 单文件交互: v5.py <csv> [--datapoints <dir>]
     → 弹出图像窗口，可点击阶梯切换选中，按 R 保存
  2. 单方向批量: v5.py --wl <dir> [--output <dir>]
     → 无窗口，遍历该方向全部 CSV，自动检测+保存，带进度条
  3. 全批量更新:  v5.py --batch <root> [--output <dir>]
     → 无窗口，自动发现全部方向文件夹，逐文件检测+保存，带进度条

Usage:
    python diagnose_experiment_v5.py <csv_path> [txt_path]
    python diagnose_experiment_v5.py <csv_path> [txt_path] --datapoints <dir>
    python diagnose_experiment_v5.py --wl <direction_dir> [--output <output_dir>]
    python diagnose_experiment_v5.py --batch <root_dir> [--output <output_dir>]

Examples:
    python diagnose_experiment_v5.py "E:/529test/径向-x(栅3)/20260529_143618.csv"
    python diagnose_experiment_v5.py "E:/529test/径向-x(栅3)/20260529_143618.csv" --datapoints "E:/529test/数据点/径向-x(栅3)"
    python diagnose_experiment_v5.py --wl "E:/529test/轴向" --output "E:/529test/数据点"
    python diagnose_experiment_v5.py --batch "E:/529test" --output "E:/529test/数据点"
"""

import csv, os, re, sys
import numpy as np
from datetime import datetime
from scipy.signal import find_peaks, medfilt as scipy_medfilt
from matplotlib.widgets import Button
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

for fname in ['Microsoft YaHei', 'SimHei', 'SimSun']:
    try:
        fm.findfont(fname, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [fname, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        continue

WL_COLORS = {1: '#e74c3c', 2: '#2ecc71', 3: '#3498db', 4: '#9b59b6'}
WL_LOADED_COLOR = '#90ee90'   # 淡绿色 — 波长加载阶梯
FORCE_LOADED_COLOR = '#888888'  # 灰色 — 力加载阶梯


def load_csv(path):
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        cols = {}
        for i, h in enumerate(header[1:], 1):
            for fb in range(1, 5):
                if f'CH{fb}-栅区1' in h:
                    cols[fb] = i
        times, raw = [], {fb: [] for fb in cols}
        for row in reader:
            t_str = row[0].split('\t')[-1]
            try:
                t = datetime.strptime(t_str, '%Y-%m-%d %H:%M:%S.%f')
            except ValueError:
                continue
            times.append(t)
            for fb, ci in cols.items():
                v = row[ci].strip() if ci < len(row) else '无信号'
                raw[fb].append(float(v) * 1000 if v not in ('无信号', '') else np.nan)
    sec = np.array([(t - times[0]).total_seconds() for t in times])
    wl_arrs, active = {}, []
    for fb in sorted(raw.keys()):
        arr = np.array(raw[fb])
        if np.isfinite(arr).any():
            wl_arrs[fb] = arr
            active.append(fb)
    return times, sec, wl_arrs, active


def load_txt(path):
    vals = []
    with open(path) as f:
        f.readline()
        for line in f:
            if '=' in line:
                try:
                    vals.append(float(line.split('=', 1)[1]))
                except ValueError:
                    continue
    return np.array(vals)


def find_txt(csv_path, search_dir=None):
    m = re.search(r'(\d{8}_\d{6})', os.path.basename(csv_path))
    if not m:
        return None
    csv_ts = datetime.strptime(m.group(1), '%Y%m%d_%H%M%S')
    if search_dir is None:
        search_dir = os.path.dirname(csv_path)
    best_txt, best_diff = None, 9999
    for root, dirs, files in os.walk(search_dir):
        for f in files:
            if not f.endswith('.txt'):
                continue
            m2 = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', f)
            if not m2:
                continue
            txt_ts = datetime.strptime(m2.group(1), '%Y-%m-%d_%H-%M-%S')
            diff = abs((csv_ts - txt_ts).total_seconds())
            if diff < best_diff:
                best_diff = diff
                best_txt = os.path.join(root, f)
    if best_txt and best_diff < 120:  # 120s 阈值防止匹配到相邻实验的 TXT
        return best_txt, best_diff
    return None, None


def load_saved_datapoints(dp_path):
    """读取之前保存的数据点 CSV，返回 list[dict] 或 None。"""
    if not os.path.isfile(dp_path):
        return None
    rows = []
    with open(dp_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            r = {
                'pair': int(row['pair']),
                'dF_N': float(row['dF_N']),
                'loaded_F_N': float(row['loaded_F_N']),
            }
            fp = row['loaded_f_post'].split('-')
            r['f_post_center'] = (float(fp[0]) + float(fp[1])) / 2
            wt = row['loaded_wl_t'].rstrip('s')
            if wt and wt != 'interpolated':  # run.py 用 'interpolated' 标记无波长数据的阶梯
                wp = wt.split('-')
                if len(wp) == 2:
                    r['wl_t_center'] = (float(wp[0]) + float(wp[1])) / 2
                else:
                    r['wl_t_center'] = None
            else:
                r['wl_t_center'] = None
            r['wl_means'] = {}
            for key, val in row.items():
                if key.startswith('FBG') and key.endswith('_loaded_pm'):
                    fb = int(key[3])
                    r['wl_means'][fb] = float(val) if val else np.nan
            rows.append(r)
    return rows


def detect_wavelength_plateaus(wl_dict, active_fbgs, seconds):
    """Detect loaded (valleys) and zero (peaks) wavelength states."""
    best_fb, best_range = None, 0
    for fb in active_fbgs:
        fv = wl_dict[fb][np.isfinite(wl_dict[fb])]
        r = np.max(fv) - np.min(fv) if len(fv) > 0 else 0
        if r > best_range:
            best_range = r
            best_fb = fb
    if best_fb is None or best_range < 5:
        return [], None

    arr = wl_dict[best_fb].copy()
    mask = np.isfinite(arr)
    if not mask.all():
        x = np.arange(len(arr))
        arr = np.interp(x, x[mask], arr[mask])

    k = min(51, len(arr) // 20)
    if k % 2 == 0:
        k += 1  # 中值滤波需要奇数窗口
    smoothed = scipy_medfilt(arr, kernel_size=k)

    min_distance = max(len(arr) // 30, 5)

    min_prominence = best_range * 0.08
    valleys, _ = find_peaks(-smoothed, prominence=min_prominence, distance=min_distance)
    peaks, _ = find_peaks(smoothed, prominence=min_prominence, distance=min_distance)

    if len(valleys) < 2 or len(peaks) < 2:
        return [], None

    def build_regions(extrema_indices, wl_values, etype):
        regions = []
        half_w = min_distance // 2
        for ei in extrema_indices:
            start, end = max(0, ei - half_w), min(len(wl_values) - 1, ei + half_w)
            seg = wl_values[start:end + 1]
            med = np.median(seg)
            for s in range(start, ei):
                if abs(wl_values[s] - med) < abs(wl_values[ei] - med) * 0.3:
                    start = s
                    break
            for e in range(end, ei, -1):
                if abs(wl_values[e] - med) < abs(wl_values[ei] - med) * 0.3:
                    end = e
                    break
            if end - start < 3:
                continue
            means = {}
            for fb in active_fbgs:
                seg_data = wl_dict[fb][start:min(end + 1, len(wl_dict[fb]))]
                valid = seg_data[np.isfinite(seg_data)]
                means[fb] = float(np.median(valid)) if len(valid) > 0 else np.nan
            regions.append({
                'type': etype,
                'wl_means': means,
                't_start': float(seconds[start]),
                't_end': float(seconds[min(end, len(seconds) - 1)]),
                'wl_idx': (start, min(end, len(seconds) - 1)),
                'primary_wl': float(wl_values[ei]),
            })
        return regions

    valley_regions = build_regions(valleys, smoothed, 'loaded')
    peak_regions = build_regions(peaks, smoothed, 'zero')
    all_regions = valley_regions + peak_regions
    all_regions.sort(key=lambda x: x['t_start'])
    return all_regions, best_fb


def detect_force_plateaus(force):
    """Detect zero and loaded force plateaus. Returns (regions, zeroing_idx)."""
    n = len(force)
    k = min(401, n // 20)
    if k % 2 == 0:
        k += 1
    fs = scipy_medfilt(force, kernel_size=k)

    zi = None
    # 找到力传感器归零时刻：之前为负（传感器受压），之后趋零
    for i in range(100, n - 500):
        if np.mean(fs[max(0, i - 200):i]) < -0.10 and abs(np.mean(fs[i:i + 300])) < 0.025:
            for j in range(i - 50, i + 100):
                if abs(fs[j]) < 0.025:
                    zi = j
                    break
            break
    if zi is None:
        for i in range(100, n):
            if abs(fs[i]) < 0.01:
                zi = i
                break
    if zi is None:
        return [], None

    fp = force[zi:]
    fsp = fs[zi:]
    np_ = len(fp)

    zth = 0.04
    is_z = np.abs(fsp) < zth
    is_l = fsp < -zth

    def contig(mask, ml=100):
        regs, in_r, start = [], False, 0
        for i in range(len(mask)):
            if mask[i] and not in_r:
                start = i
                in_r = True
            elif not mask[i] and in_r:
                if i - start >= ml:
                    regs.append((start, i))
                in_r = False
        if in_r and len(mask) - start >= ml:
            regs.append((start, len(mask)))
        return regs

    zregs = contig(is_z, ml=100)
    lregs = contig(is_l, ml=100)

    regions = []
    for rs, re in zregs:
        ms, me = rs + (re - rs) // 5, re - (re - rs) // 5
        regions.append({'type': 'zero', 'force_mean': float(np.mean(fp[ms:me])),
                        'f_post': (rs, re), 'f_mid': (ms, me)})
    for rs, re in lregs:
        ms, me = rs + (re - rs) // 5, re - (re - rs) // 5
        regions.append({'type': 'loaded', 'force_mean': float(np.mean(fp[ms:me])),
                        'f_post': (rs, re), 'f_mid': (ms, me)})
    regions.sort(key=lambda x: x['f_post'][0])
    return regions, zi


def detect_initial_baseline(f_loads, f_offset, zi, force, sec, wl_dict, active):
    """Detect baseline region BEFORE the first force step.
    Samples force and wavelength from the quiet region preceding the first loaded step.
    Returns (init_force, init_wl_dict, (t_start, t_end))."""
    if not f_loads:
        return None, {}, None

    t_first_step = f_loads[0]['f_post'][0] / 200.0 + f_offset

    # 基线取第一个阶梯前 80% 范围，避免靠近阶梯边缘的过渡区
    t_end = t_first_step * 0.8
    t_start = 0.0

    if t_end - t_start < 1.0:
        return None, {}, None

    # Force initial: median in baseline time window
    f_start_idx = int((t_start - f_offset) * 200.0 + zi)
    f_end_idx = int((t_end - f_offset) * 200.0 + zi)
    f_start_idx = max(0, f_start_idx)
    f_end_idx = min(len(force), f_end_idx)

    if f_end_idx - f_start_idx < 50:
        return None, {}, None

    init_force = float(np.median(force[f_start_idx:f_end_idx]))  # 中位数抗干扰优于均值

    # Wavelength initial
    init_wl = {}
    for fb in active:
        mask = (sec >= t_start) & (sec <= t_end) & np.isfinite(wl_dict[fb])
        if mask.sum() > 10:
            init_wl[fb] = float(np.median(wl_dict[fb][mask]))
        else:
            init_wl[fb] = np.nan

    return init_force, init_wl, (t_start, t_end)


def run_detection(csv_path, txt_path, verbose=True):
    """Full detection pipeline. Returns (pairs, init_force, init_wl, metadata)."""
    times, sec, wl_dict, active = load_csv(csv_path)
    force = load_txt(txt_path)
    name = os.path.basename(csv_path)

    f_regions, zi = detect_force_plateaus(force)
    f_loads = [r for r in f_regions if r['type'] == 'loaded']
    f_zeros = [r for r in f_regions if r['type'] == 'zero']

    wl_regions, best_fb = detect_wavelength_plateaus(wl_dict, active, sec)
    wl_loads = [r for r in wl_regions if r['type'] == 'loaded']
    wl_zeros = [r for r in wl_regions if r['type'] == 'zero']

    if verbose:
        print(f"  WL: {len(wl_loads)} loaded, {len(wl_zeros)} zero  (best FBG{best_fb if best_fb else '?'})")
        print(f"  F:  {len(f_loads)} loaded, {len(f_zeros)} zero  (zeroing@{zi})")

    f_offset = 0.0
    if f_loads and wl_loads:
        n_ref = min(3, len(f_loads), len(wl_loads))
        offsets = []
        for i in range(n_ref):
            fc = (f_loads[i]['f_post'][0] + f_loads[i]['f_post'][1]) / 2 / 200.0
            wc = (wl_loads[i]['t_start'] + wl_loads[i]['t_end']) / 2
            offsets.append(wc - fc)
        f_offset = float(np.median(offsets))
        if verbose:
            print(f"  Alignment offset (first {n_ref} steps median): {f_offset:.1f}s")

    n_pairs = min(len(f_loads), len(wl_loads))
    pairs = []
    used_wl = set()
    for i, fr in enumerate(f_loads[:n_pairs]):
        f_ctr = (fr['f_post'][0] + fr['f_post'][1]) / 2 / 200.0 + f_offset
        best_j, best_d = None, 999.0
        for j, wr in enumerate(wl_loads):
            if j in used_wl:
                continue
            w_ctr = (wr['t_start'] + wr['t_end']) / 2
            d = abs(w_ctr - f_ctr)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is not None and best_d < 5.0:  # 5s 最大容忍偏移，防止错误配对
            used_wl.add(best_j)
            pairs.append({'id': i + 1, 'f_region': fr, 'wl_region': wl_loads[best_j]})
        else:
            pairs.append({'id': i + 1, 'f_region': fr, 'wl_region': None})

    for i in range(len(pairs), len(f_loads)):
        pairs.append({'id': i + 1, 'f_region': f_loads[i], 'wl_region': None})

    unpaired_wl = [wr for j, wr in enumerate(wl_loads) if j not in used_wl]
    n_matched = sum(1 for p in pairs if p['wl_region'] is not None)
    if verbose:
        print(f"  {n_matched} steps paired, {len(unpaired_wl)} unpaired WL, "
              f"{len(f_loads) - n_matched} unpaired force")

    init_force, init_wl, init_bl = detect_initial_baseline(
        f_loads, f_offset, zi, force, sec, wl_dict, active)
    if init_force is None:
        init_force = f_zeros[0]['force_mean'] if f_zeros else 0.0
    if not init_wl and wl_zeros:
        init_wl = {fb: wl_zeros[0]['wl_means'].get(fb, np.nan) for fb in active}
    if verbose and init_bl:
        wl_info = ', '.join(f'FBG{fb}={init_wl[fb]:.1f}pm' for fb in active)
        print(f"  Initial baseline: {init_bl[0]:.1f}s–{init_bl[1]:.1f}s, "
              f"F={init_force:.3f}N, WL=[{wl_info}]")

    for p in pairs:
        fr = p['f_region']
        wr = p['wl_region']
        p['dF'] = round(fr['force_mean'] - init_force, 6)
        dWl_dict = {}
        if wr:
            for fb in active:
                lv = wr['wl_means'].get(fb, np.nan)
                iv = init_wl.get(fb, np.nan)
                dWl_dict[fb] = round(lv - iv, 2) if np.isfinite(lv) and np.isfinite(iv) else np.nan
        p['dWl'] = dWl_dict

    wl_zeros_sorted = sorted(wl_zeros, key=lambda z: z['t_start'])
    for i, p in enumerate(pairs):
        if i < len(wl_zeros_sorted):
            p['wl_zero'] = wl_zeros_sorted[i]
        else:
            p['wl_zero'] = None

    metadata = {
        'name': name, 'sec': sec, 'wl_dict': wl_dict, 'active': active,
        'force': force, 'zi': zi, 'f_offset': f_offset,
        'f_zeros': f_zeros, 'wl_zeros': wl_zeros,
        'f_loads': f_loads, 'wl_loads': wl_loads,
        'best_fb': best_fb, 'init_bl': init_bl,
    }
    return pairs, init_force, init_wl, metadata


def save_pairs_to_csv(pairs, init_force, init_wl, active, dp_path):
    """Save detected pairs to CSV (same format as run.py output)."""
    rows = []
    for p in pairs:
        zr = p.get('wl_zero')
        wl_t = f"{zr['t_start']:.1f}-{zr['t_end']:.1f}s" if zr else ''
        row = {
            'pair': p['id'],
            'dF_N': p['dF'],
            'loaded_F_N': round(p['f_region']['force_mean'], 6),
            'init_F_N': round(init_force, 6),
            'loaded_f_post': f"{p['f_region']['f_post'][0]}-{p['f_region']['f_post'][1]}",
            'loaded_wl_t': wl_t,
        }
        for fb in active:
            if zr:
                zv = zr['wl_means'].get(fb, np.nan)
                row[f'FBG{fb}_loaded_pm'] = round(zv, 2)
                row[f'FBG{fb}_dWl_pm'] = round(zv - init_wl.get(fb, np.nan), 2) if np.isfinite(zv) else ''
            else:
                row[f'FBG{fb}_loaded_pm'] = ''
                row[f'FBG{fb}_dWl_pm'] = ''
            row[f'FBG{fb}_init_pm'] = round(init_wl.get(fb, np.nan), 2)
        rows.append(row)

    keys = ['pair', 'dF_N', 'loaded_F_N', 'init_F_N', 'loaded_f_post', 'loaded_wl_t'] + \
           [f'FBG{fb}_{s}' for fb in active for s in ['loaded_pm', 'dWl_pm', 'init_pm']]

    os.makedirs(os.path.dirname(dp_path), exist_ok=True)
    try:
        with open(dp_path, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        return True, ""
    except PermissionError:  # Windows 下 Excel 打开 CSV 时会锁文件
        return False, "文件被占用"


def detect_direction_folders(root_dir, output_dir=None):
    """Find subdirectories with CSV files (potential direction folders)."""
    skip = {'calibration_output', 'diagnostic_binning', 'diagnostic_v2'}
    if output_dir:
        skip.add(os.path.basename(output_dir.rstrip('/\\')))
    directions = []
    for name in sorted(os.listdir(root_dir)):
        if name in skip:
            continue
        full = os.path.join(root_dir, name)
        if not os.path.isdir(full):
            continue
        if any(f.endswith('.csv') for f in os.listdir(full)):
            directions.append((name, full))
    return directions


def direction_update(data_dir, dir_name, output_root):
    """Non-interactive update: re-process all CSVs in ONE direction with v5 baseline."""
    out_dir = os.path.join(output_root, dir_name)
    csv_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    total = len(csv_files)
    print(f"\nDirection [{dir_name}]: {total} files -> {out_dir}\n")

    search_root = os.path.dirname(data_dir.rstrip('/\\'))
    ok, fail = 0, 0
    for idx, cf in enumerate(csv_files):
        csv_path = os.path.join(data_dir, cf)
        pct = (idx + 1) / total * 100
        bar_len = 40
        filled = int(bar_len * (idx + 1) / total)
        bar = '=' * filled + '-' * (bar_len - filled)
        print(f"\r[{bar}] {idx+1}/{total} ({pct:.0f}%)  {cf:<30}", end='', flush=True)

        txt_path = None
        for sr in [data_dir, search_root]:
            result, diff = find_txt(csv_path, sr)
            if result:
                txt_path = result
                break
        if not txt_path:
            fail += 1
            print(f"\n  FAILED {cf}: no TXT found")
            continue

        try:
            pairs, init_force, init_wl, metadata = run_detection(csv_path, txt_path, verbose=False)
            dp_path = os.path.join(out_dir, cf)
            success, err = save_pairs_to_csv(pairs, init_force, init_wl, metadata['active'], dp_path)
            if success:
                ok += 1
            else:
                fail += 1
                print(f"\n  FAILED {cf}: {err}")
        except Exception as e:
            fail += 1
            print(f"\n  FAILED {cf}: {e}")

    print(f"\n\nDone: {ok} OK, {fail} failed  ({total} total)")


def batch_update(root_dir, output_root):
    """Non-interactive batch update: re-process all CSVs with v5 baseline detection."""
    directions = detect_direction_folders(root_dir, output_dir=output_root)
    all_tasks = []
    for dir_name, dir_path in directions:
        out_dir = os.path.join(output_root, dir_name)
        csv_files = sorted([f for f in os.listdir(dir_path) if f.endswith('.csv')])
        for cf in csv_files:
            all_tasks.append((dir_name, os.path.join(dir_path, cf), out_dir))

    total = len(all_tasks)
    print(f"\nBatch update: {total} files across {len(directions)} directions\n")

    ok, fail = 0, 0
    for idx, (dir_name, csv_path, out_dir) in enumerate(all_tasks):
        name = os.path.basename(csv_path)
        pct = (idx + 1) / total * 100
        bar_len = 40
        filled = int(bar_len * (idx + 1) / total)
        bar = '=' * filled + '-' * (bar_len - filled)
        print(f"\r[{bar}] {idx+1}/{total} ({pct:.0f}%)  [{dir_name}] {name:<30}", end='', flush=True)

        txt_path = None
        for sr in [os.path.dirname(csv_path), root_dir]:
            result, diff = find_txt(csv_path, sr)
            if result:
                txt_path = result
                break
        if not txt_path:
            fail += 1
            print(f"\n  FAILED [{dir_name}] {name}: no TXT found")
            continue

        try:
            pairs, init_force, init_wl, metadata = run_detection(csv_path, txt_path, verbose=False)
            dp_path = os.path.join(out_dir, name)
            success, err = save_pairs_to_csv(pairs, init_force, init_wl, metadata['active'], dp_path)
            if success:
                ok += 1
            else:
                fail += 1
                print(f"\n  FAILED [{dir_name}] {name}: {err}")
        except Exception as e:
            fail += 1
            print(f"\n  FAILED [{dir_name}] {name}: {e}")

    print(f"\n\nDone: {ok} OK, {fail} failed  ({total} total)")


class DiagnoseViewer:
    """Interactive diagnostic viewer with left/right arrow keys to switch files."""

    def __init__(self, csv_dir, initial_csv=None, datapoints_dir=None):
        self.csv_dir = os.path.abspath(csv_dir)
        self.datapoints_dir = datapoints_dir

        self.csv_files = sorted([
            f for f in os.listdir(csv_dir)
            if f.endswith('.csv') and f not in ('all_pairs_master.csv', 'initial_states.csv')
        ])
        if not self.csv_files:
            print(f"No CSV files found in {csv_dir}")
            sys.exit(1)

        self.idx = 0
        if initial_csv:
            bn = os.path.basename(initial_csv)
            if bn in self.csv_files:
                self.idx = self.csv_files.index(bn)

        self.n = len(self.csv_files)
        self.pair_rects = {}
        self.selected = set()
        self.pairs = []
        self._init_force = 0.0
        self._init_wl = {}
        self._active = []

        self.fig = plt.figure(figsize=(20, 15))
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_motion)
        self._hover_text = None
        self._data_axes = []
        self._draw_current()
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
        print("Controls: </> or <-/-> = switch file  |  "
              "click shaded regions to toggle  |  R = save  |  Q = quit")

    def _set_btn_state(self):
        self.btn_prev.label.set_color('black' if self.idx > 0 else 'lightgray')
        self.btn_next.label.set_color('black' if self.idx < self.n - 1 else 'lightgray')

    def _draw_current(self):
        self.fig.clf()
        self._data_axes = []

        csv_name = self.csv_files[self.idx]
        csv_path = os.path.join(self.csv_dir, csv_name)

        # Find TXT
        txt_path = None
        for sr in [self.csv_dir, os.path.dirname(self.csv_dir.rstrip('/\\'))]:
            result, diff = find_txt(csv_path, sr)
            if result:
                txt_path = result
                break
        if txt_path is None:
            self.fig.text(0.5, 0.5, f'TXT not found for:\n{csv_name}',
                         ha='center', va='center', fontsize=14, color='red')
            self.fig.canvas.draw_idle()
            return

        # Load saved datapoints
        saved_dps = None
        dp_path = None
        if self.datapoints_dir:
            saved_dp_name = os.path.splitext(csv_name)[0] + '.csv'
            dp_path = os.path.join(self.datapoints_dir, saved_dp_name)
            saved_dps = load_saved_datapoints(dp_path)

        # Run detection
        times, sec, wl_dict, active = load_csv(csv_path)
        force = load_txt(txt_path)

        pairs, init_force, init_wl, meta = run_detection(csv_path, txt_path, verbose=False)

        print(f"[{self.idx+1}/{self.n}] {csv_name}  "
              f"| FBGs: {active}  | {sum(1 for p in pairs if p['wl_region'] is not None)}/{len(pairs)} paired")

        f_zeros = meta['f_zeros']; wl_zeros = meta['wl_zeros']
        f_loads = meta['f_loads']; wl_loads = meta['wl_loads']
        f_offset = meta['f_offset']; zi = meta['zi']
        init_bl = meta['init_bl']

        self.pairs = pairs
        self.selected = set(p['id'] for p in pairs)
        self._init_force = init_force
        self._init_wl = init_wl
        self._active = active

        n_matched = sum(1 for p in pairs if p['wl_region'] is not None)
        unpaired_f = [p['f_region'] for p in pairs if p['wl_region'] is None]

        t_force = (np.arange(len(force)) - zi) / 200.0 + f_offset
        def _ft(f_post_idx):
            return float(f_post_idx) / 200.0 + f_offset

        nrows = len(active) + 1
        title = f'[{self.idx+1}/{self.n}]  {csv_name}  —  {n_matched} steps paired'
        if saved_dps:
            title += f'  |  hollow = saved ({len(saved_dps)}pts)'
        self.fig.suptitle(title, fontsize=12, fontweight='bold')

        self.pair_rects = {p['id']: [] for p in pairs}

        wl_zero_intervals = sorted([(zr['t_start'], zr['t_end']) for zr in wl_zeros],
                                   key=lambda x: x[0])

        for row_idx, fb in enumerate(active):
            ax = self.fig.add_subplot(nrows, 1, row_idx + 1)
            self._data_axes.append(ax)
            arr = wl_dict[fb]; valid = np.isfinite(arr)

            if init_bl:
                ax.axvspan(init_bl[0], init_bl[1], alpha=0.10, color='#3498db', zorder=0)
            for zs, ze in wl_zero_intervals:
                ax.axvspan(zs, ze, alpha=0.12, color='#90ee90', zorder=0)
            for zr in wl_zeros:
                x = (zr['t_start'] + zr['t_end']) / 2
                y = zr['wl_means'].get(fb, np.nan)
                if np.isfinite(y):
                    ax.plot(x, y, '^', color=WL_COLORS[fb], markersize=8,
                           markeredgecolor='black', markeredgewidth=0.5, zorder=5)
                    if fb in init_wl and np.isfinite(init_wl[fb]):
                        dwl = y - init_wl[fb]
                        ax.annotate(f'{dwl:.0f}', (x, y), textcoords="offset points",
                                   xytext=(5, 8), fontsize=6, color=WL_COLORS[fb],
                                   fontweight='bold', alpha=0.8, zorder=7)

            ax.plot(sec[valid], arr[valid], '-', color=WL_COLORS[fb],
                   linewidth=0.8, alpha=0.85, zorder=3)

            if init_bl and fb in init_wl and np.isfinite(init_wl[fb]):
                bt = (init_bl[0] + init_bl[1]) / 2
                ax.axhline(init_wl[fb], color='#3498db', linestyle='--',
                          linewidth=1.0, alpha=0.5, zorder=2)
                ax.plot(bt, init_wl[fb], 'o', color='#3498db', markersize=10,
                       markeredgecolor='#2980b9', markeredgewidth=1.0, zorder=6,
                       markerfacecolor='none')

            if saved_dps:
                for sdp in saved_dps:
                    if sdp['wl_t_center'] is None: continue
                    y = sdp['wl_means'].get(fb, np.nan)
                    if not np.isfinite(y): continue
                    ax.plot(sdp['wl_t_center'], y, 'D', color=WL_COLORS[fb], markersize=11,
                           markeredgecolor='black', markeredgewidth=0.8, zorder=6,
                           markerfacecolor='none')

            rng = float(np.max(arr[valid]) - np.min(arr[valid])) if valid.sum() > 50 else 0
            mid = float((np.max(arr[valid]) + np.min(arr[valid])) / 2) if valid.sum() > 50 else 0
            if rng > 0:
                ax.set_ylim(mid - rng * 0.7, mid + rng * 0.7)
            ax.set_ylabel('WL (pm)', fontsize=9)
            ax.set_title(f'FBG{fb}  (range={rng:.0f}pm)', fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)

        # Force subplot
        ax_f = self.fig.add_subplot(nrows, 1, nrows)
        self._data_axes.append(ax_f)

        if init_bl:
            ax_f.axvspan(init_bl[0], init_bl[1], alpha=0.10, color='#3498db', zorder=0)

        for zr in f_zeros:
            ax_f.axvspan(_ft(zr['f_post'][0]), _ft(zr['f_post'][1]),
                        alpha=0.04, color='green', zorder=0)

        for p in pairs:
            fr = p['f_region']
            if fr is None: continue
            pid, t1, t2 = p['id'], _ft(fr['f_post'][0]), _ft(fr['f_post'][1])
            alpha = 0.25 if pid in self.selected else 0.08
            rect = ax_f.axvspan(t1, t2, alpha=alpha, color=FORCE_LOADED_COLOR,
                               zorder=0.5, picker=True)
            rect.pair_id = pid; rect.is_wl = False
            self.pair_rects[pid].append(rect)
            ax_f.annotate(str(pid), xy=((t1 + t2) / 2, ax_f.get_ylim()[0]),
                         fontsize=7, ha='center', va='top', color='#333333',
                         fontweight='bold', zorder=4)

        for fr in unpaired_f:
            ax_f.axvspan(_ft(fr['f_post'][0]), _ft(fr['f_post'][1]),
                        alpha=0.08, color='orange', zorder=0.5, hatch='//')

        ax_f.plot(t_force, force, '-', color='#2c3e50', linewidth=0.8, alpha=0.85, zorder=3)

        for p in pairs:
            fr = p['f_region']
            if fr is None: continue
            if p['id'] not in self.selected: continue
            x = _ft((fr['f_post'][0] + fr['f_post'][1]) / 2)
            y = fr['force_mean']
            marker = 'v' if fr['type'] == 'loaded' else '^'
            ax_f.plot(x, y, marker, color='#e74c3c', markersize=9,
                     markeredgecolor='black', markeredgewidth=0.5, zorder=5)
            if 'dF' in p:
                ax_f.annotate(f'{p["dF"]:.3f}', (x, y), textcoords="offset points",
                             xytext=(-10, -15), fontsize=6, color='#c0392b',
                             fontweight='bold', alpha=0.8, zorder=7)

        if init_bl and init_force is not None:
            bt = (init_bl[0] + init_bl[1]) / 2
            ax_f.axhline(init_force, color='#3498db', linestyle='--',
                        linewidth=1.0, alpha=0.5, zorder=2)
            ax_f.plot(bt, init_force, 'o', color='#3498db', markersize=11,
                     markeredgecolor='#2980b9', markeredgewidth=1.0, zorder=6,
                     markerfacecolor='none')

        if saved_dps:
            for sdp in saved_dps:
                ax_f.plot(_ft(sdp['f_post_center']), sdp['loaded_F_N'],
                         's', color='#e74c3c', markersize=11,
                         markeredgecolor='black', markeredgewidth=0.8, zorder=6,
                         markerfacecolor='none')

        fr = float(np.max(force) - np.min(force))
        ax_f.set_xlabel('Time (s)', fontsize=10)
        ax_f.set_ylabel('Force (N)', fontsize=10)
        ax_f.set_title(f'Force  (range={fr:.2f}N, {len(f_loads)} steps)',
                      fontsize=11, fontweight='bold')
        ax_f.grid(True, alpha=0.3)

        x_min, x_max = 0.0, sec[-1]
        for ax in self.fig.axes:
            ax.set_xlim(x_min, x_max)

        # Navigation buttons
        btn_h, btn_w, btn_y = 0.04, 0.04, 0.005
        self.btn_prev = Button(self.fig.add_axes([0.40, btn_y, btn_w, btn_h]), '<')
        self.btn_next = Button(self.fig.add_axes([0.46, btn_y, btn_w, btn_h]), '>')
        self.btn_prev.on_clicked(lambda e: self.prev_file())
        self.btn_next.on_clicked(lambda e: self.next_file())

        self.lbl_ax = self.fig.add_axes([0.51, btn_y, 0.08, btn_h])
        self.lbl_ax.axis('off')
        self.lbl_text = self.lbl_ax.text(
            0.5, 0.5, f'{self.idx+1}/{self.n}',
            transform=self.lbl_ax.transAxes, ha='center', va='center',
            fontsize=10, fontweight='bold')

        # Save button
        btn_save_ax = self.fig.add_axes([0.65, btn_y, 0.20, btn_h])
        self.btn_save = Button(btn_save_ax, u'保存 (R)',
                              color='#e74c3c', hovercolor='#c0392b')
        self.btn_save.label.set_color('white')
        self.btn_save.label.set_fontsize(9)
        self.btn_save.label.set_fontweight('bold')
        self.btn_save.on_clicked(lambda e: self._do_save())

        self.fig.text(0.5, 0.002,
            u'</> 切换文件  |  '
            u'点击灰色阶梯切换选中  |  '
            u'R 保存  |  Q 退出',
            ha='center', fontsize=9, color='gray')

        self._set_btn_state()
        self.fig.canvas.mpl_connect('pick_event', self._on_pick)
        self.fig.canvas.draw_idle()

    def next_file(self):
        if self.idx < self.n - 1:
            self.idx += 1
            self._draw_current()

    def prev_file(self):
        if self.idx > 0:
            self.idx -= 1
            self._draw_current()

    def _on_key(self, event):
        if event.key in ('right', 'n'):
            self.next_file()
        elif event.key in ('left', 'p'):
            self.prev_file()
        elif event.key == 'r':
            self._do_save()
        elif event.key in ('q', 'escape'):
            plt.close(self.fig)

    def _on_pick(self, event):
        rect = event.artist
        pid = getattr(rect, 'pair_id', None)
        if pid is None: return
        if pid in self.selected:
            self.selected.discard(pid)
        else:
            self.selected.add(pid)
        for r in self.pair_rects.get(pid, []):
            r.set_alpha(0.25 if pid in self.selected else 0.08)
        self.fig.canvas.draw_idle()

    def _on_motion(self, event):
        if self._hover_text is not None:
            try:
                self._hover_text.remove()
            except Exception:
                pass
            self._hover_text = None

        if event.inaxes not in self._data_axes:
            self.fig.canvas.draw_idle()
            return

        x, y = event.xdata, event.ydata
        if x is None or y is None:
            self.fig.canvas.draw_idle()
            return

        self._hover_text = event.inaxes.text(
            x, y, f' t={x:.2f}s\n y={y:.2f} ',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                      edgecolor="gray", alpha=0.9),
            fontsize=8, fontfamily='monospace',
            transform=event.inaxes.transData)
        self.fig.canvas.draw_idle()

    def _do_save(self):
        if not self.datapoints_dir:
            self.btn_save.label.set_text(u'无保存目录')
            self.fig.canvas.draw_idle()
            return
        kept = [p for p in self.pairs if p['id'] in self.selected]
        if not kept:
            self.btn_save.label.set_text(u'无数据可保存')
            self.fig.canvas.draw_idle()
            return
        csv_name = self.csv_files[self.idx]
        dp_path = os.path.join(self.datapoints_dir,
                               os.path.splitext(csv_name)[0] + '.csv')
        active = sorted(self._active)
        success, err = save_pairs_to_csv(kept, self._init_force, self._init_wl, active, dp_path)
        if success:
            self.btn_save.label.set_text(f'已保存 {len(kept)} 对')
        else:
            self.btn_save.label.set_text(u'文件被占用!')
        self.fig.canvas.draw_idle()

    def run(self):
        plt.show()


def main():
    datapoints_dir = None
    save_path = None
    batch_root = None
    output_root = None
    wl_dir = None
    args = list(sys.argv[1:])
    if '--batch' in args:
        idx = args.index('--batch')
        batch_root = args[idx + 1]
        args = args[:idx] + args[idx + 2:]
    if '--wl' in args:
        idx = args.index('--wl')
        wl_dir = args[idx + 1]
        args = args[:idx] + args[idx + 2:]
    if '--output' in args:
        idx = args.index('--output')
        output_root = args[idx + 1]
        args = args[:idx] + args[idx + 2:]
    if '--datapoints' in args:
        idx = args.index('--datapoints')
        datapoints_dir = args[idx + 1]
        args = args[:idx] + args[idx + 2:]
    if '--save' in args:
        idx = args.index('--save')
        save_path = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    # ---- batch mode (all directions) ----
    if batch_root:
        if not output_root:
            output_root = os.path.join(batch_root, '数据点')
        batch_update(batch_root, output_root)
        return

    # ---- single direction batch mode ----
    if wl_dir:
        if not output_root:
            parent = os.path.dirname(wl_dir.rstrip('/\\'))
            output_root = os.path.join(parent, '数据点') if os.path.isdir(os.path.join(parent, '数据点')) else wl_dir
        dir_name = os.path.basename(wl_dir.rstrip('/\\'))
        direction_update(wl_dir, dir_name, output_root)
        return

    if len(args) < 1:
        print("Usage: python diagnose_experiment_v5.py <csv_or_dir> [--datapoints <dir>]")
        print("       python diagnose_experiment_v5.py --wl <direction_dir> [--output <output_dir>]")
        print("       python diagnose_experiment_v5.py --batch <root_dir> [--output <output_dir>]")
        print()
        print("  ←/→ or ◀/▶: switch files  |  Click: toggle pairs  |  R: save  |  Q: quit")
        sys.exit(1)

    csv_path = args[0]

    if os.path.isdir(csv_path):
        csv_dir = csv_path
        initial_csv = None
    else:
        if not os.path.isfile(csv_path):
            print(f"Not found: {csv_path}")
            sys.exit(1)
        csv_dir = os.path.dirname(csv_path) or '.'
        initial_csv = csv_path

    viewer = DiagnoseViewer(csv_dir, initial_csv=initial_csv, datapoints_dir=datapoints_dir)
    viewer.run()


if __name__ == '__main__':
    main()

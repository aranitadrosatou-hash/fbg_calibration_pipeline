#!/usr/bin/env python3
"""
FBG Force Sensor Calibration Pipeline
======================================
End-to-end pipeline: raw CSV+TXT -> data points -> K/C calibration matrices.

三种运行模式:
  1. 全批量: run.py --batch <root_dir> --output <dir>
     → 自动发现全部方向文件夹，逐文件检测+配对标定，输出 K/C 矩阵
  2. 单方向: run.py --wl <dir> --label <name> --output <dir>
     → 处理一个方向的全部 CSV+TXT，输出 master 表和标定矩阵
  3. 建标定: run.py --calibrate <output_dir>
     → 从已有的 all_pairs_master.csv 重新计算 K/C 矩阵

Usage:
    # Auto-detect direction folders in root directory:
    python run.py --batch <root_dir> --output <output_dir>

    # Single direction:
    python run.py --wl <csv_txt_dir> --label <direction_name> --output <output_dir>

    # Build calibration matrix from direction output:
    python run.py --calibrate <direction_output_dir>

Examples:
    # Process all directions (auto-detects 轴向, 径向x(栅1), ...):
    python run.py --batch "E:/529test" --output "E:/529test/数据点"

    # Process a single direction:
    python run.py --wl "E:/529test/轴向" --label 轴向 --output "E:/529test/数据点/轴向"

    # Build calibration matrix:
    python run.py --calibrate "E:/529test/数据点/轴向"

Input structure:
    <root_dir>/
        轴向/          (CSV + TXT files)
        径向x(栅1)/    (CSV + TXT files)
        径向y(栅2)/
        径向-x(栅3)/
        径向-y(栅4)/
"""

import csv, os, re, sys, argparse
import numpy as np
from collections import defaultdict
from datetime import datetime
from scipy import signal as scisig
from scipy.signal import find_peaks


# =============================================================================
# Data loading
# =============================================================================

def load_csv(path):
    """Load wavelength CSV. Returns (times, seconds, wl_dict, active_fbgs)."""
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
    wl, active = {}, []
    for fb in sorted(raw.keys()):
        arr = np.array(raw[fb])
        if np.isfinite(arr).any():
            wl[fb] = arr
            active.append(fb)
    return times, sec, wl, active


def load_txt(path):
    """Load force TXT. Returns numpy array of force values."""
    vals = []
    with open(path, 'r', encoding='utf-8') as f:
        f.readline()
        for line in f:
            if '=' in line:
                try:
                    vals.append(float(line.split('=', 1)[1]))
                except ValueError:
                    continue
    return np.array(vals)


# =============================================================================
# Plateau detection
# =============================================================================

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
        k += 1
    smoothed = scisig.medfilt(arr, kernel_size=k)

    min_prominence = best_range * 0.08
    min_distance = max(len(arr) // 30, 5)

    valleys, _ = find_peaks(-smoothed, prominence=min_prominence, distance=min_distance)
    peaks, _ = find_peaks(smoothed, prominence=min_prominence, distance=min_distance)

    if len(valleys) < 2 or len(peaks) < 2:
        return [], None

    def build_regions(extrema_indices, wl_values, etype):
        regions = []
        for ei in extrema_indices:
            half_w = min_distance // 2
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
    fs = scisig.medfilt(force, kernel_size=k)

    zi = None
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


# =============================================================================
# Pair extraction
# =============================================================================

def extract_pairs(csv_path, txt_path, verbose=True):
    """Extract (dF, dWl) pairs from one CSV/TXT file pair."""
    name = os.path.basename(csv_path)
    times, sec, wl_dict, active = load_csv(csv_path)
    force = load_txt(txt_path)

    wl_regions, best_fb = detect_wavelength_plateaus(wl_dict, active, sec)
    if not wl_regions or len(wl_regions) < 3:
        return name, [], active, None

    wl_zeros = [r for r in wl_regions if r['type'] == 'zero']
    wl_loads = [r for r in wl_regions if r['type'] == 'loaded']

    f_regions, zi = detect_force_plateaus(force)
    if not f_regions or zi is None:
        return name, [], active, None

    f_zeros = [r for r in f_regions if r['type'] == 'zero']
    f_loads = [r for r in f_regions if r['type'] == 'loaded']

    if verbose:
        print(f"\n  {name}:")
        print(f"    WL: {len(wl_zeros)} zeros, {len(wl_loads)} loads (best FBG{best_fb})")
        print(f"    F:  {len(f_zeros)} zeros, {len(f_loads)} loads (zeroing@{zi})")

    if not wl_zeros or not wl_loads or not f_zeros or not f_loads:
        return name, [], active, None

    init_wl = {}
    for fb in active:
        init_wl[fb] = wl_zeros[0]['wl_means'].get(fb, np.nan)
    init_force = f_zeros[0]['force_mean']

    wl_pairs = []
    for ls in wl_loads:
        dWl = {}
        for fb in active:
            lv = ls['wl_means'].get(fb, np.nan)
            iv = init_wl.get(fb, np.nan)
            dWl[fb] = round(lv - iv, 2) if np.isfinite(lv) and np.isfinite(iv) else np.nan
        wl_pairs.append({
            'dWl': dWl,
            'loaded_wl': {fb: ls['wl_means'].get(fb, np.nan) for fb in active},
            'loaded_t': f"{ls['t_start']:.1f}-{ls['t_end']:.1f}s",
        })

    f_pairs = []
    for lp in f_loads:
        f_pairs.append({
            'dF': round(lp['force_mean'] - init_force, 6),
            'loaded_force': round(lp['force_mean'], 6),
            'loaded_f_post': f"{lp['f_post'][0]}-{lp['f_post'][1]}",
        })

    def split_cycles(loads):
        if len(loads) <= 1:
            return [loads]
        cycles, current = [], [loads[0]]
        for i in range(1, len(loads)):
            if abs(loads[i]['dF']) < abs(loads[i - 1]['dF']) * 0.4:
                cycles.append(current)
                current = []
            current.append(loads[i])
        cycles.append(current)
        return cycles

    f_cycles = split_cycles(f_pairs)
    if len(f_cycles) > 1:
        best_cycle = max(f_cycles, key=lambda c: abs(c[-1]['dF']) - abs(c[0]['dF']))
        if verbose:
            print(f"    Force: {len(f_cycles)} loading cycles, using max-range cycle "
                  f"({len(best_cycle)} steps)")
        f_pairs = best_cycle

    n_wl, n_f = len(wl_pairs), len(f_pairs)
    n_interp = 0

    if n_wl < n_f:
        missing = n_f - n_wl
        n_interp = missing
        first_detected = wl_pairs[0]['dWl']
        interp_pairs = []
        for i in range(missing):
            frac = (i + 1) / (missing + 1)
            interp_dwl = {}
            for fb in active:
                fd = first_detected.get(fb, np.nan)
                if np.isfinite(fd):
                    interp_dwl[fb] = round(fd * frac, 2)
                else:
                    interp_dwl[fb] = np.nan
            interp_pairs.append({'dWl': interp_dwl, 'loaded_wl': {},
                                'loaded_t': 'interpolated'})
        wl_pairs = interp_pairs + wl_pairs
        if verbose:
            print(f"    WL missing {missing} early steps, interpolated")

    elif n_wl > n_f:
        wl_with_score = []
        for wp in wl_pairs:
            mag = sum(abs(v) for v in wp['dWl'].values() if np.isfinite(v))
            wl_with_score.append((mag, wp))
        wl_with_score.sort(key=lambda x: x[0], reverse=True)
        wl_pairs = [wp for _, wp in wl_with_score[:n_f]]
        def _t_key(wp):
            t = wp.get('loaded_t', '0')
            try:
                return float(t.split('-')[0])
            except (ValueError, IndexError):
                return 0.0
        wl_pairs.sort(key=_t_key)
        if verbose:
            print(f"    WL extra steps trimmed, kept {n_f} largest")

    n_match = min(len(wl_pairs), len(f_pairs))
    if n_match == 0:
        return name, [], active, None

    final_pairs = []
    for i in range(n_match):
        wp, fp = wl_pairs[i], f_pairs[i]
        row = {
            'pair': i + 1,
            'dF_N': fp['dF'],
            'loaded_F_N': fp['loaded_force'],
            'loaded_f_post': fp['loaded_f_post'],
            'loaded_wl_t': wp['loaded_t'],
        }
        for fb in active:
            row[f'FBG{fb}_loaded_pm'] = round(wp['loaded_wl'].get(fb, np.nan), 2)
            row[f'FBG{fb}_dWl_pm'] = wp['dWl'].get(fb, np.nan)
        final_pairs.append(row)

    if verbose and final_pairs:
        print(f"    {n_match} pairs matched")

    initial_state = {
        'init_force_N': round(init_force, 6),
        'init_wl_pm': {fb: round(init_wl.get(fb, np.nan), 2) for fb in active},
        'best_fb': best_fb,
        'wl_steps_found': len(wl_loads),
        'f_steps_found': len(f_loads),
        'wl_interpolated': n_interp,
    }

    return name, final_pairs, active, initial_state


# =============================================================================
# File matching
# =============================================================================

def match_file_pairs(data_dir, search_root=None):
    """Match CSV and TXT files by timestamp proximity.
    Looks for TXT in data_dir first; if none found, searches search_root recursively."""
    csv_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    txt_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.txt')])

    def ts_csv(fn):
        m = re.search(r'(\d{8}_\d{6})', fn)
        return datetime.strptime(m.group(1), '%Y%m%d_%H%M%S') if m else datetime.min

    def ts_txt(fn):
        m = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', fn)
        return datetime.strptime(m.group(1), '%Y-%m-%d_%H-%M-%S') if m else datetime.min

    csv_files.sort(key=ts_csv)
    txt_files.sort(key=ts_txt)

    def _find_txt(csv_path):
        """Find best-matching TXT file for a CSV by timestamp (max 120s gap)."""
        m = re.search(r'(\d{8}_\d{6})', os.path.basename(csv_path))
        if not m:
            return None
        csv_ts = datetime.strptime(m.group(1), '%Y%m%d_%H%M%S')
        best_txt, best_diff = None, 9999
        for root, dirs, files in os.walk(search_root):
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
        if best_txt and best_diff < 120:
            return best_txt
        return None

    if txt_files:
        # Same-dir matching: sorted-index pairing
        pairs = []
        for i in range(min(len(csv_files), len(txt_files))):
            pairs.append((os.path.join(data_dir, csv_files[i]),
                          os.path.join(data_dir, txt_files[i])))
        return pairs

    # Cross-directory matching: timestamp-based
    if not search_root:
        return []
    pairs = []
    for cf in csv_files:
        csv_path = os.path.join(data_dir, cf)
        txt_path = _find_txt(csv_path)
        if txt_path:
            pairs.append((csv_path, txt_path))
    return pairs


# =============================================================================
# Directory detection
# =============================================================================

def detect_direction_folders(root_dir, output_dir=None):
    """Find subdirectories that contain CSV files (potential direction folders).
    TXT files may be in a different directory — cross-matching is done later.
    Returns list of (folder_name, folder_path)."""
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
        has_csv = any(f.endswith('.csv') for f in os.listdir(full))
        if has_csv:
            directions.append((name, full))
    return directions


# =============================================================================
# Batch processing
# =============================================================================

def process_direction(data_dir, label, output_dir, search_root=None, verbose=True):
    """Process one direction folder. Saves per-file CSVs, returns all rows."""
    os.makedirs(output_dir, exist_ok=True)
    pairs = match_file_pairs(data_dir, search_root=search_root)

    if verbose:
        print(f"\n{'#'*70}\n# [{label}] {len(pairs)} file pairs\n{'#'*70}")

    all_rows, all_init = [], []

    for csv_path, txt_path in pairs:
        name, final_pairs, active, init = extract_pairs(csv_path, txt_path, verbose=verbose)

        if final_pairs:
            base = os.path.splitext(os.path.basename(csv_path))[0]
            per_file_path = os.path.join(output_dir, f'{base}.csv')
            with open(per_file_path, 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.DictWriter(f, fieldnames=final_pairs[0].keys())
                w.writeheader()
                w.writerows(final_pairs)
            for p in final_pairs:
                p['file'] = os.path.basename(csv_path)
                p['folder'] = label
            all_rows.extend(final_pairs)

        if init:
            init['file'] = os.path.basename(csv_path)
            init['folder'] = label
            all_init.append(init)

    return all_rows, all_init


def save_master_tables(all_rows, all_init, output_dir):
    """Save all_pairs_master.csv and initial_states.csv."""
    os.makedirs(output_dir, exist_ok=True)

    if all_rows:
        mp = os.path.join(output_dir, 'all_pairs_master.csv')
        keys = ['folder', 'file', 'pair', 'dF_N', 'loaded_F_N', 'loaded_f_post', 'loaded_wl_t'] + \
               [f'FBG{fb}_{s}' for fb in range(1, 5) for s in ['loaded_pm', 'dWl_pm']]
        with open(mp, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(all_rows)
        print(f"  Master table: {mp}  ({len(all_rows)} pairs)")

    if all_init:
        ip = os.path.join(output_dir, 'initial_states.csv')
        keys = ['folder', 'file', 'init_force_N', 'best_fb',
                'wl_steps_found', 'f_steps_found', 'wl_interpolated'] + \
               [f'FBG{fb}_init_pm' for fb in range(1, 5)]
        with open(ip, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            for init in all_init:
                row = {k: init.get(k, '') for k in keys if not k.startswith('FBG')}
                for fb in range(1, 5):
                    row[f'FBG{fb}_init_pm'] = init.get('init_wl_pm', {}).get(fb, '')
                w.writerow(row)
        print(f"  Initial states: {ip}")


# =============================================================================
# Calibration matrix building
# =============================================================================

def build_calibration(master_csv, output_dir, min_r2=0.5,
                      min_slope_radial=50, min_slope_axial=20):
    """Build K and C calibration matrices from master CSV."""
    rows = []
    with open(master_csv, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('dF_N', '').strip():
                rows.append(row)

    if not rows:
        print("No data rows found.")
        return

    groups = defaultdict(list)
    for r in rows:
        groups[r['file']].append(r)

    file_stats = {}
    for fname, pts in groups.items():
        folder = pts[0]['folder']
        dF = np.array([float(p['dF_N']) for p in pts])
        info = {'folder': folder, 'n_points': len(dF), 'dF_range': float(np.max(np.abs(dF)))}
        for fb in range(1, 5):
            key = f'FBG{fb}_dWl_pm'
            vals = np.array([float(p.get(key, 0) or 0) for p in pts])
            valid = np.isfinite(vals) & np.isfinite(dF) & (np.abs(vals) > 0.01)
            if valid.sum() >= 3:
                x, y = dF[valid], vals[valid]
                k0 = np.sum(x * y) / np.sum(x * x)
                r2 = 1 - np.sum((y - k0 * x)**2) / np.sum(y**2) if np.sum(y**2) > 0 else 0
                info[f'FBG{fb}_slope'] = round(k0, 4)
                info[f'FBG{fb}_r2'] = round(r2, 4)
            else:
                info[f'FBG{fb}_slope'] = np.nan
                info[f'FBG{fb}_r2'] = np.nan
        file_stats[fname] = info

    def quality_check(stats):
        is_radial = '径向' in stats['folder']
        min_slope = min_slope_radial if is_radial else min_slope_axial
        for fb in range(1, 5):
            k = stats.get(f'FBG{fb}_slope', 0)
            r2 = stats.get(f'FBG{fb}_r2', 0)
            if np.isfinite(k) and np.isfinite(r2) and abs(k) > min_slope and r2 > min_r2:
                return True
        return False

    # With direction-labeled folders, each folder IS a direction
    dir_slopes = defaultdict(lambda: defaultdict(list))
    for fname, s in file_stats.items():
        d = s['folder']
        if not quality_check(s):
            continue
        for fb in range(1, 5):
            k = s.get(f'FBG{fb}_slope', np.nan)
            if np.isfinite(k):
                dir_slopes[d][fb].append(k)

    # Pool by direction
    dir_pool = {}
    for fname, s in file_stats.items():
        d = s['folder']
        if not quality_check(s):
            continue

        if d not in dir_pool:
            dir_pool[d] = {'dF': [], 'dWl': {fb: [] for fb in range(1, 5)}}

        file_rows = [r for r in rows if r['file'] == fname]
        for r in file_rows:
            dF_val = float(r['dF_N'])
            dir_pool[d]['dF'].append(dF_val)
            for fb in range(1, 5):
                v = r.get(f'FBG{fb}_dWl_pm', '')
                dwl = float(v) if v and v.strip() else np.nan
                dir_pool[d]['dWl'][fb].append(dwl)

    # Build K matrix
    n_dirs = len(dir_pool)
    K = np.zeros((4, n_dirs))
    dir_list = sorted(dir_pool.keys())

    print("\n" + "=" * 60)
    print("K MATRIX (zero-intercept per-direction regression)")
    print("=" * 60)

    for j, d in enumerate(dir_list):
        dp = dir_pool[d]
        for fb in range(1, 5):
            dF_arr = np.array(dp['dF'])
            dWl_arr = np.array(dp['dWl'][fb])
            valid = np.isfinite(dWl_arr) & np.isfinite(dF_arr)
            if valid.sum() >= 5:
                x, y = dF_arr[valid], dWl_arr[valid]
                k = np.sum(x * y) / np.sum(x * x)
                r2 = 1 - np.sum((y - k * x)**2) / np.sum(y**2)
                K[fb - 1, j] = k
                print(f"  K[FBG{fb}, {d}] = {k:.4f} (n={valid.sum()}, R2={r2:.4f})")

    nonzero_rows = ~np.all(np.abs(K) < 1e-10, axis=1)
    nonzero_cols = ~np.all(np.abs(K) < 1e-10, axis=0)
    K_clean = K[nonzero_rows][:, nonzero_cols]
    fbg_labels = [fb for fb, ok in zip(range(1, 5), nonzero_rows) if ok]
    dir_labels = [dir_list[j] for j, ok in enumerate(nonzero_cols) if ok]
    C = np.linalg.pinv(K_clean)

    print(f"\nSensitivity matrix K (pm/N): dWl = K @ F")
    header = f"  {'':>6s} " + " ".join(f"{d:>12s}" for d in dir_labels)
    print(header)
    for i, fb in enumerate(fbg_labels):
        row_str = "  " + "  ".join(f"{K_clean[i, j]:12.2f}" for j in range(len(dir_labels)))
        print(f"  FBG{fb:>3d}: {row_str}")

    print(f"\nCalibration matrix C (N/pm): F = C @ dWl")
    header = f"  {'':>6s} " + " ".join(f"FBG{fb:>12d}" for fb in fbg_labels)
    print(header)
    for j, d in enumerate(dir_labels):
        row_str = "  " + "  ".join(f"{C[j, i]:12.6f}" for i in range(len(fbg_labels)))
        print(f"  {d:5s}: {row_str}")

    ident = C @ K_clean
    print(f"\n  C@K check:")
    for j, d in enumerate(dir_labels):
        row_str = "  " + "  ".join(f"{ident[j, i]:12.6f}" for i in range(len(dir_labels)))
        print(f"  {d:5s}: {row_str}")

    print(f"\nForce resolution (1pm wavelength):")
    for j, d in enumerate(dir_labels):
        for i, fb in enumerate(fbg_labels):
            k = K_clean[i, j]
            if abs(k) > 0.01:
                print(f"  {d} FBG{fb}: K={k:.2f} pm/N, 1pm->{1000/abs(k):.1f} mN")
        combined = np.sqrt(np.sum(C[j, :]**2)) * 1000
        print(f"  {d} combined: {combined:.1f} mN")

    mat_path = os.path.join(output_dir, 'calibration_matrices.txt')
    with open(mat_path, 'w', encoding='utf-8') as f:
        f.write("FBG Force Sensor Calibration\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"FBGs: {fbg_labels}, Directions: {dir_labels}\n\n")
        f.write("K (pm/N): dWl = K @ F\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'':>6s} " + " ".join(f"{d:>12s}" for d in dir_labels) + "\n")
        for i, fb in enumerate(fbg_labels):
            f.write(f"FBG{fb:>3d}: " + "  ".join(f"{K_clean[i, j]:12.4f}" for j in range(len(dir_labels))) + "\n")
        f.write("\nC (N/pm): F = C @ dWl\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'':>6s} " + " ".join(f"FBG{fb:>12d}" for fb in fbg_labels) + "\n")
        for j, d in enumerate(dir_labels):
            f.write(f"{d:5s}: " + "  ".join(f"{C[j, i]:12.6f}" for i in range(len(fbg_labels))) + "\n")
        f.write("\nForce Resolution (1pm):\n")
        for j, d in enumerate(dir_labels):
            for i, fb in enumerate(fbg_labels):
                k = K_clean[i, j]
                if abs(k) > 0.01:
                    f.write(f"  {d} FBG{fb}: {1000/abs(k):.1f} mN\n")
            f.write(f"  {d} combined: {np.sqrt(np.sum(C[j, :]**2))*1000:.1f} mN\n")

    print(f"\nSaved: {mat_path}")
    return K_clean, C, fbg_labels, dir_labels


# =============================================================================
# CLI entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='FBG Force Sensor Calibration Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect direction folders:
  python run.py --batch "E:/529test" --output "E:/529test/数据点"

  # Single direction:
  python run.py --wl "E:/529test/轴向" --label 轴向 --output "E:/529test/数据点/轴向"

  # Calibration:
  python run.py --calibrate "E:/529test/数据点/轴向"
        """)

    parser.add_argument('--wl', help='Directory containing CSV+TXT files for one direction')
    parser.add_argument('--label', help='Direction label')
    parser.add_argument('--output', default='./calibration_output', help='Output directory')
    parser.add_argument('--batch', metavar='ROOT_DIR',
                        help='Auto-detect direction folders in root directory')
    parser.add_argument('--calibrate', metavar='DIR',
                        help='Build calibration from a direction output folder')
    parser.add_argument('--quiet', action='store_true', help='Suppress per-file output')

    args = parser.parse_args()

    if args.calibrate:
        master_csv = os.path.join(args.calibrate, 'all_pairs_master.csv')
        if not os.path.exists(master_csv):
            print(f"all_pairs_master.csv not found in {args.calibrate}")
            sys.exit(1)
        build_calibration(master_csv, args.calibrate)
        return

    if args.batch:
        root_dir = args.batch
        output_root = args.output

        directions = detect_direction_folders(root_dir, output_dir=output_root)
        if not directions:
            print(f"No direction folders found in {root_dir}")
            print("Direction folders must contain .csv files.")
            sys.exit(1)

        print(f"Found {len(directions)} direction folders:")
        for name, path in directions:
            print(f"  [{name}] {path}")

        for name, path in directions:
            out_dir = os.path.join(output_root, name)
            all_rows, all_init = process_direction(path, name, out_dir,
                                                    search_root=root_dir,
                                                    verbose=not args.quiet)
            save_master_tables(all_rows, all_init, out_dir)

            if all_rows:
                master_csv = os.path.join(out_dir, 'all_pairs_master.csv')
                build_calibration(master_csv, out_dir)

    elif args.wl and args.label:
        all_rows, all_init = process_direction(args.wl, args.label, args.output,
                                                verbose=not args.quiet)
        save_master_tables(all_rows, all_init, args.output)

        if all_rows:
            master_csv = os.path.join(args.output, 'all_pairs_master.csv')
            build_calibration(master_csv, args.output)

    else:
        parser.print_help()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Single-experiment raw data diagnostic viewer.
Detects force & wavelength plateaus directly from raw data, overlays them.
Interactive: click plateau regions to select/deselect.
Previously saved data points are shown as hollow markers for comparison.

Usage:
    python diagnose_experiment_v4.py <csv_path> [txt_path]
    python diagnose_experiment_v4.py <csv_path> [txt_path] --datapoints <dir>

Examples:
    python diagnose_experiment_v4.py "E:/529test/径向-x(栅3)/20260529_143618.csv"
    python diagnose_experiment_v4.py "E:/529test/径向-x(栅3)/20260529_143618.csv" --datapoints "E:/529test/数据点/径向-x(栅3)"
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
    if best_txt and best_diff < 120:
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
            if wt and wt != 'interpolated':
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
        k += 1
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


def main():
    datapoints_dir = None
    save_path = None
    args = list(sys.argv[1:])
    if '--datapoints' in args:
        idx = args.index('--datapoints')
        datapoints_dir = args[idx + 1]
        args = args[:idx] + args[idx + 2:]
    if '--save' in args:
        idx = args.index('--save')
        save_path = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    if len(args) < 1:
        print("Usage: python diagnose_experiment_v3.py <csv_path> [txt_path] [--datapoints <dir>] [--save <path>]")
        sys.exit(1)

    csv_path = args[0]
    txt_path = args[1] if len(args) > 1 else None

    if not os.path.isfile(csv_path):
        print(f"CSV not found: {csv_path}")
        sys.exit(1)

    if txt_path is None:
        for sr in [os.path.dirname(csv_path), os.path.dirname(os.path.dirname(csv_path))]:
            result, diff = find_txt(csv_path, sr)
            if result:
                txt_path = result
                print(f"Auto-matched TXT (dt={diff:.0f}s): {txt_path}")
                break

    if txt_path is None or not os.path.isfile(txt_path):
        print("TXT not found. Specify manually.")
        sys.exit(1)

    times, sec, wl_dict, active = load_csv(csv_path)
    force = load_txt(txt_path)
    name = os.path.basename(csv_path)

    print(f"CSV: {name}, {len(sec)}pts, {sec[-1]:.0f}s  |  "
          f"TXT: {os.path.basename(txt_path)}, {len(force)}pts  |  "
          f"FBGs: {active}")

    # ---- 读取已保存的数据点 ----
    saved_dps = None
    dp_path = None
    if datapoints_dir:
        fname = os.path.basename(csv_path)
        saved_dp_name = os.path.splitext(fname)[0] + '.csv'
        dp_path = os.path.join(datapoints_dir, saved_dp_name)
        saved_dps = load_saved_datapoints(dp_path)
        if saved_dps:
            print(f"  Loaded {len(saved_dps)} saved data points from {dp_path}")
        else:
            print(f"  No saved data points yet (will create on button click)")

    # ---- Step 1: 分别检测力和波长的阶梯 ----
    f_regions, zi = detect_force_plateaus(force)
    f_loads = [r for r in f_regions if r['type'] == 'loaded']
    f_zeros = [r for r in f_regions if r['type'] == 'zero']

    wl_regions, best_fb = detect_wavelength_plateaus(wl_dict, active, sec)
    wl_loads = [r for r in wl_regions if r['type'] == 'loaded']
    wl_zeros = [r for r in wl_regions if r['type'] == 'zero']

    print(f"  WL: {len(wl_loads)} loaded, {len(wl_zeros)} zero  "
          f"(best FBG{best_fb if best_fb else '?'})")
    print(f"  F:  {len(f_loads)} loaded, {len(f_zeros)} zero  "
          f"(zeroing@{zi})")

    if not f_loads:
        print("  WARNING: No force plateaus detected!")
    if not wl_loads:
        print("  WARNING: No wavelength plateaus detected!")

    # ---- Step 2: 以前几个阶梯的中位数偏移对齐 ----
    f_offset = 0.0
    if f_loads and wl_loads:
        n_ref = min(3, len(f_loads), len(wl_loads))
        offsets = []
        for i in range(n_ref):
            fc = (f_loads[i]['f_post'][0] + f_loads[i]['f_post'][1]) / 2 / 200.0
            wc = (wl_loads[i]['t_start'] + wl_loads[i]['t_end']) / 2
            offsets.append(wc - fc)
        f_offset = float(np.median(offsets))
    print(f"  Alignment offset (first {min(3, len(f_loads), len(wl_loads))} steps median): {f_offset:.1f}s")

    # ---- Step 3: 按时间对齐后配对 ----
    # 第一个阶梯对齐后，每个力阶梯找时间最近的波长阶梯
    n_pairs = min(len(f_loads), len(wl_loads))
    pairs = []
    used_wl = set()

    for i, fr in enumerate(f_loads[:n_pairs]):
        # 力阶梯在时间轴上的位置
        f_ctr = (fr['f_post'][0] + fr['f_post'][1]) / 2 / 200.0 + f_offset

        # 找时间最近的未配对波长阶梯
        best_j, best_d = None, 999.0
        for j, wr in enumerate(wl_loads):
            if j in used_wl:
                continue
            w_ctr = (wr['t_start'] + wr['t_end']) / 2
            d = abs(w_ctr - f_ctr)
            if d < best_d:
                best_d = d
                best_j = j

        if best_j is not None and best_d < 5.0:
            used_wl.add(best_j)
            pairs.append({
                'id': i + 1,
                'f_region': fr,
                'wl_region': wl_loads[best_j],
            })
        else:
            pairs.append({
                'id': i + 1,
                'f_region': fr,
                'wl_region': None,
            })

    # 补充剩余的力阶梯（如果有）
    for i in range(len(pairs), len(f_loads)):
        pairs.append({
            'id': i + 1,
            'f_region': f_loads[i],
            'wl_region': None,
        })

    unpaired_wl = [wr for j, wr in enumerate(wl_loads) if j not in used_wl]
    unpaired_f = [p['f_region'] for p in pairs if p['wl_region'] is None]
    n_matched = sum(1 for p in pairs if p['wl_region'] is not None)

    print(f"  {n_matched} steps paired, {len(unpaired_wl)} unpaired WL, {len(unpaired_f)} unpaired force")

    # 计算 dF, dWl
    init_force = f_zeros[0]['force_mean'] if f_zeros else 0.0
    init_wl = {}
    if wl_zeros:
        init_wl = {fb: wl_zeros[0]['wl_means'].get(fb, np.nan) for fb in active}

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

    # 力和波长归零区都按时间排序后直接配对（17对全部填入）
    wl_zeros_sorted = sorted(wl_zeros, key=lambda z: z['t_start'])
    for i, p in enumerate(pairs):
        if i < len(wl_zeros_sorted):
            p['wl_zero'] = wl_zeros_sorted[i]
        else:
            p['wl_zero'] = None

    # ---- Step 3.5: 各自时间轴 ----
    # 力时间轴（200Hz + 偏移）
    t_force = (np.arange(len(force)) - zi) / 200.0 + f_offset

    def _ft(f_post_idx):
        return float(f_post_idx) / 200.0 + f_offset

    # ---- Step 4: 画图 ----
    nrows = len(active) + 1
    fig = plt.figure(figsize=(20, 3 * nrows))
    title = f'Raw Data Diagnostic — {name}  ({n_matched} steps paired)'
    if saved_dps:
        title += f'  |  hollow = saved ({len(saved_dps)}pts)'
    fig.suptitle(title, fontsize=14, fontweight='bold')

    selected = set(p['id'] for p in pairs)
    pair_rects = {p['id']: [] for p in pairs}

    # --- 波长子图 ---
    wl_zero_intervals = []
    for zr in wl_zeros:
        wl_zero_intervals.append((zr['t_start'], zr['t_end']))
    wl_zero_intervals.sort(key=lambda x: x[0])

    for row_idx, fb in enumerate(active):
        ax = fig.add_subplot(nrows, 1, row_idx + 1)
        arr = wl_dict[fb]
        valid = np.isfinite(arr)

        # 波长归零区（淡绿底层）
        for zs, ze in wl_zero_intervals:
            ax.axvspan(zs, ze, alpha=0.12, color='#90ee90', zorder=0)

        # 波长数据点：绿色归零区（波峰▲）读数
        for zr in wl_zeros:
            x = (zr['t_start'] + zr['t_end']) / 2
            y = zr['wl_means'].get(fb, np.nan)
            if not np.isfinite(y):
                continue
            ax.plot(x, y, '^', color=WL_COLORS[fb], markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=5)

        # 信号线
        ax.plot(sec[valid], arr[valid], '-', color=WL_COLORS[fb], linewidth=0.8, alpha=0.85, zorder=3)

        # 已保存的波长数据点：空心菱形
        if saved_dps:
            for sdp in saved_dps:
                if sdp['wl_t_center'] is None:
                    continue
                y = sdp['wl_means'].get(fb, np.nan)
                if not np.isfinite(y):
                    continue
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

    # --- 力子图 ---
    ax_f = fig.add_subplot(nrows, 1, nrows)

    # 力的归零区域（底层）
    for zr in f_zeros:
        t1 = _ft(zr['f_post'][0])
        t2 = _ft(zr['f_post'][1])
        ax_f.axvspan(t1, t2, alpha=0.04, color='green', zorder=0)

    # 力的加载阶梯：灰色
    for p in pairs:
        fr = p['f_region']
        if fr is None:
            continue
        pid = p['id']
        t1 = _ft(fr['f_post'][0])
        t2 = _ft(fr['f_post'][1])
        alpha = 0.25 if pid in selected else 0.08
        rect = ax_f.axvspan(t1, t2, alpha=alpha, color=FORCE_LOADED_COLOR,
                            zorder=0.5, picker=True)
        rect.pair_id = pid
        rect.is_wl = False
        pair_rects[pid].append(rect)

        ax_f.annotate(str(pid), xy=((t1 + t2) / 2, ax_f.get_ylim()[0]),
                     fontsize=7, ha='center', va='top', color='#333333',
                     fontweight='bold', zorder=4)

    # 未配对的力阶梯
    for fr in unpaired_f:
        t1 = _ft(fr['f_post'][0])
        t2 = _ft(fr['f_post'][1])
        ax_f.axvspan(t1, t2, alpha=0.08, color='orange', zorder=0.5, hatch='//')

    # 力信号线
    ax_f.plot(t_force, force, '-', color='#2c3e50', linewidth=0.8, alpha=0.85, zorder=3)

    # 力数据点：波谷(v) = 加载，波峰(^) = 归零
    for p in pairs:
        fr = p['f_region']
        if fr is None:
            continue
        pid = p['id']
        if pid not in selected:
            continue
        x = _ft((fr['f_post'][0] + fr['f_post'][1]) / 2)
        y = fr['force_mean']
        marker = 'v' if fr['type'] == 'loaded' else '^'
        ax_f.plot(x, y, marker, color='#e74c3c', markersize=9,
                  markeredgecolor='black', markeredgewidth=0.5, zorder=5)

    # 已保存的力数据点：空心方形
    if saved_dps:
        for sdp in saved_dps:
            x = _ft(sdp['f_post_center'])
            y = sdp['loaded_F_N']
            ax_f.plot(x, y, 's', color='#e74c3c', markersize=11,
                      markeredgecolor='black', markeredgewidth=0.8, zorder=6,
                      markerfacecolor='none')

    fr = float(np.max(force) - np.min(force))
    ax_f.set_xlabel('Time (s)', fontsize=10)
    ax_f.set_ylabel('Force (N)', fontsize=10)
    ax_f.set_title(f'Force  (range={fr:.2f}N, {len(f_loads)} steps)', fontsize=11, fontweight='bold')
    ax_f.grid(True, alpha=0.3)

    # ---- x轴范围 ----
    x_min = 0.0
    x_max = sec[-1]
    all_axes = [fig.axes[i] for i in range(nrows)]
    for ax in all_axes:
        ax.set_xlim(x_min, x_max)

    fig.text(0.5, 0.005,
             'Click shaded region to toggle  |  '
             'solid = current  hollow = saved  |  '
             'Close window to finish',
             ha='center', fontsize=9, color='gray')

    # ---- 交互：点击灰色力阶梯切换选中 ----
    def on_pick(event):
        rect = event.artist
        pid = getattr(rect, 'pair_id', None)
        if pid is None:
            return

        if pid in selected:
            selected.discard(pid)
        else:
            selected.add(pid)

        for r in pair_rects.get(pid, []):
            r.set_alpha(0.25 if pid in selected else 0.08)

        fig.canvas.draw_idle()
        print(f"  Pair {pid}: {'IN' if pid in selected else 'OUT'} "
              f"({len(selected)}/{len(pairs)} selected)")

    fig.canvas.mpl_connect('pick_event', on_pick)

    # ---- 保存功能 ----
    def _do_save():
        if not datapoints_dir:
            btn_save.label.set_text("无保存目录")
            return
        kept = [p for p in pairs if p['id'] in selected]
        if not kept:
            btn_save.label.set_text("无数据可保存")
            fig.canvas.draw_idle()
            return

        os.makedirs(datapoints_dir, exist_ok=True)
        rows = []
        for p in kept:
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

        try:
            with open(dp_path, 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
                w.writeheader()
                w.writerows(rows)
            btn_save.label.set_text(f"已保存 {len(kept)} 对")
            print(f"  Saved {len(kept)} pairs -> {dp_path}")
        except PermissionError:
            btn_save.label.set_text("文件被占用! 关闭Excel后重试")
            print(f"  FAILED: 文件被占用")

    # 保存按钮
    btn_ax = fig.add_axes([0.82, 0.005, 0.16, 0.025])
    btn_save = Button(btn_ax, '保存数据 (R)', color='#e74c3c', hovercolor='#c0392b')
    btn_save.label.set_color('white')
    btn_save.label.set_fontsize(10)
    btn_save.label.set_fontweight('bold')
    btn_save.on_clicked(lambda event: _do_save())

    def on_key(event):
        if event.key == 'r':
            _do_save()
    fig.canvas.mpl_connect('key_press_event', on_key)

    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved plot to {save_path}")
        plt.close()
        return
    plt.show()

    removed = set(p['id'] for p in pairs) - selected
    if removed:
        print(f"\nUnselected pairs: {sorted(removed)}")
    print(f"Selected: {len(selected)}/{len(pairs)}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Single-experiment raw data diagnostic viewer.
Detects force & wavelength plateaus directly from raw data, overlays them.
Interactive: click plateau regions to select/deselect, save updates.

Usage:
    python diagnose_experiment.py <csv_path> [txt_path]
    python diagnose_experiment.py <csv_path> [txt_path] --datapoints <dir>

Examples:
    python diagnose_experiment.py "E:/529test/径向-x(栅3)/20260529_143618.csv"
    python diagnose_experiment.py "E:/529test/径向-x(栅3)/20260529_143618.csv" --datapoints "E:/529test/数据点/径向-x(栅3)"
"""

import csv, os, re, sys
import numpy as np
from datetime import datetime
from scipy.signal import find_peaks, medfilt as scipy_medfilt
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

COLORS = {1: '#e74c3c', 2: '#2ecc71', 3: '#3498db', 4: '#9b59b6'}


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


# =============================================================================
# Plateau detection (same algorithms as run.py)
# =============================================================================

def detect_wavelength_plateaus(wl_dict, active_fbgs, seconds,
                               f_loads=None, f_offset=None):
    """检测波长阶梯 — 去趋势后找峰（归零）和谷（加载）。

    对大范围中值滤波去趋势信号，分别找峰和谷。
    峰=归零状态，谷=加载状态。
    """
    # ---- 1. 选最佳FBG ----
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

    # ---- 2. 去趋势 ----
    bk = min(1001, len(arr) // 5)
    if bk % 2 == 0:
        bk += 1
    baseline = scipy_medfilt(arr, kernel_size=bk)
    detrended = arr - baseline

    # 轻度平滑去趋势信号
    k = min(21, len(arr) // 50)
    if k % 2 == 0:
        k += 1
    smoothed = scipy_medfilt(detrended, kernel_size=k)

    fs = len(seconds) / seconds[-1] if seconds[-1] > 0 else 100.0

    # ---- 3. 确定搜索距离 ----
    if f_loads is not None and len(f_loads) >= 2:
        f_starts = np.array([r['f_post'][0] for r in f_loads]) / 200.0
        spacing = float(np.median(np.diff(f_starts)))
        min_dist = max(int(spacing * 0.4 * fs), 5)
    else:
        min_dist = max(len(arr) // 40, 5)

    # ---- 4. 全局找峰和谷 ----
    min_prom = best_range * 0.03
    valley_indices, _ = find_peaks(-smoothed, prominence=min_prom, distance=min_dist)
    peak_indices, _ = find_peaks(smoothed, prominence=min_prom, distance=min_dist)

    # 过滤：低幅度极值不可靠
    min_depth = best_range * 0.03
    valley_indices = [vi for vi in valley_indices if abs(smoothed[vi]) >= min_depth]
    peak_indices = [pi for pi in peak_indices if abs(smoothed[pi]) >= min_depth]

    if len(valley_indices) < 2 or len(peak_indices) < 2:
        return [], None

    # ---- 5. 构建区域 ----
    def build_regions(extrema_indices, wl_values, etype):
        regions = []
        half_w = min_dist // 2
        for ei in extrema_indices:
            lo, hi = max(0, ei - half_w), min(len(wl_values) - 1, ei + half_w)
            if hi - lo < 3:
                continue
            ms, me = lo + (hi - lo) // 3, hi - (hi - lo) // 3
            means = {}
            for fb in active_fbgs:
                seg_data = wl_dict[fb][ms:min(me + 1, len(wl_dict[fb]))]
                valid = seg_data[np.isfinite(seg_data)]
                means[fb] = float(np.median(valid)) if len(valid) > 0 else np.nan
            regions.append({
                'type': etype,
                'wl_means': means,
                't_start': float(seconds[lo]),
                't_end': float(seconds[min(hi, len(seconds) - 1)]),
                'wl_idx': (lo, min(hi, len(seconds) - 1)),
                'primary_wl': float(wl_values[ei]),
            })
        return regions

    # 谷值 = 加载状态, 峰值 = 归零状态
    valley_regions = build_regions(valley_indices, detrended, 'loaded')
    peak_regions = build_regions(peak_indices, detrended, 'zero')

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

    # Find zeroing index (where force stabilizes near zero after initial disturbance)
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

    fp = force[zi:]   # force post-zeroing
    fsp = fs[zi:]      # smoothed force post-zeroing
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


def match_step_alignment(f_loads, wl_loads):
    """Find time offset that best aligns force and WL step sequences.

    Force time (post-zeroing, seconds) + offset ≈ WL time (CSV seconds).
    Returns (offset, matched_pairs) where matched_pairs is list of (f_idx, wl_idx).
    """
    if not f_loads or len(wl_loads) < 2:
        return 0.0, []

    f_centers = np.array([(r['f_post'][0] + r['f_post'][1]) / 2 / 200.0 for r in f_loads])
    w_centers = np.array([(r['t_start'] + r['t_end']) / 2 for r in wl_loads])

    # For each (force, WL) pair, compute the offset and count consistent matches
    best_offset, best_matches = 0.0, 0
    tol = 2.0  # seconds tolerance for a match

    for fi, fc in enumerate(f_centers):
        for wi, wc in enumerate(w_centers):
            offset = wc - fc
            # Count one-to-one matches at this offset
            matched_f, matched_w = set(), set()
            for fj, fc2 in enumerate(f_centers):
                for wj, wc2 in enumerate(w_centers):
                    if wj in matched_w or fj in matched_f:
                        continue
                    if abs(wc2 - fc2 - offset) < tol:
                        matched_f.add(fj)
                        matched_w.add(wj)
                        break
            if len(matched_w) > best_matches:
                best_matches = len(matched_w)
                best_offset = offset

    return best_offset, best_matches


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
        print("Usage: python diagnose_experiment.py <csv_path> [txt_path] [--datapoints <dir>] [--save <path>]")
        sys.exit(1)

    csv_path = args[0]
    txt_path = args[1] if len(args) > 1 else None

    if not os.path.isfile(csv_path):
        print(f"CSV not found: {csv_path}")
        sys.exit(1)

    # Auto-find TXT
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

    # Load raw data
    times, sec, wl_dict, active = load_csv(csv_path)
    force = load_txt(txt_path)
    name = os.path.basename(csv_path)

    print(f"CSV: {name}, {len(sec)}pts, {sec[-1]:.0f}s  |  "
          f"TXT: {os.path.basename(txt_path)}, {len(force)}pts  |  "
          f"FBGs: {active}")

    # ---- Detect force plateaus first ----
    f_regions, zi = detect_force_plateaus(force)

    f_loads = [r for r in f_regions if r['type'] == 'loaded']
    f_zeros = [r for r in f_regions if r['type'] == 'zero']

    # ---- Detect wavelength plateaus ----
    wl_regions, best_fb = detect_wavelength_plateaus(wl_dict, active, sec,
                                                      f_loads=f_loads)

    wl_loads = [r for r in wl_regions if r['type'] == 'loaded']
    wl_zeros = [r for r in wl_regions if r['type'] == 'zero']

    print(f"  WL: {len(wl_loads)} loaded, {len(wl_zeros)} zero  "
          f"(best FBG{best_fb if best_fb else '?'})")
    print(f"  F:  {len(f_loads)} loaded, {len(f_zeros)} zero  "
          f"(zeroing@{zi})")

    if not f_loads:
        print("  WARNING: No force plateaus detected! Check raw data.")
    if not wl_loads:
        print("  WARNING: No wavelength plateaus detected! Check raw data.")

    # ---- Align force and WL time axes by matching step patterns ----
    f_offset, n_matched = match_step_alignment(f_loads, wl_loads)
    print(f"  Alignment offset: {f_offset:.1f}s  ({n_matched} steps matched)")

    # Build matched pairs: for each force step, find nearest WL step at this offset
    paired_wl = set()
    pairs = []  # [{id, f_region, wl_region, dF, dWl_dict, ...}]
    for fi, fr in enumerate(f_loads):
        fc = (fr['f_post'][0] + fr['f_post'][1]) / 2 / 200.0
        best_wi, best_dist = None, 3.0
        for wi, wr in enumerate(wl_loads):
            if wi in paired_wl:
                continue
            wc = (wr['t_start'] + wr['t_end']) / 2
            d = abs(wc - fc - f_offset)
            if d < best_dist:
                best_dist = d
                best_wi = wi
        if best_wi is not None:
            paired_wl.add(best_wi)
        pairs.append({
            'id': fi + 1,
            'f_region': fr,
            'wl_region': wl_loads[best_wi] if best_wi is not None else None,
        })

    # Compute init values from first zero regions
    init_force = f_zeros[0]['force_mean'] if f_zeros else 0.0
    init_wl = {}
    if wl_zeros:
        init_wl = {fb: wl_zeros[0]['wl_means'].get(fb, np.nan) for fb in active}

    # Fill in dF, dWl for each pair
    for p in pairs:
        fr = p['f_region']
        wr = p['wl_region']
        p['dF'] = round(fr['force_mean'] - init_force, 6) if fr else np.nan
        dWl_dict = {}
        if wr:
            for fb in active:
                lv = wr['wl_means'].get(fb, np.nan)
                iv = init_wl.get(fb, np.nan)
                dWl_dict[fb] = round(lv - iv, 2) if np.isfinite(lv) and np.isfinite(iv) else np.nan
        p['dWl'] = dWl_dict

    # Collect unpaired WL regions
    unpaired_wl = [wr for wi, wr in enumerate(wl_loads) if wi not in paired_wl]

    t_force = (np.arange(len(force)) - zi) / 200.0 + f_offset

    n_paired = sum(1 for p in pairs if p['wl_region'] is not None)
    unmatched_f = sum(1 for p in pairs if p['wl_region'] is None)
    print(f"  {n_paired} steps paired, {len(unpaired_wl)} unpaired WL, {unmatched_f} unpaired force")

    # ---- Plot ----
    nrows = len(active) + 1
    fig = plt.figure(figsize=(20, 3 * nrows))
    fig.suptitle(f'Raw Data Diagnostic — {name}  (force offset={f_offset:.1f}s)',
                 fontsize=14, fontweight='bold')

    # Track selected pairs + rects for interactive editing
    selected = set(p['id'] for p in pairs if p['wl_region'] is not None)
    # pair_id -> list of Rectangle artists (WL + force)
    pair_rects = {p['id']: [] for p in pairs}

    for row_idx, fb in enumerate(active):
        ax = fig.add_subplot(nrows, 1, row_idx + 1)
        arr = wl_dict[fb]
        valid = np.isfinite(arr)

        ax.plot(sec[valid], arr[valid], '-', color=COLORS[fb], linewidth=0.5, alpha=0.7)

        # Shade WL zero regions (light green, not interactive)
        for zr in wl_zeros:
            ax.axvspan(zr['t_start'], zr['t_end'], alpha=0.06, color='green', zorder=0)

        # Shade WL loaded regions (paired = interactive)
        for p in pairs:
            wr = p['wl_region']
            if wr is None:
                continue
            pid = p['id']
            alpha = 0.25 if pid in selected else 0.12
            color = COLORS[fb] if pid in selected else 'lightgray'
            rect = ax.axvspan(wr['t_start'], wr['t_end'], alpha=alpha, color=color,
                              zorder=1, picker=True)
            rect.pair_id = pid
            rect.fb = fb
            rect.is_wl = True
            pair_rects[pid].append(rect)

            ax.annotate(str(pid), xy=((wr['t_start'] + wr['t_end']) / 2, ax.get_ylim()[1]),
                       fontsize=7, ha='center', va='bottom', color='#333333',
                       fontweight='bold')

        # Shade unpaired WL regions (no force counterpart)
        for wr in unpaired_wl:
            rect = ax.axvspan(wr['t_start'], wr['t_end'], alpha=0.12, color='orange',
                              zorder=1, hatch='//')
            rect.pair_id = None  # not interactive
            rect.is_wl = True

        rng = float(np.max(arr[valid]) - np.min(arr[valid])) if valid.sum() > 50 else 0
        mid = float((np.max(arr[valid]) + np.min(arr[valid])) / 2) if valid.sum() > 50 else 0
        if rng > 0:
            ax.set_ylim(mid - rng * 0.7, mid + rng * 0.7)
        ax.set_ylabel('WL (pm)', fontsize=9)
        ax.set_title(f'FBG{fb}  (range={rng:.0f}pm)', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)

    # Force subplot
    ax_f = fig.add_subplot(nrows, 1, nrows)
    ax_f.plot(t_force, force, '-', color='#2c3e50', linewidth=0.5, alpha=0.7)

    for p in pairs:
        fr = p['f_region']
        if fr is None:
            continue
        pid = p['id']
        t1 = fr['f_post'][0] / 200.0 + f_offset
        t2 = fr['f_post'][1] / 200.0 + f_offset
        alpha = 0.25 if pid in selected else 0.12
        color = '#2c3e50' if pid in selected else 'lightgray'
        rect = ax_f.axvspan(t1, t2, alpha=alpha, color=color, zorder=1, picker=True)
        rect.pair_id = pid
        rect.is_wl = False
        pair_rects[pid].append(rect)

        ax_f.annotate(str(pid), xy=((t1 + t2) / 2, ax_f.get_ylim()[0]),
                     fontsize=7, ha='center', va='top', color='#333333',
                     fontweight='bold')

    # Zero line (force zeroing point, in aligned time)
    ax_f.axvline(x=f_offset, color='blue', linestyle=':', linewidth=1.5, alpha=0.5)
    ax_f.annotate('zero', xy=(f_offset, ax_f.get_ylim()[1]),
                 fontsize=8, va='bottom', ha='center', color='blue')

    fr = float(np.max(force) - np.min(force))
    ax_f.set_xlabel('Time (s)  [aligned: WL & force share time axis]', fontsize=10)
    ax_f.set_ylabel('Force (N)', fontsize=10)
    ax_f.set_title(f'Force  (range={fr:.2f}N, {len(f_loads)} steps detected)', fontsize=11, fontweight='bold')
    ax_f.grid(True, alpha=0.3)

    # Also shade zero regions lightly on force plot
    for zr in f_zeros:
        t1 = zr['f_post'][0] / 200.0 + f_offset
        t2 = zr['f_post'][1] / 200.0 + f_offset
        ax_f.axvspan(t1, t2, alpha=0.06, color='green', zorder=0)

    # ---- Uniform x-axis: use WL time range ----
    x_min = 0.0
    x_max = sec[-1]
    all_axes = [fig.axes[i] for i in range(nrows)]
    for ax in all_axes:
        ax.set_xlim(x_min, x_max)

    fig.text(0.5, 0.01,
             'Click a shaded region to toggle it (gray=excluded, colored=included in save)  |  '
             'Close window to finish',
             ha='center', fontsize=9, color='gray')

    # ---- Interactive: click to toggle selection ----
    def on_pick(event):
        rect = event.artist
        pid = getattr(rect, 'pair_id', None)
        if pid is None:
            return

        if pid in selected:
            selected.discard(pid)
            new_alpha = 0.12
        else:
            selected.add(pid)
            new_alpha = 0.25

        for r in pair_rects.get(pid, []):
            r.set_alpha(new_alpha)
            if pid in selected:
                if getattr(r, 'is_wl', False):
                    r.set_color(COLORS.get(getattr(r, 'fb', active[0]), '#333'))
                else:
                    r.set_color('#2c3e50')
            else:
                r.set_color('lightgray')

        fig.canvas.draw_idle()
        print(f"  Pair {pid}: {'IN' if pid in selected else 'OUT'} "
              f"({len(selected)}/{len(pairs)} selected)")

    fig.canvas.mpl_connect('pick_event', on_pick)

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved plot to {save_path}")
        plt.close()
        return
    plt.show()

    # ---- After close: summary and save ----
    removed = set(p['id'] for p in pairs) - selected
    if removed:
        print(f"\nUnselected pairs: {sorted(removed)}")
    print(f"Selected: {len(selected)}/{len(pairs)}")

    if datapoints_dir:
        ans = input("Save detected data points? (y/N): ").strip().lower()
        if ans == 'y':
            kept = [p for p in pairs if p['id'] in selected]
            if kept:
                fname = os.path.basename(csv_path)
                # Use .csv extension for the output (same as csv_path basename)
                out_name = os.path.splitext(fname)[0] + '.csv'
                dp_path = os.path.join(datapoints_dir, out_name)
                os.makedirs(datapoints_dir, exist_ok=True)

                rows = []
                for p in kept:
                    row = {
                        'pair': p['id'],
                        'dF_N': p['dF'],
                        'loaded_F_N': round(p['f_region']['force_mean'], 6) if p['f_region'] else '',
                        'loaded_f_post': f"{p['f_region']['f_post'][0]}-{p['f_region']['f_post'][1]}" if p['f_region'] else '',
                        'loaded_wl_t': f"{p['wl_region']['t_start']:.1f}-{p['wl_region']['t_end']:.1f}s" if p['wl_region'] else '',
                    }
                    for fb in active:
                        row[f'FBG{fb}_loaded_pm'] = round(p['wl_region']['wl_means'].get(fb, np.nan), 2) if p['wl_region'] else ''
                        row[f'FBG{fb}_dWl_pm'] = p['dWl'].get(fb, np.nan)
                    rows.append(row)

                keys = ['pair', 'dF_N', 'loaded_F_N', 'loaded_f_post', 'loaded_wl_t'] + \
                       [f'FBG{fb}_{s}' for fb in active for s in ['loaded_pm', 'dWl_pm']]

                with open(dp_path, 'w', encoding='utf-8-sig', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
                    w.writeheader()
                    w.writerows(rows)
                print(f"  Saved {len(kept)} pairs to {dp_path}")
            else:
                print("  Nothing to save (all removed).")


if __name__ == '__main__':
    main()

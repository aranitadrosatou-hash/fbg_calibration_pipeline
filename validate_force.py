#!/usr/bin/env python3
"""
力预测验证工具 — 标定矩阵解耦效果验证。

用 C 矩阵从波长数据预测三轴力 (Fx, Fy, Fz)，与 iDASRD 实测力对比。
采用力台阶检测 + 事件索引对齐，不依赖绝对时间戳。

Usage:
    python validate_force.py <wavelength_csv> <force_txt> <calibration_matrix>

Example:
    python validate_force.py "E:/529test/径向-y(栅4)/20260529_170139.csv" \
        "E:/529test/径向-y(栅4)/iDASRD Channel Data 2026-05-29_17-02-35.txt" \
        "E:/529test/数据点/calibration_matrices_v2.txt" \
        --ref-sec 3.0
"""

import csv, os, re, sys
import numpy as np
from scipy import signal, interpolate
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from datetime import datetime

# ── Chinese font ──
for fname in ['Microsoft YaHei', 'SimHei', 'SimSun']:
    try:
        fm.findfont(fname, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [fname, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        pass

FBG_MAP = {1: (1, 1), 2: (2, 1), 3: (3, 1)}
DIR_NAMES = ['Fx (径向-X)', 'Fy (径向-Y)', 'Fz (轴向)']

# ═══════════════════════════════════════════════════════════════════
#  Data loading
# ═══════════════════════════════════════════════════════════════════

def load_c_matrix(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        text = f.read()
    m = re.search(r"Directions:\s*(\[.*?\])", text)
    dir_labels = eval(m.group(1)) if m else ['d1', 'd2', 'd3']

    c_start = text.find('C (N/pm)')
    lines = text[c_start:].strip().split('\n')
    data_start = next(i for i, ln in enumerate(lines)
                      if ln.strip().startswith(('径向', '轴', 'd')))

    C_rows, n_fb = [], 0
    for i in range(len(dir_labels)):
        vals = lines[data_start + i].split(':')[-1].strip().split()
        row = [0.0 if v == '~0' else float(v) for v in vals]
        C_rows.append(row)
        n_fb = max(n_fb, len(row))

    C = np.zeros((len(dir_labels), n_fb))
    for i, row in enumerate(C_rows):
        for j, v in enumerate(row):
            C[i, j] = v
    return C, dir_labels, n_fb


def load_wavelength_csv(path):
    rows, times = [], []
    with open(path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            t = datetime.strptime(row['时间'], '%Y-%m-%d %H:%M:%S.%f')
            times.append(t)
            rows.append(row)
    if not times:
        raise ValueError("No wavelength data")
    t0 = times[0]
    t_sec = np.array([(t - t0).total_seconds() for t in times])

    wl = {}
    for ch in range(1, 5):
        wl[ch] = {}
        for g in range(1, 4):
            col = f'CH{ch}-栅区{g}波长(nm)'
            vals = []
            for r in rows:
                v = r.get(col, '')
                vals.append(float(v) if v and v != '无信号' else np.nan)
            wl[ch][g] = np.array(vals)
    return t_sec, wl, t0


def load_force_txt(path):
    vals, channel = [], None
    with open(path, 'r', encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if '=' not in line:
                channel = line
                continue
            vals.append(float(line.split('=', 1)[1]))
    return np.array(vals), channel


def detect_force_direction(path):
    norm = path.replace('\\', '/').lower()
    if 'y' in norm:
        return 1
    elif 'x' in norm:
        return 0
    else:
        return 2

# ═══════════════════════════════════════════════════════════════════
#  Step detection & alignment
# ═══════════════════════════════════════════════════════════════════

def find_force_steps(y, fs, min_step_n=20):
    """
    Detect force plateaus using gradient-based edge finding.
    Returns (step_edges, step_values) where step_values[i] is the
    median force during plateau between edges[i] and edges[i+1].
    """
    # Smooth
    kernel = max(11, int(fs * 0.03))
    if kernel % 2 == 0:
        kernel += 1
    y_sm = signal.medfilt(y, kernel)

    # Gradient
    grad = np.abs(np.diff(y_sm, prepend=y_sm[0]))
    grad_sm = signal.medfilt(grad, kernel)

    prominence = max(np.std(grad_sm) * 1.5, np.max(grad_sm) * 0.08)
    peaks, _ = signal.find_peaks(grad_sm, distance=int(fs * 0.2), prominence=prominence)

    if len(peaks) < 2:
        # Fallback: split by level changes
        edges = [0]
        thresh = np.std(y_sm) * 2
        for i in range(1, len(y_sm)):
            if abs(y_sm[i] - y_sm[i - 1]) > thresh and i - edges[-1] > min_step_n:
                edges.append(i)
        if edges[-1] != len(y) - 1:
            edges.append(len(y) - 1)
        peaks = edges

    # Build step edges from peaks: midpoints between consecutive peaks
    edges = [0]
    for p in peaks:
        if p - edges[-1] > min_step_n:
            edges.append(p)
    if edges[-1] < len(y) - min_step_n:
        edges.append(len(y) - 1)

    # Extract plateau values
    steps = []
    for i in range(len(edges) - 1):
        seg = y[edges[i]:edges[i + 1]]
        if len(seg) > 3:
            steps.append(np.median(seg))

    return np.array(edges), np.array(steps)


def align_by_step_count(n_pred, n_force):
    """Use the smaller step count, trim both to match."""
    return min(n_pred, n_force)


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 4:
        print("Usage: python validate_force.py <wavelength_csv> <force_txt> "
              "<calibration_matrix> [--ref-sec SEC] [--fs RATE]")
        print("\n  --ref-sec   Seconds of initial data to use as zero-force reference (default: 3.0)")
        print("  --fs        Force data sample rate in Hz (default: auto)")
        sys.exit(1)

    args = sys.argv[1:]
    wl_path, force_path, calib_path = args[0], args[1], args[2]

    ref_sec = 3.0
    force_fs = None
    i = 3
    while i < len(args):
        if args[i] == '--ref-sec' and i + 1 < len(args):
            ref_sec = float(args[i + 1])
            i += 2
        elif args[i] == '--fs' and i + 1 < len(args):
            force_fs = float(args[i + 1])
            i += 2
        else:
            i += 1

    # ── Load calibration ──
    C, dir_labels, n_fb = load_c_matrix(calib_path)
    print(f"C matrix ({C.shape[0]} dirs x {C.shape[1]} FBGs)")
    for i_l, label in enumerate(dir_labels):
        print(f"  {label}: [{', '.join(f'{v:+.2e}' for v in C[i_l])}]")

    # ── Load wavelength ──
    t_sec, wl, t0 = load_wavelength_csv(wl_path)
    wl_fs = len(t_sec) / t_sec[-1] if t_sec[-1] > 0 else 100
    print(f"\nWavelength: {len(t_sec)} pts @ ~{wl_fs:.0f} Hz, "
          f"t0={t0.strftime('%H:%M:%S.%f')[:-3]}, duration={t_sec[-1]:.1f}s")

    # ── Compute reference wavelength from first ref_sec seconds ──
    ref_mask = t_sec < ref_sec
    if ref_mask.sum() < 5:
        ref_mask = np.ones(len(t_sec), dtype=bool)  # fallback: use all

    ref_wl = {}
    for fb in range(1, n_fb + 1):
        ch, grat = FBG_MAP[fb]
        wl_nm = wl[ch][grat]
        valid = wl_nm[ref_mask & np.isfinite(wl_nm)]
        if len(valid) > 0:
            ref_wl[fb] = np.mean(valid) * 1000  # nm → pm
        else:
            all_valid = wl_nm[np.isfinite(wl_nm)]
            ref_wl[fb] = np.mean(all_valid) * 1000 if len(all_valid) > 0 else 0

    print(f"Reference wavelengths (pm, first {ref_sec}s): "
          f"{{{', '.join(f'FBG{fb}: {v:.1f}' for fb, v in ref_wl.items())}}}")

    # ── Compute dWl & predicted forces ──
    dWl = np.zeros((n_fb, len(t_sec)))
    for fb in range(1, n_fb + 1):
        ch, grat = FBG_MAP[fb]
        wl_pm = wl[ch][grat] * 1000.0
        dWl[fb - 1] = np.where(np.isfinite(wl_pm), wl_pm - ref_wl[fb], 0.0)

    F_pred = C @ dWl
    print(f"F_pred range: Fx=[{F_pred[0].min():+.3f}, {F_pred[0].max():+.3f}], "
          f"Fy=[{F_pred[1].min():+.3f}, {F_pred[1].max():+.3f}], "
          f"Fz=[{F_pred[2].min():+.3f}, {F_pred[2].max():+.3f}] N")

    # ── Load force data ──
    force_raw, force_ch = load_force_txt(force_path)
    if force_fs is None:
        force_fs = len(force_raw) / t_sec[-1] if t_sec[-1] > 0 else 100
    force_t = np.arange(len(force_raw)) / force_fs
    print(f"Force: {len(force_raw)} pts @ {force_fs:.1f} Hz, channel={force_ch}, "
          f"duration={force_t[-1]:.1f}s")

    # ── Detect force direction ──
    force_dir = detect_force_direction(wl_path)
    print(f"Loaded direction: {DIR_NAMES[force_dir]}")

    # ═══════════════════════════════════════════════════════════════
    #  Alignment: step detection on both signals
    # ═══════════════════════════════════════════════════════════════

    # Step detect on force data
    f_edges, f_steps = find_force_steps(force_raw, force_fs)
    print(f"\nForce steps detected: {len(f_steps)}")
    print(f"  Step values (N): {[f'{v:.3f}' for v in f_steps]}")

    # Step detect on predicted force in the loaded direction
    F_load = F_pred[force_dir]
    p_steps = []
    if len(f_edges) >= 2:
        # Map force edges to wavelength time domain
        force_edge_t = f_edges / force_fs
        f_edge_interp = np.searchsorted(t_sec, force_edge_t)
        f_edge_interp = np.clip(f_edge_interp, 0, len(t_sec) - 1)

        for i in range(len(f_edge_interp) - 1):
            a, b = int(f_edge_interp[i]), int(f_edge_interp[i + 1])
            if b > a:
                p_steps.append(np.median(F_load[a:b]))

    else:
        # Fallback: step detect on predicted force directly
        p_edges, p_steps = find_force_steps(F_load, wl_fs)

    p_steps = np.array(p_steps) if len(p_steps) > 0 else np.array([])
    print(f"Predicted force steps: {len(p_steps)}")
    if len(p_steps) > 0:
        print(f"  Step values (N): {[f'{v:.3f}' for v in p_steps]}")

    # ═══════════════════════════════════════════════════════════════
    #  Time-series alignment: simple same-start assumption
    # ═══════════════════════════════════════════════════════════════

    # Interpolate force to wavelength time grid (both assumed to start at t=0)
    force_interp = np.interp(t_sec, force_t, force_raw)
    force_baseline = np.median(force_interp[t_sec < ref_sec]) if ref_mask.sum() > 0 else np.median(force_interp[:100])
    force_detrended = force_interp - force_baseline

    # ═══════════════════════════════════════════════════════════════
    #  Plot
    # ═══════════════════════════════════════════════════════════════

    csv_name = os.path.basename(wl_path)
    fig = plt.figure(figsize=(18, 12))

    # ── Left column: time series ──
    gs = fig.add_gridspec(3, 2, width_ratios=[2, 1], hspace=0.35, wspace=0.3)

    colors = ['#E74C3C', '#2980B9', '#27AE60']
    for j in range(3):
        ax = fig.add_subplot(gs[j, 0])
        ax.plot(t_sec, F_pred[j], '-', linewidth=1.2, alpha=0.9,
                color=colors[j], label=f'Predicted {DIR_NAMES[j]}')

        if j == force_dir:
            ax2 = ax.twinx()
            ax2.plot(t_sec, force_detrended, '-', linewidth=1.0, alpha=0.6,
                    color='black', label=f'Measured {force_ch}')
            ax2.set_ylabel('Measured Force (N)', fontsize=10, color='black')
            ax2.legend(loc='lower right', fontsize=8)

        ax.set_ylabel('Force (N)', fontsize=10)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.4)

        if j == force_dir:
            ax.set_title(f'{DIR_NAMES[j]} — LOADED', fontsize=12,
                        fontweight='bold', color='#D35400')
        else:
            ax.set_title(f'{DIR_NAMES[j]} — should be ~0 {chr(0x2192)} good decoupling',
                        fontsize=11, color='#7F8C8D')

    axes_bottom = fig.add_subplot(gs[2, 0])
    axes_bottom.set_xlabel('Time (s)', fontsize=11)

    # ── Right column: step comparison ──
    n_compare = min(len(f_steps), len(p_steps)) if len(p_steps) > 0 else 0
    ax_step = fig.add_subplot(gs[:, 1])
    ax_step.set_title(f'Step-by-Step Comparison ({n_compare} steps matched)',
                      fontsize=12, fontweight='bold')

    if n_compare > 0:
        f_trim = f_steps[:n_compare]
        p_trim = p_steps[:n_compare]
        ax_step.plot(range(n_compare), f_trim - f_trim[0], 's-',
                    color='black', linewidth=2, markersize=8,
                    label=f'Measured ({force_ch})')
        ax_step.plot(range(n_compare), p_trim - p_trim[0], 'o-',
                    color=colors[force_dir], linewidth=2, markersize=8,
                    label=f'Predicted {DIR_NAMES[force_dir]}')

        # R² between matched steps
        ss_res = np.sum((f_trim - p_trim)**2)
        ss_tot = np.sum((f_trim - np.mean(f_trim))**2)
        r2 = 1 - ss_res / (ss_tot + 1e-15)
        ax_step.text(0.5, 0.05, f'R²={r2:.4f} (step-level)',
                    transform=ax_step.transAxes, fontsize=11,
                    ha='center', va='bottom',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax_step.set_xlabel('Step Index', fontsize=11)
        ax_step.set_ylabel('Relative Force (N)', fontsize=11)
        ax_step.legend(fontsize=9)
        ax_step.grid(True, alpha=0.3)
    else:
        ax_step.text(0.5, 0.5, 'Insufficient steps detected\n'
                    'Try adjusting --ref-sec or --fs',
                    transform=ax_step.transAxes, fontsize=13,
                    ha='center', va='center', color='gray')

    fig.suptitle(f'Force Validation — {csv_name}\n'
                 f'C matrix from {", ".join(dir_labels)}',
                 fontsize=13, fontweight='bold')

    plt.show()


if __name__ == '__main__':
    main()

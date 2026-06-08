#!/usr/bin/env python3
"""
交互式标定数据散点+拟合线浏览器。
左右箭头翻页，q 或关闭窗口退出。

两种浏览模式:
  1. 目录浏览: plot_fits.py <dir>
     → 自动发现子文件夹（数据点/轴向, 数据点/径向x(栅1), ...），按方向组织翻页
  2. 单方向:   plot_fits.py <direction_folder>
     → 浏览一个方向的全部 per-file CSV，逐文件显示 dWl-dF 散点+拟合线
  3. 旧格式:   plot_fits.py --master <all_pairs_master.csv>
     → 从旧版 master CSV 直接读取

Usage:
    python plot_fits.py <output_root>           # browse all directions
    python plot_fits.py <direction_folder>       # browse one direction
    python plot_fits.py --master <all_pairs_master.csv>  # legacy master CSV

Examples:
    # Browse all 5 directions (auto-detect subfolders):
    python plot_fits.py "E:/529test/数据点"

    # Browse a single direction:
    python plot_fits.py "E:/529test/数据点/轴向"

    # Legacy master CSV:
    python plot_fits.py --master "E:/529test/数据点/轴向/all_pairs_master.csv"
"""

import csv, os, sys, argparse
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

for fname in ['Microsoft YaHei', 'SimHei', 'SimSun', 'Noto Sans CJK SC']:
    try:
        fm.findfont(fname, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [fname, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        continue


def load_from_directory(dirpath):
    """Load per-file CSVs from a directory. Returns {label: {fb: ...}}."""
    data = {}
    for fname in sorted(os.listdir(dirpath)):
        if not fname.endswith('.csv') or fname in ('all_pairs_master.csv', 'initial_states.csv'):
            continue
        path = os.path.join(dirpath, fname)
        rows = []
        with open(path, 'r', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row.get('dF_N', '').strip():
                    rows.append(row)

        if len(rows) < 3:
            continue

        dF = np.array([float(r['dF_N']) for r in rows])
        fbg_data = {}
        for fb in range(1, 5):
            vals = np.array([float(r.get(f'FBG{fb}_dWl_pm', 0) or 0) for r in rows])
            valid = np.isfinite(vals) & np.isfinite(dF) & (np.abs(vals) > 0.01)
            if valid.sum() >= 3:
                x, y = dF[valid], vals[valid]
                k = np.sum(x * y) / np.sum(x * x)
                r2 = 1 - np.sum((y - k * x)**2) / np.sum(y**2) if np.sum(y**2) > 0 else 0
                fbg_data[fb] = {
                    'dF': x, 'dWl': y,
                    'slope': k, 'r2': r2,
                    'all_dF': dF, 'all_dWl': vals,
                    'n_interp': sum(1 for r in rows if r.get('loaded_wl_t', '') == 'interpolated'),
                }
        if fbg_data:
            data[fname] = fbg_data
    return data


def load_from_master(master_path):
    """Load from master CSV grouped by file."""
    rows = []
    with open(master_path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('dF_N', '').strip():
                rows.append(row)

    groups = defaultdict(list)
    for r in rows:
        groups[(r['folder'], r['file'])].append(r)

    data = {}
    for (folder, fname), file_rows in groups.items():
        if len(file_rows) < 3:
            continue
        dF = np.array([float(r['dF_N']) for r in file_rows])
        fbg_data = {}
        for fb in range(1, 5):
            vals = np.array([float(r.get(f'FBG{fb}_dWl_pm', 0) or 0) for r in file_rows])
            valid = np.isfinite(vals) & np.isfinite(dF) & (np.abs(vals) > 0.01)
            if valid.sum() >= 3:
                x, y = dF[valid], vals[valid]
                k = np.sum(x * y) / np.sum(x * x)
                r2 = 1 - np.sum((y - k * x)**2) / np.sum(y**2) if np.sum(y**2) > 0 else 0
                fbg_data[fb] = {
                    'dF': x, 'dWl': y,
                    'slope': k, 'r2': r2,
                    'all_dF': dF, 'all_dWl': vals,
                    'n_interp': sum(1 for r in file_rows if r.get('loaded_wl_t', '') == 'interpolated'),
                }
        if fbg_data:
            label = f"[{folder}] {fname}"
            data[label] = fbg_data
    return data


def detect_direction_subdirs(root_dir):
    """Find subdirectories containing per-file CSVs (direction output folders).
    Returns list of (direction_name, dir_path)."""
    subdirs = []
    for name in sorted(os.listdir(root_dir)):
        full = os.path.join(root_dir, name)
        if not os.path.isdir(full):
            continue
        has_csv = any(f.endswith('.csv') and f not in ('all_pairs_master.csv', 'initial_states.csv')
                     for f in os.listdir(full))
        if has_csv:
            subdirs.append((name, full))
    return subdirs


class FitViewer:
    def __init__(self, data):
        self.data = list(data.items())
        self.n = len(self.data)
        self.idx = 0
        if self.n == 0:
            print("No data to display.")
            sys.exit(0)

        self.fig = plt.figure(figsize=(14, 10))
        self.axes = np.array([[self.fig.add_subplot(2, 2, i) for i in [1, 2]],
                               [self.fig.add_subplot(2, 2, i) for i in [3, 4]]])
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

        from matplotlib.widgets import Button
        btn_h, btn_w, btn_y = 0.05, 0.05, 0.015
        self.btn_prev = Button(self.fig.add_axes([0.44, btn_y, btn_w, btn_h]), u'◀')
        self.btn_next = Button(self.fig.add_axes([0.50, btn_y, btn_w, btn_h]), u'▶')
        self.btn_prev.on_clicked(lambda e: self.prev_file())
        self.btn_next.on_clicked(lambda e: self.next_file())

        self.lbl_ax = self.fig.add_axes([0.55, btn_y, 0.06, btn_h])
        self.lbl_ax.axis('off')
        self.lbl_text = self.lbl_ax.text(0.5, 0.5, '', transform=self.lbl_ax.transAxes,
                                          ha='center', va='center', fontsize=11, fontweight='bold')

        plt.subplots_adjust(bottom=0.09)
        self.update()

    def _set_btn_state(self):
        self.btn_prev.label.set_color('black' if self.idx > 0 else 'lightgray')
        self.btn_next.label.set_color('black' if self.idx < self.n - 1 else 'lightgray')

    def update(self):
        for ax in self.axes.flat:
            ax.clear()

        fname, fbg_data = self.data[self.idx]
        n_interp = max(d.get('n_interp', 0) for d in fbg_data.values())
        self.fig.suptitle(f"{self.idx + 1}/{self.n}  {fname}"
                          + (f"  [{n_interp} interpolated]" if n_interp > 0 else ""),
                          fontsize=13, fontweight='bold')
        self.lbl_text.set_text(f"{self.idx + 1}/{self.n}")
        self._set_btn_state()

        colors = {1: '#e74c3c', 2: '#2ecc71', 3: '#3498db', 4: '#9b59b6'}
        for fb, cdata in fbg_data.items():
            ax = self.axes[(fb - 1) // 2, (fb - 1) % 2]
            x, y = cdata['dF'], cdata['dWl']
            k, r2 = cdata['slope'], cdata['r2']

            ax.scatter(x, y, c=colors[fb], s=40, alpha=0.7,
                       edgecolors='white', linewidth=0.5, zorder=5)

            if abs(k) > 0.001:
                x_min, x_max = min(x), max(x)
                pad = (x_max - x_min) * 0.05 if x_max != x_min else 0.1
                x_fit = np.linspace(x_min - pad, x_max + pad, 100)
                ax.plot(x_fit, k * x_fit, '-', color=colors[fb], linewidth=2, alpha=0.8,
                        label=f'k={k:.1f} pm/N  R2={r2:.3f}')

            ax.axvline(x=0, color='gray', linestyle=':', alpha=0.4)
            ax.axhline(y=0, color='gray', linestyle=':', alpha=0.4)
            ax.legend(fontsize=9, loc='best')
            ax.set_xlabel('dF (N)', fontsize=10)
            ax.set_ylabel('dWl (pm)', fontsize=10)
            ax.set_title(f'FBG{fb}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)

        self.fig.canvas.draw_idle()

    def next_file(self):
        if self.idx < self.n - 1:
            self.idx += 1
            self.update()

    def prev_file(self):
        if self.idx > 0:
            self.idx -= 1
            self.update()

    def _on_key(self, event):
        if event.key in ('q', 'escape'):
            plt.close(self.fig)
        elif event.key in ('right', 'n'):
            self.next_file()
        elif event.key in ('left', 'p'):
            self.prev_file()

    def run(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Interactive calibration fit viewer')
    parser.add_argument('path', nargs='?', help='Output root directory, direction folder, or master CSV (with --master)')
    parser.add_argument('--master', action='store_true', help='Path is a master all_pairs CSV')
    args = parser.parse_args()

    if not args.path:
        print("Usage: python plot_fits.py <directory_or_csv> [--master]")
        print("  Controls: ->/Space = next, <-/Backspace = prev, q/Esc = quit")
        sys.exit(1)

    if args.master:
        data = load_from_master(args.path)
        print(f"Loaded {len(data)} files from master CSV.")
    else:
        subdirs = detect_direction_subdirs(args.path)
        if subdirs:
            # Multi-direction: load all subdirs with direction label
            data = {}
            for dir_name, dir_path in subdirs:
                dir_data = load_from_directory(dir_path)
                for fname, fbg_data in dir_data.items():
                    label = f"[{dir_name}] {fname}"
                    data[label] = fbg_data
            print(f"Loaded {len(data)} files from {len(subdirs)} directions.")
        else:
            # Single direction
            data = load_from_directory(args.path)
            if data:
                # Use folder name as label if available
                dir_name = os.path.basename(os.path.abspath(args.path))
                labeled_data = {}
                for fname, fbg_data in data.items():
                    labeled_data[f"[{dir_name}] {fname}"] = fbg_data
                data = labeled_data
            print(f"Loaded {len(data)} files from single directory.")

    if not data:
        print("No valid data found.")
        sys.exit(1)

    print("Controls: -> / Space = next file,  <- / Backspace = previous,  q / Esc = quit")
    viewer = FitViewer(data)
    viewer.run()


if __name__ == '__main__':
    main()

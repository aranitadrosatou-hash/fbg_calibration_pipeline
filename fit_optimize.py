#!/usr/bin/env python3
"""
最小包围条带拟合 — 对一个标定方向的所有数据点做优化拟合。
汇集方向文件夹内全部 per-file CSV，找到覆盖 85% 数据的最窄平行条带，
输出评估图 + 发表级图片。

两种模式:
  1. 交互浏览: fit_optimize.py <direction_data_folder>
     → 弹出图像窗口，显示拟合条带和统计信息
  2. 保存输出: fit_optimize.py <dir> --save <output_dir>
     → 无窗口，直接保存评估图和发表图到指定目录

Usage:
    python fit_optimize.py <direction_data_folder> [--save <output_dir>]

Examples:
    # Interactive view:
    python fit_optimize.py "E:/529test/数据点/轴向"

    # Save evaluation + publication figures:
    python fit_optimize.py "E:/529test/数据点/轴向" --save "E:/529test/数据点/轴向"
    python fit_optimize.py "E:/529test/数据点/径向x(栅1)" --save "E:/529test/数据点/径向x(栅1)"
"""

import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import matplotlib.font_manager as fm

# Use CJK-capable font for Chinese direction names
for fname in ['Microsoft YaHei', 'SimHei', 'SimSun', 'Noto Sans CJK SC']:
    try:
        fm.findfont(fname, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [fname, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        continue

COLORS = {1: '#e74c3c', 2: '#2ecc71', 3: '#3498db', 4: '#9b59b6'}


def load_datapoints(dirpath):
    """Load all per-file CSVs from a direction folder, pool into one row list."""
    rows = []
    n_files = 0
    for fname in sorted(os.listdir(dirpath)):
        if not fname.endswith('.csv') or fname in ('all_pairs_master.csv', 'initial_states.csv'):
            continue
        path = os.path.join(dirpath, fname)
        with open(path, 'r', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row.get('dF_N', '').strip():
                    row['_file'] = fname
                    rows.append(row)
        n_files += 1
    return rows, n_files


def strip_fit(x, y, coverage=0.85, n_slopes=200):
    """
    Find (k, b) that minimizes the strip width needed to cover `coverage`
    fraction of points. Searches slopes around the Theil-Sen estimate.

    Returns (k, b, half_width, inlier_mask, score)
    """
    x, y = np.array(x), np.array(y)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)
    if n < 5:
        return 0, 0, 0, np.ones(n, dtype=bool), 0

    slopes = []
    rng = np.random.RandomState(42)
    for _ in range(min(500, n * (n - 1) // 2)):
        i, j = rng.choice(n, 2, replace=False)
        if abs(x[i] - x[j]) > 1e-10:
            slopes.append((y[i] - y[j]) / (x[i] - x[j]))
    k0 = np.median(slopes) if slopes else 0

    k_range = max(abs(k0) * 0.5, 10)
    k_candidates = np.linspace(k0 - k_range, k0 + k_range, n_slopes)

    best_score = np.inf
    best_k, best_b, best_hw = k0, 0, 0
    best_inliers = None

    for k in k_candidates:
        p = y - k * x
        p_sorted = np.sort(p)

        window_pts = max(int(n * coverage), 2)
        min_width = np.inf
        best_center = 0
        for i in range(n - window_pts + 1):
            w = p_sorted[i + window_pts - 1] - p_sorted[i]
            if w < min_width:
                min_width = w
                best_center = (p_sorted[i + window_pts - 1] + p_sorted[i]) / 2

        hw = min_width / 2
        if hw < 0.01:
            continue

        score = hw / (coverage ** 2)

        if score < best_score:
            best_score = score
            best_k = k
            best_b = best_center
            best_hw = hw

    residuals = np.abs(y - (best_k * x + best_b))
    inliers = residuals <= best_hw * 1.01

    if inliers.sum() >= 3:
        xi, yi = x[inliers], y[inliers]
        A = np.column_stack([xi, np.ones_like(xi)])
        best_k, best_b = np.linalg.lstsq(A, yi, rcond=None)[0]
        best_hw = np.median(np.abs(yi - (best_k * xi + best_b))) * 1.5

    return best_k, best_b, best_hw, inliers, best_score


def compute_fits(rows):
    """Run strip_fit for all 4 FBGs. Returns {fb: (dF, dWl, k, b, hw, inliers, score, r2)}."""
    results = {}
    for fb in range(1, 5):
        key = f'FBG{fb}_dWl_pm'
        dF = np.array([float(r['dF_N']) for r in rows])
        dWl = np.array([float(r.get(key, 0) or 0) for r in rows])
        k, b, hw, inliers, score = strip_fit(dF, dWl)
        r2 = (1 - np.sum((dWl[inliers] - (k * dF[inliers] + b))**2) /
              (np.sum((dWl[inliers] - np.mean(dWl[inliers]))**2) + 1e-15)) if inliers.sum() > 2 else 0
        results[fb] = (dF, dWl, k, b, hw, inliers, score, r2)
    return results


def draw_evaluation_figure(results, title):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for fb in range(1, 5):
        ax = axes[(fb - 1) // 2, (fb - 1) % 2]
        dF, dWl, k, b, hw, inliers, _, _ = results[fb]

        xk, yk = dF[inliers], dWl[inliers]
        xr, yr = dF[~inliers], dWl[~inliers]

        if len(xr) > 0:
            ax.scatter(xr, yr, c='lightgray', s=30, alpha=0.5, edgecolors='gray',
                       linewidth=0.3, zorder=3, label=f'Outside band ({len(xr)})')

        ax.scatter(xk, yk, c=COLORS[fb], s=35, alpha=0.8, edgecolors='white',
                   linewidth=0.4, zorder=5, label=f'Inside band ({len(xk)})')

        x_fit = np.linspace(min(dF) * 1.05, max(dF) * 1.05, 200)
        y_fit = k * x_fit + b
        ax.plot(x_fit, y_fit, '-', color='black', linewidth=2.5, alpha=0.9, zorder=4,
                label=f'k={k:.1f} pm/N  b={b:.1f} pm')

        ax.plot(x_fit, y_fit + hw, '--', color='black', linewidth=1.2, alpha=0.5, zorder=4)
        ax.plot(x_fit, y_fit - hw, '--', color='black', linewidth=1.2, alpha=0.5, zorder=4)
        ax.fill_between(x_fit, y_fit - hw, y_fit + hw, color='gray', alpha=0.08, zorder=1)

        ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3)
        ax.legend(fontsize=8, loc='best')
        ax.set_xlabel('dF (N)', fontsize=10)
        ax.set_ylabel('dWl (pm)', fontsize=10)
        ax.set_title(f'FBG{fb}  (band half-width={hw:.0f} pm)', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig


def draw_publication_figure(results, title):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for fb in range(1, 5):
        ax = axes[(fb - 1) // 2, (fb - 1) % 2]
        dF, dWl, k, b, hw, inliers, _, r2 = results[fb]
        xi, yi = dF[inliers], dWl[inliers]

        ax.scatter(xi, yi, c=COLORS[fb], s=40, alpha=0.8, edgecolors='white',
                   linewidth=0.5, zorder=5)

        x_min, x_max = min(xi), max(xi)
        pad = (x_max - x_min) * 0.05 if x_max != x_min else 0.1
        x_fit = np.linspace(x_min - pad, x_max + pad, 200)
        y_fit = k * x_fit + b
        ax.plot(x_fit, y_fit, '-', color='black', linewidth=2.5, alpha=0.9, zorder=4)

        eq_str = (r'$\Delta W_l = ' + f'{k:.1f}' + r'\,\Delta F + '
                  + f'{b:.1f}' + r'$' + '\n' + r'$R^2 = ' + f'{r2:.4f}' + r'$')
        ax.text(0.05, 0.95, eq_str, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85,
                          edgecolor='gray', linewidth=0.5))

        ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3)
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3)
        ax.set_xlabel('dF (N)', fontsize=11)
        ax.set_ylabel('dWl (pm)', fontsize=11)
        ax.set_title(f'FBG{fb}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig


def collect_direction_dirs(root_dir):
    """Find all subdirs with per-file CSVs under root_dir."""
    skip = {'calibration_output', 'diagnostic_binning', 'diagnostic_v2', '角度力校核'}
    dirs = []
    for dname in sorted(os.listdir(root_dir)):
        dpath = os.path.join(root_dir, dname)
        if dname in skip or not os.path.isdir(dpath):
            continue
        csvs = [f for f in os.listdir(dpath)
                if f.endswith('.csv') and f not in ('all_pairs_master.csv', 'initial_states.csv')]
        if csvs:
            dirs.append((dname, dpath))
    return dirs


def process_direction(dir_path, dir_name, save_dir=None, silent=False):
    """Load, fit, and optionally save one direction. Returns (results, rows, n_files)."""
    rows, n_files = load_datapoints(dir_path)
    if not rows:
        if not silent:
            print(f"No data point files in {dir_path}")
        return None, None, None

    results = compute_fits(rows)

    if not silent:
        print(f"\n[{dir_name}] Strip Fit Results")
        print("-" * 60)
        for fb in range(1, 5):
            _, _, k, b, hw, inliers, _, r2 = results[fb]
            print(f"  FBG{fb}: k={k:.2f} pm/N, b={b:.2f} pm, band_hw={hw:.1f} pm, "
                  f"inliers={inliers.sum()}/{len(inliers)}, R2={r2:.4f}")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        eval_title = f'{dir_name} — Minimum Enclosing Strip Fit (85% coverage)'
        pub_title = f'{dir_name} — Fitted Calibration Curves'
        fig_eval = draw_evaluation_figure(results, eval_title)
        fig_pub = draw_publication_figure(results, pub_title)
        f1 = os.path.join(save_dir, f'{dir_name}_evaluation.png')
        f2 = os.path.join(save_dir, f'{dir_name}_fit.png')
        fig_eval.savefig(f1, dpi=300, bbox_inches='tight', facecolor='white')
        fig_pub.savefig(f2, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig_eval)
        plt.close(fig_pub)

        f_csv = os.path.join(save_dir, 'optimized_fit.csv')
        with open(f_csv, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['FBG', 'k_pm_per_N', 'b_pm', 'band_hw_pm', 'R2', 'n_points', 'n_inliers'])
            for fb in range(1, 5):
                _, _, k, b, hw, inliers, _, r2 = results[fb]
                w.writerow([f'FBG{fb}', round(k, 4), round(b, 2), round(hw, 2),
                           round(r2, 4), len(inliers), int(inliers.sum())])
        if not silent:
            print(f"Saved: {f_csv}")

    return results, rows, n_files


class DirectionFitViewer:
    """Interactive viewer: two separate figures with prev/next buttons."""

    def __init__(self, directions):
        self._dirs = directions
        self._idx = 0
        self._cache = {}
        self._btn_eval_prev = self._btn_eval_next = None
        self._btn_pub_prev = self._btn_pub_next = None

        self._fig_eval = plt.figure('Evaluation', figsize=(14, 11))
        self._fig_pub = plt.figure('Publication', figsize=(14, 11))

        self._fig_eval.canvas.mpl_connect('key_press_event', self._on_key)
        self._fig_pub.canvas.mpl_connect('key_press_event', self._on_key)

        self._show_current()
        plt.show()

    def _add_nav_buttons(self, fig):
        """Add prev/next buttons at the bottom of the figure."""
        fig.subplots_adjust(bottom=0.12)
        btn_w, btn_h, gap = 0.10, 0.05, 0.02
        x_center = 0.44
        ax_prev = fig.add_axes([x_center - btn_w - gap / 2, 0.03, btn_w, btn_h])
        ax_next = fig.add_axes([x_center + gap / 2, 0.03, btn_w, btn_h])
        bprev = Button(ax_prev, '< Prev')
        bnext = Button(ax_next, 'Next >')
        bprev.on_clicked(self._on_prev)
        bnext.on_clicked(self._on_next)
        return bprev, bnext

    def _clear_figure(self, fig):
        """Clear all axes without triggering TkAgg toolbar crash on clf()."""
        for ax in list(fig.axes):
            fig.delaxes(ax)
        fig.subplots_adjust(bottom=0.11)

    def _has_data(self, res):
        dF, dWl, k, b, hw, inliers, _, _ = res
        return np.any(np.abs(dWl) > 1e-6)

    def _show_current(self):
        dir_name, dir_path = self._dirs[self._idx]
        total = len(self._dirs)

        if dir_name not in self._cache:
            results, rows, n_files = process_direction(dir_path, dir_name, silent=True)
            if results is None:
                return
            self._cache[dir_name] = (results, rows, n_files)
        else:
            results, rows, n_files = self._cache[dir_name]

        # --- Evaluation figure ---
        self._clear_figure(self._fig_eval)
        title = f'[{self._idx+1}/{total}] {dir_name} — Strip Fit (85% coverage)'
        self._fig_eval.suptitle(title, fontsize=13, fontweight='bold')

        for fb in range(1, 5):
            ax = self._fig_eval.add_subplot(2, 2, fb)
            if not self._has_data(results[fb]):
                ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center',
                       fontsize=14, color='gray')
                ax.set_title(f'FBG{fb}', fontsize=12, fontweight='bold')
                continue
            dF, dWl, k, b, hw, inliers, _, _ = results[fb]
            xk, yk = dF[inliers], dWl[inliers]
            xr, yr = dF[~inliers], dWl[~inliers]
            if len(xr) > 0:
                ax.scatter(xr, yr, c='lightgray', s=30, alpha=0.5, edgecolors='gray',
                          linewidth=0.3, zorder=3, label=f'Outside ({len(xr)})')
            ax.scatter(xk, yk, c=COLORS[fb], s=35, alpha=0.8, edgecolors='white',
                      linewidth=0.4, zorder=5, label=f'Inside ({len(xk)})')
            x_fit = np.linspace(min(dF) * 1.05, max(dF) * 1.05, 200)
            y_fit = k * x_fit + b
            ax.plot(x_fit, y_fit, '-', color='black', linewidth=2.5, alpha=0.9, zorder=4,
                   label=f'k={k:.1f}  b={b:.1f}')
            ax.plot(x_fit, y_fit + hw, '--', color='black', linewidth=1.2, alpha=0.5, zorder=4)
            ax.plot(x_fit, y_fit - hw, '--', color='black', linewidth=1.2, alpha=0.5, zorder=4)
            ax.fill_between(x_fit, y_fit - hw, y_fit + hw, color='gray', alpha=0.08, zorder=1)
            ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3)
            ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3)
            ax.legend(fontsize=7, loc='best')
            ax.set_xlabel('dF (N)', fontsize=10)
            ax.set_ylabel('dWl (pm)', fontsize=10)
            ax.set_title(f'FBG{fb}  (hw={hw:.0f} pm, R²={results[fb][7]:.4f})',
                        fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.25)

        self._btn_eval_prev, self._btn_eval_next = self._add_nav_buttons(self._fig_eval)

        # --- Publication figure ---
        self._clear_figure(self._fig_pub)
        title2 = f'[{self._idx+1}/{total}] {dir_name} — Calibration Curves'
        self._fig_pub.suptitle(title2, fontsize=13, fontweight='bold')

        for fb in range(1, 5):
            ax = self._fig_pub.add_subplot(2, 2, fb)
            if not self._has_data(results[fb]):
                ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center', va='center',
                       fontsize=14, color='gray')
                ax.set_title(f'FBG{fb}', fontsize=13, fontweight='bold')
                continue
            dF, dWl, k, b, _, inliers, _, r2 = results[fb]
            xi, yi = dF[inliers], dWl[inliers]
            ax.scatter(xi, yi, c=COLORS[fb], s=40, alpha=0.8, edgecolors='white',
                      linewidth=0.5, zorder=5)
            x_min, x_max = min(xi), max(xi)
            pad = (x_max - x_min) * 0.05 if x_max != x_min else 0.1
            x_fit = np.linspace(x_min - pad, x_max + pad, 200)
            y_fit = k * x_fit + b
            ax.plot(x_fit, y_fit, '-', color='black', linewidth=2.5, alpha=0.9, zorder=4)
            eq = (r'$\Delta W_l = ' + f'{k:.1f}' + r'\,\Delta F + '
                 + f'{b:.1f}' + r'$' + '\n' + r'$R^2 = ' + f'{r2:.4f}' + r'$')
            ax.text(0.05, 0.95, eq, transform=ax.transAxes, fontsize=11,
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85,
                           edgecolor='gray', linewidth=0.5))
            ax.axvline(x=0, color='gray', linestyle=':', alpha=0.3)
            ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3)
            ax.set_xlabel('dF (N)', fontsize=11)
            ax.set_ylabel('dWl (pm)', fontsize=11)
            ax.set_title(f'FBG{fb}', fontsize=13, fontweight='bold')
            ax.grid(True, alpha=0.25)

        self._btn_pub_prev, self._btn_pub_next = self._add_nav_buttons(self._fig_pub)

        self._fig_eval.canvas.draw_idle()
        self._fig_pub.canvas.draw_idle()

        print(f"\n[{self._idx+1}/{total}] {dir_name}: "
              f"{len(rows)} pts from {n_files} files")
        for fb in range(1, 5):
            _, _, k, b, hw, inliers, _, r2 = results[fb]
            print(f"  FBG{fb}: k={k:.2f} pm/N, b={b:.2f}, hw={hw:.1f}, "
                  f"R2={r2:.4f}, inliers={int(inliers.sum())}/{len(inliers)}")

    def _on_next(self, event=None):
        self._idx = (self._idx + 1) % len(self._dirs)
        self._show_current()

    def _on_prev(self, event=None):
        self._idx = (self._idx - 1) % len(self._dirs)
        self._show_current()

    def _on_key(self, event):
        if event.key in ('pagedown', 'n', ']', 'down', 'right'):
            self._on_next()
        elif event.key in ('pageup', 'b', '[', 'up', 'left'):
            self._on_prev()
        elif event.key in ('q', 'escape'):
            plt.close(self._fig_eval)
            plt.close(self._fig_pub)


def main():
    if len(sys.argv) < 2:
        print("Usage: python fit_optimize.py <dir|--all <root>> [--save <output_dir>]")
        sys.exit(1)

    path = sys.argv[1]
    save_dir = None
    all_root = None
    args = list(sys.argv[1:])

    if '--all' in args:
        idx = args.index('--all')
        all_root = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    if '--save' in args:
        idx = args.index('--save')
        save_dir = args[idx + 1] if idx + 1 < len(args) else None
        args = args[:idx] + (args[idx + 2:] if save_dir else args[idx + 1:])

    path = args[0] if args else None

    # ---- cross-direction mode ----
    if all_root:
        if not os.path.isdir(all_root):
            print(f"Not a directory: {all_root}")
            sys.exit(1)
        directions = collect_direction_dirs(all_root)
        if not directions:
            print(f"No direction folders found under {all_root}")
            sys.exit(1)
        print(f"Loaded {len(directions)} directions from {all_root}")

        if save_dir:
            # Batch save all directions
            for dir_name, dir_path in directions:
                dout = os.path.join(save_dir, dir_name)
                process_direction(dir_path, dir_name, save_dir=dout, silent=False)
            print(f"\nDone: {len(directions)} directions saved to {save_dir}")
            return
        else:
            # Interactive mode
            viewer = DirectionFitViewer(directions)
            return

    # ---- single direction mode — auto-detect sibling directions ----
    if not path or not os.path.isdir(path):
        print(f"Not a directory: {path}")
        sys.exit(1)

    parent = os.path.dirname(os.path.abspath(path))
    directions = collect_direction_dirs(parent)
    if not directions:
        print(f"No direction folders found under {parent}")
        sys.exit(1)

    print(f"Loaded {len(directions)} directions from {parent}")

    if save_dir:
        # Batch save all directions
        for dir_name, dir_path in directions:
            dout = os.path.join(save_dir, dir_name)
            process_direction(dir_path, dir_name, save_dir=dout, silent=False)
        print(f"\nDone: {len(directions)} directions saved to {save_dir}")
        return
    else:
        viewer = DirectionFitViewer(directions)
        return


if __name__ == '__main__':
    main()

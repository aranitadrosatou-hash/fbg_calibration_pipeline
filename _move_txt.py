"""一次性工具：按时间戳匹配，将 TXT 力文件从源目录移动到对应方向文件夹。

用法: 修改 base 和 dirs 变量后直接运行。
     python _move_txt.py

原理: 遍历目标方向文件夹的 CSV，提取时间戳；再遍历源目录的 TXT，
     找到时间差最小的 CSV 所在方向，将 TXT 移过去（120s 内有效）。
"""
import os, re, shutil
from datetime import datetime

base = r'E:\529test'
txf = os.path.join(base, '检测')
dirs = ['轴向', '径向x(栅1)', '径向y(栅2)', '径向-x(栅3)', '径向-y(栅4)']

# Collect all CSVs in direction folders
csv_map = {}  # timestamp -> (csv_path, dir_name)
for d in dirs:
    dp = os.path.join(base, d)
    if not os.path.isdir(dp):
        continue
    for f in os.listdir(dp):
        if not f.endswith('.csv'):
            continue
        m = re.search(r'(\d{8}_\d{6})', f)
        if m:
            csv_map[m.group(1)] = (os.path.join(dp, f), d)

# Match each TXT to nearest CSV
moves = []
for f in sorted(os.listdir(txf)):
    if not f.endswith('.txt'):
        continue
    m = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', f)
    if not m:
        continue
    tts = datetime.strptime(m.group(1), '%Y-%m-%d_%H-%M-%S')

    best_d, best_diff = None, 9999
    for cts_str, (cp, dn) in csv_map.items():
        cts = datetime.strptime(cts_str, '%Y%m%d_%H%M%S')
        diff = abs((tts - cts).total_seconds())
        if diff < best_diff:
            best_diff = diff
            best_d = dn

    src = os.path.join(txf, f)
    if best_diff < 120:
        dst = os.path.join(base, best_d, f)
        moves.append((src, dst, best_diff))
        print(f'  {f} -> [{best_d}] (dt={best_diff:.0f}s)')
    else:
        print(f'  {f} -> NO MATCH (best dt={best_diff:.0f}s)')

for src, dst, dt in moves:
    shutil.move(src, dst)

print(f'\nMoved {len(moves)} files.')

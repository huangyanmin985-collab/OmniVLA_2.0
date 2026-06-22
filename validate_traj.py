#!/usr/bin/env python3
"""
validate_traj.py — 采集轨迹数据质量校验

用法：
  python3 validate_traj.py [pkl路径]
  # 默认校验 collected_data/train/traj_000000.pkl

检查项：文件完整性 / 四路长度一致 / 可训练样本数 / 相机黑帧 /
雷达点数 / NaN-Inf / 编码器运动 / 夹爪动作 / 速度饱和 / 轨迹分段。
"""
import pickle
import sys
from pathlib import Path

import numpy as np

DEFAULT = "/home/nvidia/workspace/driver_hym/collected_data/train/traj_000000.pkl"
path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT

with open(path, "rb") as f:
    f.seek(-1, 2)
    last = f.read(1)
print(f"文件: {path}  ({Path(path).stat().st_size/1e6:.1f} MB)")
print(f"[1] pickle 结尾: {last} -> {'完整' if last == b'.' else '可能截断!!'}")

t = pickle.load(open(path, "rb"))
print(f"[2] keys: {list(t.keys())}")
print(f"    task_id={t.get('task_id')} | modality_id={t.get('modality_id')}")
print(f"    prompt='{t.get('language_prompt')}'")

cam = t["camera_frames"]
radar = t["radar_frames"]
enc = np.asarray(t["encoder_xyz"])
act = np.asarray(t["actions"])
n = [len(cam), len(radar), len(enc), len(act)]
print(f"[3] 长度: camera={n[0]} radar={n[1]} encoder={n[2]} actions={n[3]} -> "
      f"{'一致' if len(set(n)) == 1 else '不一致!!'}")

T = len(enc)
CTX, CHUNK = 3, 8
n_samples = max(0, T - CTX - CHUNK)
print(f"[4] 可训练样本数 (T-{CTX}-{CHUNK}) = {n_samples} -> "
      f"{'OK' if n_samples > 0 else '太短，无法产生训练样本!!'}")

c0 = cam[0]
means = [float(np.mean(c)) for c in cam]
print(f"[5] 相机帧0: shape={getattr(c0, 'shape', None)} dtype={getattr(c0, 'dtype', None)} "
      f"亮度 min={min(means):.1f} max={max(means):.1f} "
      f"-> {'可能有黑帧' if min(means) < 5 else '正常'}")

rn = [len(r) for r in radar]
print(f"[6] 雷达帧0: shape={getattr(radar[0], 'shape', None)} 点数 min={min(rn)} max={max(rn)}")

print(f"[7] encoder NaN/Inf: {np.isnan(enc).any() or np.isinf(enc).any()} | "
      f"actions NaN/Inf: {np.isnan(act).any() or np.isinf(act).any()}")

labels = ["X大车", "Y小车", "Z起升"]
print("\n[8] 编码器 XYZ 运动:")
for i, lb in enumerate(labels):
    col = enc[:, i]
    print(f"    {lb}: start={col[0]:.3f} end={col[-1]:.3f} "
          f"min={col.min():.3f} max={col.max():.3f} 幅度={col.max() - col.min():.3f}")

grip = act[:, 3]
trans = np.where(np.diff(grip) != 0)[0]
print(f"\n[9] 夹爪 actions[:,3] 取值={np.unique(grip)} 切换{len(trans)}次 @ {trans.tolist()}")
print(f"    -> {'有夹取动作' if set(np.unique(grip).tolist()) >= {-1.0, 1.0} else '全程未夹取'}")

print("\n[10] 速度通道 actions[:,0:3] (归一化, 饱和=信息丢失):")
for i, lb in enumerate(labels):
    v = act[:, i]
    nz = int((np.abs(v) > 1e-6).sum())
    sat = int((np.abs(v) >= 0.999).sum())
    print(f"    {lb}: min={v.min():.3f} max={v.max():.3f} 非零={nz}/{T} 饱和={sat}"
          f"{'  <-- 饱和过多!' if nz and sat / max(nz, 1) > 0.3 else ''}")

print("\n[11] 轨迹分段采样:")
idxs = np.linspace(0, T - 1, 9).astype(int)
print(f"    {'step':>5} {'X大车':>10} {'Y小车':>10} {'Z起升':>8} {'夹爪':>5}")
for k in idxs:
    print(f"    {k:>5} {enc[k, 0]:>10.1f} {enc[k, 1]:>10.1f} {enc[k, 2]:>8.3f} {grip[k]:>5.0f}")

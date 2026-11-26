import numpy as np


def polyline_distance(p, path):
    """点 p 到参考路径折线的最近欧氏距离（3D，含楼层高度）。
    返回 (最近距离, 沿参考路径的进度弧长, 参考路径总长)。"""
    p = np.asarray(p, dtype=np.float64)
    path = np.asarray(path, dtype=np.float64)
    if len(path) == 1:
        return float(np.linalg.norm(p - path[0])), 0.0, 0.0
    a, b = path[:-1], path[1:]
    ab = b - a
    seg_len = np.linalg.norm(ab, axis=1)
    t = np.einsum('ij,ij->i', p - a, ab) / np.maximum(seg_len ** 2, 1e-9)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d = np.linalg.norm(p - proj, axis=1)
    k = int(np.argmin(d))
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    prog = cum[k] + t[k] * seg_len[k]
    return float(d[k]), float(prog), float(cum[-1])
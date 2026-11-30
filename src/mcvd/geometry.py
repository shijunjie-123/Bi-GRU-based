"""UA 中心坐标网格采样，剔除与 Tx、Rx 重叠的位置。"""
import numpy as np


def valid_ua_centers(d, r_rx, r_u, region, interval):
    """返回形状 (Ncoord, 2) 的合法 UA 中心坐标（um）。

    Tx 为原点处的点源，Rx 圆心为 (d, 0)。
    合法条件为 ||pu|| > r_u 且 ||pu - pRx|| > r_u + r_rx。
    """
    lo, hi = region
    n = int(round((hi - lo) / interval)) + 1
    axis = lo + interval * np.arange(n)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    d_tx = np.linalg.norm(pts, axis=1)
    d_rx = np.linalg.norm(pts - np.array([d, 0.0]), axis=1)
    mask = (d_tx > r_u) & (d_rx > r_u + r_rx)
    return pts[mask]

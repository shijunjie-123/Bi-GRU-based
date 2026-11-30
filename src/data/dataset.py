"""数据集构造（式 5-9）与 4:1:1 划分。"""
import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset

from src.mcvd.geometry import valid_ua_centers
from src.mcvd.simulator import simulate_arrivals


def build_dataset(cfg, d, dt_ms, device):
    """为距离 d (um) 与时间步 dt_ms (ms) 生成完整数据集 C_d^{dt}。

    返回 (X, Y)。X 为 (N, K, 2) 的 int16 张量，Y 为 (N, 2) 的 float32 张量，均在 CPU。
    """
    ch, ds = cfg.channel, cfg.dataset
    centers = valid_ua_centers(d, ch.r_rx_um, ch.r_u_um,
                               ds.region_um, ds.coord_interval_um)
    # 每个坐标重复 Ntrial 次
    labels = np.repeat(centers, ds.n_trial, axis=0)
    labels_t = torch.from_numpy(labels).float()

    xs = []
    bs = ds.sim_batch_trials
    for i in range(0, len(labels_t), bs):
        batch = labels_t[i:i + bs]
        counts = simulate_arrivals(
            batch, d, dt_ms * 1e-3, ch.num_molecules, ch.num_steps,
            ch.diffusion_um2_s, ch.r_rx_um, ch.r_u_um, device=device)
        xs.append(counts.cpu())
    return torch.cat(xs, dim=0), labels_t


def split_dataset(X, Y, ratio):
    """随机划分为互不相交的训练、验证、测试集。"""
    n = len(X)
    perm = torch.randperm(n)
    total = float(sum(ratio))
    n_tr = int(n * ratio[0] / total)
    n_va = int(n * ratio[1] / total)
    idx = (perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:])
    return [(X[i], Y[i]) for i in idx]


class Standardizer:
    """用训练集统计量对两个通道分别标准化。"""

    def fit(self, X):
        x = X.float()
        self.mean = x.mean(dim=(0, 1))
        self.std = x.std(dim=(0, 1)).clamp_min(1e-6)
        return self

    def __call__(self, X):
        return (X.float() - self.mean) / self.std


def make_tensor_dataset(X, Y, standardizer) -> Dataset:
    return TensorDataset(standardizer(X), Y)

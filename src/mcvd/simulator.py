"""GPU 向量化的 2-D 漂移无关 MCvD 粒子仿真（式 1、2）。"""
import math

import torch


@torch.no_grad()
def simulate_arrivals(ua_centers, d, dt, num_molecules, num_steps,
                      diffusion, r_rx, r_u, device="cuda"):
    """并行仿真多个 trial。

    参数
        ua_centers: (B, 2) 张量，每个 trial 的 UA 中心（um）。
        dt: 时间步长（s）。diffusion: um^2/s。
    返回
        (B, K, 2) 的 int16 张量，最后一维依次为北侧、南侧吸收计数。
    UA 吸收分子但不计数。Rx 吸收分子后该分子不再参与后续步。
    """
    ua = ua_centers.to(device=device, dtype=torch.float32)
    B = ua.shape[0]
    M = num_molecules
    sigma = math.sqrt(2.0 * diffusion * dt)
    p_rx = torch.tensor([d, 0.0], device=device)

    pos = torch.zeros(B, M, 2, device=device)       # 全部从 Tx 出发
    alive = torch.ones(B, M, dtype=torch.bool, device=device)
    counts = torch.zeros(B, num_steps, 2, dtype=torch.int16, device=device)

    for k in range(num_steps):
        pos = pos + sigma * torch.randn_like(pos)
        in_ua = (pos - ua[:, None, :]).norm(dim=-1) <= r_u
        in_rx = (pos - p_rx).norm(dim=-1) <= r_rx
        hit = alive & in_rx & ~in_ua
        north = hit & (pos[..., 1] >= 0)
        south = hit & (pos[..., 1] < 0)
        counts[:, k, 0] = north.sum(dim=1).to(torch.int16)
        counts[:, k, 1] = south.sum(dim=1).to(torch.int16)
        alive = alive & ~in_ua & ~in_rx
    return counts

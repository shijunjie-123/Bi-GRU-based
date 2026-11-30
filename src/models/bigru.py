"""Bi-GRU 定位预测器（Fig. 3）。"""
import torch
import torch.nn as nn


class BiGRULocalizer(nn.Module):
    def __init__(self, input_size=2, hidden_size=256, num_layers=1,
                 head_dims=(1024, 512, 128), dropout=0.2, out_dim=2):
        super().__init__()
        self.encoder = nn.GRU(input_size, hidden_size, num_layers=num_layers,
                              batch_first=True, bidirectional=True)
        feat = 2 * hidden_size * 2           # [h_K^bid, 全局最大池化] 共 1024
        layers, prev = [], feat
        for h in head_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h),
                       nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        """x: (B, K, 2)，返回 (B, 2) 的预测坐标。"""
        h, _ = self.encoder(x)               # (B, K, 512)
        h_last = h[:, -1, :]                 # 末步双向状态
        h_max = h.max(dim=1).values          # 全局最大池化
        g = torch.cat([h_last, h_max], dim=-1)
        return self.head(g)

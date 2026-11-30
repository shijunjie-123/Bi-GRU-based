"""单个 (d, dt) 的 Bi-GRU 训练、验证与测试。"""
import copy

import torch
from torch.utils.data import DataLoader

from src.data.dataset import (Standardizer, build_dataset,
                              make_tensor_dataset, split_dataset)
from src.eval.metrics import mean_error, mse_loss, threshold_accuracy
from src.models.bigru import BiGRULocalizer


def build_model(cfg):
    m = cfg.model
    return BiGRULocalizer(2, m.hidden_size, m.num_gru_layers,
                          tuple(m.head_dims), m.dropout)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).cpu())
        trues.append(y)
    return torch.cat(preds), torch.cat(trues)


def train_and_evaluate(cfg, d, dt_ms, test=False, verbose=False):
    """生成数据、训练并返回结果字典。

    返回键包括 val_mse、train_curve，以及 test=True 时的 test_error 和 acc。
    以验证集 MSE 最小的 epoch 作为最终模型。
    """
    device = cfg.device
    X, Y = build_dataset(cfg, d, dt_ms, device)
    (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = split_dataset(X, Y, cfg.dataset.split)
    std = Standardizer().fit(Xtr)

    bs, nw = cfg.train.batch_size, cfg.train.num_workers
    tr = DataLoader(make_tensor_dataset(Xtr, Ytr, std), bs, shuffle=True,
                    num_workers=nw, drop_last=True)
    va = DataLoader(make_tensor_dataset(Xva, Yva, std), bs, num_workers=nw)
    te = DataLoader(make_tensor_dataset(Xte, Yte, std), bs, num_workers=nw)

    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)

    best_val, best_state, curve = float("inf"), None, []
    for epoch in range(cfg.train.epochs):
        model.train()
        total, n = 0.0, 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            loss = mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            n += len(x)
        curve.append(total / n)
        p, t = predict(model, va, device)
        val = mse_loss(p, t).item()
        if val < best_val:
            best_val, best_state = val, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"d={d} dt={dt_ms}ms epoch {epoch + 1} "
                  f"train={curve[-1]:.4f} val={val:.4f}")

    result = {"d": d, "dt_ms": dt_ms, "val_mse": best_val, "train_curve": curve}
    if test:
        model.load_state_dict(best_state)
        p, t = predict(model, te, device)
        result["test_error"] = mean_error(p, t).item()
        result["acc"] = {str(eta): threshold_accuracy(p, t, eta).item()
                         for eta in cfg.eval.eta_um}
    return result

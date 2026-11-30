"""评价指标（式 11-15）。"""
import torch


def mse_loss(pred, true):
    return ((pred - true) ** 2).sum(dim=-1).mean()


def localization_errors(pred, true):
    """逐样本欧氏误差 eps (式 12)。"""
    return (pred - true).norm(dim=-1)


def mean_error(pred, true):
    return localization_errors(pred, true).mean()


def threshold_accuracy(pred, true, eta):
    """ACC(eta) (式 14, 15)。"""
    return (localization_errors(pred, true) <= eta).float().mean()

"""配置加载与随机种子工具。"""
from types import SimpleNamespace

import numpy as np
import torch
import yaml


def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    return obj


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return _to_ns(yaml.safe_load(f))


def set_seed(seed):
    """seed 为 None 时不固定随机性。"""
    if seed is None:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

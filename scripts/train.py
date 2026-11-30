"""训练并测试单个 (d, dt)。

用法  python scripts/train.py --d 10 --dt 5.0
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import load_config, set_seed
from src.training.trainer import train_and_evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--d", type=float, required=True)
    ap.add_argument("--dt", type=float, required=True, help="时间步长，单位 ms")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    res = train_and_evaluate(cfg, args.d, args.dt, test=True, verbose=True)

    os.makedirs(cfg.output_dir, exist_ok=True)
    out = os.path.join(cfg.output_dir, f"train_d{args.d:g}_dt{args.dt:g}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"test error={res['test_error']:.4f} um, acc={res['acc']}")


if __name__ == "__main__":
    main()

"""对每个传输距离执行分层搜索，并用 Δt*(d) 训练测试。

用法  python scripts/search_step.py [--distances 10 12]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import load_config, set_seed
from src.search.hierarchical import hierarchical_search
from src.training.trainer import train_and_evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--distances", type=float, nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    distances = args.distances or cfg.channel.distances_um
    os.makedirs(cfg.output_dir, exist_ok=True)
    out = os.path.join(cfg.output_dir, "dt_selection.json")

    results = {}
    for d in distances:
        def eval_fn(dt_ms, d=d):
            return train_and_evaluate(cfg, d, dt_ms)["val_mse"]

        sel = hierarchical_search(eval_fn, cfg.search)
        final = train_and_evaluate(cfg, d, sel["best_dt_ms"], test=True)
        results[str(d)] = {
            "best_dt_ms": sel["best_dt_ms"],
            "multiplier": sel["best_dt_ms"] / cfg.channel.dt_ref_ms,
            "cache": {str(k): v for k, v in sel["cache"].items()},
            "test_error": final["test_error"],
            "acc": final["acc"],
        }
        print(f"d={d:g} um  dt*={sel['best_dt_ms']} ms  "
              f"err={final['test_error']:.4f} um")
        with open(out, "w", encoding="utf-8") as f:   # 每个距离后增量保存
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

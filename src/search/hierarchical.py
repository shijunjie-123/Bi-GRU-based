"""分层搜索的距离专属时间步选择（Algorithm 1，式 3、4）。"""
from typing import Callable, Dict, List


def _key(dt):
    return round(float(dt), 6)


def initial_candidates(delta0, n0):
    """T_{0,d} = {lambda * delta0 | lambda = 1..N0}。"""
    return [_key(l * delta0) for l in range(1, n0 + 1)]


def layer_candidates(center, layer, delta0, offsets, dt_min, dt_max):
    """式 (4)：T_{l+1,d} = {center + q * delta0 / prod_{a<=l}(|K_a|-1)}。"""
    denom = 1
    for a in range(layer + 1):
        denom *= (len(offsets[a]) - 1)
    step = delta0 / denom
    cands = [center + q * step for q in offsets[layer]]
    return [_key(c) for c in cands if dt_min <= c <= dt_max]


def hierarchical_search(eval_fn: Callable[[float], float], scfg) -> Dict:
    """对单个距离执行搜索。

    eval_fn(dt_ms) 返回验证 MSE（训练一个 Bi-GRU）。
    scfg 为 config.search。返回含 best_dt_ms 与 cache 的字典。
    """
    cache: Dict[float, float] = {}

    def score(cands: List[float]):
        for dt in cands:
            if dt not in cache:        # 只评估未评估过的候选
                cache[dt] = eval_fn(dt)
        return min(cands, key=lambda c: cache[c])

    best = score(initial_candidates(scfg.delta0_ms, scfg.n0))
    for layer in range(scfg.num_layers):
        cands = layer_candidates(best, layer, scfg.delta0_ms, scfg.offsets,
                                 scfg.dt_min_ms, scfg.dt_max_ms)
        best = score(cands)
    return {"best_dt_ms": best, "cache": cache}

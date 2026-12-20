import numpy as np

from src.common import NONE, V, require
from src.evaluation.metrics import metrics
from src.inference.decode import choose, ensemble, labels


def optimum(rows, pool):
    # Один проход по порогам для всех вертикалей.
    avail = [
        (pool[r.id][0]["score"], V.index(r.v), r.target == pool[r.id][0]["text"])
        for r in rows
        if pool[r.id]
    ]
    if not avail:
        return 0.0, {}
    scores, idx, ok = map(np.array, zip(*sorted(avail, reverse=True)))
    require(np.isfinite(scores).all(), "Некорректная оценка")
    grid = np.r_[np.nextafter(scores[0], np.inf), scores[np.r_[scores[1:] != scores[:-1], True]]]
    steps = np.r_[0, np.flatnonzero(np.r_[scores[1:] != scores[:-1], True]) + 1]
    total = np.zeros(len(grid))
    local = {}
    for j, v in enumerate(V):
        t = sum(r.positive for r in rows if r.v == v)
        take = idx == j
        if not t or not take.any():
            continue
        p = np.r_[0, take.cumsum()][steps]
        c = np.r_[0, (take & ok).cumsum()][steps]
        f = 2 * c / (p + t)
        total += f
        best = int(f.argmax())
        local[v] = (float(grid[best] if best else np.nextafter(scores[take][0], np.inf)), t)
    return float(grid[total.argmax()]), local


def thresholds(rows, pool, modes):
    g, local = optimum(rows, pool)
    result = {}
    for mode in modes:
        ts = {}
        for v in V:
            if mode == "zero":
                ts[v] = 0.0
            elif mode == "global" or v not in local:
                ts[v] = g
            else:
                t, n = local[v]
                w = n / (n + int(mode))
                ts[v] = w * t + (1 - w) * g
        result[mode] = ts
    return result


def calibrate(rows, folds, pools, settings, method=None, component_modes=None):
    modes = (["global", *map(str, settings["regularization"])] if settings["M1"] else []) + ["zero"]
    predictions = {m: {} for m in modes}
    held_pool = {}

    def combine(fit):
        if not method:
            return pools[0], []
        ts = [thresholds(fit, p, [m])[m] for p, m in zip(pools, component_modes)]
        return ensemble(rows, pools, ts, method), ts

    for f in range(5):
        fit = [r for r in rows if folds[r.id] != f]
        dev = [r for r in rows if folds[r.id] == f]
        require({r.raw for r in fit}.isdisjoint(r.raw for r in dev), "Пересечение фолдов")
        pool, _ = combine(fit)
        held_pool.update({r.id: pool[r.id] for r in dev})
        for m, ts in thresholds(fit, pool, modes).items():
            predictions[m].update(labels(choose(dev, pool, ts)))
    scores = {m: metrics(rows, p) for m, p in predictions.items()}
    best = modes[0]
    comparisons = {}
    for mode in modes[1:]:
        comparison = bootstrap(rows, predictions[mode], predictions[best], settings["bootstrap"])
        comparisons[mode] = dict(parent=best, **comparison)
        if comparison["ci"][0] > 0:
            best = mode
    full, ts = combine(rows)
    result = dict(
        mode=best,
        metrics=scores[best],
        comparison=scores,
        paired=comparisons,
        thresholds=thresholds(rows, full, [best])[best],
        components=ts,
    )
    return result, predictions[best], held_pool


def bootstrap(rows, candidate, parent, repeats=2000):
    rng = np.random.default_rng(42)
    delta = []
    for v in V:
        t = sum(r.positive for r in rows if r.v == v)
        counts = np.zeros((repeats, 2, 2), dtype=np.int32)
        for flag in (False, True):
            group = [r for r in rows if r.v == v and r.positive == flag]
            if not group:
                continue
            data = np.array(
                [
                    [(p[r.id] != NONE, flag and p[r.id] == r.target) for p in (candidate, parent)]
                    for r in group
                ],
                dtype=np.int8,
            )
            # Категории пар исходов имеют точное мультиномиальное распределение.
            patterns, n = np.unique(data.reshape(len(group), 4), axis=0, return_counts=True)
            draws = rng.multinomial(len(group), n / len(group), size=repeats)
            counts += (draws @ patterns).reshape(repeats, 2, 2).astype(np.int32)
        f = 2 * counts[:, :, 1] / (counts[:, :, 0] + t)
        delta.append(f[:, 0] - f[:, 1])
    a, b = [metrics(rows, p) for p in (candidate, parent)]
    return dict(
        delta=a["macro"] - b["macro"],
        ci=np.quantile(np.mean(delta, axis=0), [0.025, 0.975]).tolist(),
        services=a["vertical"]["Services"]["F1"] - b["vertical"]["Services"]["F1"],
        services_ci=np.quantile(delta[-1], [0.025, 0.975]).tolist(),
    )

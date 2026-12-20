"""Two CPU CatBoost models followed by a logistic selector."""

import math

import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from src.features import PARAMS, Data, enriched

from src.common import require
from src.evaluation.metrics import valid
from src.inference.decode import top

CAT = ("meta", "oof_joint")
NAMES = (*CAT, "no_bce_1337", "M6_2026")


def isolated(left, right):
    require(
        {r.id for r in left}.isdisjoint(r.id for r in right)
        and {r.raw for r in left}.isdisjoint(r.raw for r in right),
        "Group leakage",
    )


def check_pool(rows, pool):
    require(set(pool) == {r.id for r in rows} and len(rows) == len(pool), "Candidate IDs")
    for r in rows:
        cs = pool[r.id]
        require(len({c["text"] for c in cs}) == len(cs), "Duplicate candidate")
        for c in cs:
            valid(r, c)
            require(
                all(math.isfinite(c[k]) for k in ("score", "margin", "repeat", "windows")), r.id
            )
    return pool


def joint(rows, pools):
    pool, vectors = {}, {}
    for r in rows:
        pair = [pools[name][r.id] for name in ("E1", "M6")]
        group = top((c for cs in pair for c in cs), k=20)
        pool[r.id] = group
        vectors[r.id] = list(enriched(r, group, service=True))
        for c, x in zip(group, vectors[r.id]):
            ranks = []
            for cs in pair:
                item = next(((j, a) for j, a in enumerate(cs, 1) if a["text"] == c["text"]), None)
                if item:
                    j, a = item
                    x.extend(
                        [a["score"], j, a["margin"], a["score"] - cs[0]["score"], 0, a["answer"]]
                    )
                    ranks.append(j)
                else:
                    x.extend([-100, 11, -100, -100, 1, 0])
            x.extend([int(len(ranks) == 2), int(ranks == [1, 1])])
    return Data(rows, pool, vectors=vectors)


def dialogue(rows, pools, training=False):
    width = next(len(next(enriched(r, cs, True))) + 1 for r in rows if (cs := pools["E1"][r.id]))
    # The class is the first model with an exact top-1, or NONE.
    data, choices, targets = [], [], []
    for r in rows:
        x, items = [], []
        for name in ("E1", "M6"):
            cs = pools[name][r.id]
            items.append(cs[0] if cs else None)
            x.extend([*next(enriched(r, cs, True)), 1] if cs else [0] * width)
        values = [c["text"] if c else None for c in items]
        x.append(int(values[0] == values[1]))
        data.append(x)
        choices.append(items)
        if training:
            targets.append(values.index(r.target) + 1 if r.target in values else 0)
    return np.asarray(data), choices, targets


def predict_meta(model, rows, pools):
    dev, choices, _ = dialogue(rows, pools)
    result = {}
    for r, p, items in zip(rows, model.predict_proba(dev), choices):
        by_text = {}
        for c, confidence in zip(items, p[1:]):
            if c:
                value = by_text.setdefault(c["text"], dict(c, score=0.0))
                value["score"] += float(confidence)
        result[r.id] = top(by_text.values())
    return result


def crossfit(rows, groups, pools):
    """Refit both second-level models without the current outer fold's targets."""
    assignment = {key: i for i, (_, _, ids) in enumerate(groups) for key in ids}
    require(
        len(groups) == 5 and sum(len(g[2]) for g in groups) == len(rows) == len(assignment),
        "Coverage",
    )
    fold = np.array([assignment[r.id] for r in rows])
    x, choices, y = dialogue(rows, pools, training=True)
    y = np.asarray(y)
    data = joint(rows, pools)
    keys = [r.id for r in rows]
    owner = np.repeat(np.arange(len(keys)), [len(data.pool[k]) for k in keys])
    vectors = np.asarray([f for k in keys for f in data.x[k]], dtype=np.float32)
    targets = np.asarray([int(c["text"] == r.target) for r in rows for c in data.pool[r.id]])
    weights = np.asarray([1 / len(cs) for cs in data.pool.values() for _ in cs])
    del data.x
    meta, ranked = {}, {}
    for i in range(5):
        held = fold == i
        valid = np.flatnonzero(held)
        isolated([rows[j] for j in valid], [rows[j] for j in np.flatnonzero(~held)])
        print(f"CPU CatBoost fold {i + 1}/5", flush=True)
        gate = CatBoostClassifier(**PARAMS).fit(x[~held], y[~held])
        require(list(gate.classes_) == [0, 1, 2], "Meta classes")
        for j, p in zip(valid, gate.predict_proba(x[held]), strict=True):
            scores = {}
            for c, prob in zip(choices[j], p[1:], strict=True):
                if c:
                    item = scores.setdefault(c["text"], dict(c, score=0.0))
                    item["score"] += float(prob)
            meta[keys[j]] = top(scores.values())
        take = held[owner]
        model = CatBoostClassifier(**PARAMS).fit(
            vectors[~take], targets[~take], sample_weight=weights[~take]
        )
        scores = iter(model.predict_proba(vectors[take])[:, 1])
        for j in valid:
            key = keys[j]
            ranked[key] = top((dict(c, score=float(next(scores))) for c in data.pool[key]), k=3)
    return {"meta": check_pool(rows, meta), "oof_joint": check_pool(rows, ranked)}


def union(rows, pools):
    candidates, values, targets, owners, first = [], [], [], [], []
    for i, r in enumerate(rows):
        group = {}
        for j, p in enumerate(pools):
            for rank, c in enumerate(p[r.id]):
                if c["text"] not in group:
                    group[c["text"]] = len(values)
                    candidates.append(c)
                    values.append([-np.inf] * len(pools))
                    targets.append(int(c["text"] == r.target))
                    owners.append(i)
                    first.append(0)
                at = group[c["text"]]
                values[at][j] = c["score"]
                first[at] += int(rank == 0)
    return (
        candidates,
        np.asarray(values),
        np.asarray(targets),
        np.asarray(owners),
        np.asarray(first),
    )


def leaders(rows, candidates, owners, scores):
    # Stable first maximum per dialogue.
    result = {r.id: [] for r in rows}
    maxima = np.full(len(rows), -np.inf)
    np.maximum.at(maxima, owners, scores)
    for i in np.flatnonzero(scores == maxima[owners]):
        key = rows[owners[i]].id
        if not result[key]:
            result[key] = [dict(candidates[i], score=float(scores[i]))]
    return result


def scaled_union(rows, pools, names, select, joint_k=1):
    # For the selector each component proposes exactly one string or abstains.
    inputs = []
    for n in names:
        k = (joint_k if n == "oof_joint" else 1) if select else 3
        inputs.append({r.id: pools[n][r.id][:k] for r in rows})
    cs, raw, y, owner, first = union(rows, inputs)
    for j, name in enumerate(names):
        if name in CAT:
            present = np.isfinite(raw[:, j])
            raw[present, j] = logit(np.clip(raw[present, j], 1e-7, 1 - 1e-7))
    return cs, raw, y, owner, first


def rerank(model, data):
    vectors = np.asarray([f for _, _, fs in data.items() for f in fs])
    scores = iter(model.predict_proba(vectors)[:, 1])
    return {r.id: top(dict(c, score=float(next(scores))) for c in cs) for r, cs, _ in data.items()}


def fit_lower(fit, raw, folder):
    x, _, y = dialogue(fit, raw, training=True)
    model = CatBoostClassifier(**PARAMS).fit(Pool(x, np.asarray(y)))
    model.save_model(str(folder / "meta.cbm"))
    data = joint(fit, raw)
    x, y, w = [], [], []
    for r, cs, fs in data.items():
        for c, f in zip(cs, fs, strict=True):
            x.append(f)
            y.append(int(c["text"] == r.target))
            w.append(1 / len(cs))
    model = CatBoostClassifier(**PARAMS).fit(Pool(np.asarray(x), np.asarray(y), weight=w))
    model.save_model(str(folder / "oof_joint.cbm"))


def lower(rows, raw, folder):
    meta = CatBoostClassifier().load_model(str(folder / "meta.cbm"))
    rank = CatBoostClassifier().load_model(str(folder / "oof_joint.cbm"))
    return {
        **raw,
        "meta": predict_meta(meta, rows, raw),
        "oof_joint": rerank(rank, joint(rows, raw)),
    }


def selector(rows, pools, spec=None):
    """Fit once on OOF scores, then reuse parameters on dev and test."""
    cs, raw, y, owner, first = scaled_union(rows, pools, NAMES, True, joint_k=2)
    training = spec is None
    if training:
        maxima = np.full((len(rows), len(NAMES)), -np.inf)
        np.maximum.at(maxima, owner, raw)
        values = [col[np.isfinite(col)] for col in maxima.T]
        spec = {
            "center": [float(v.mean()) for v in values],
            "scale": [max(1e-6, float(v.std())) for v in values],
        }
    norm = expit((raw - spec["center"]) / spec["scale"])
    conf = expit(raw)
    x = np.column_stack(
        [norm, conf, np.isfinite(raw), first / len(NAMES), first >= 2, norm.max(1), conf.mean(1)]
    )
    if training:
        model = LogisticRegression(C=1, max_iter=400).fit(x, y)
        require(model.n_iter_[0] < model.max_iter, "Selector did not converge")
        spec.update(coef=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
    p = expit(x @ np.asarray(spec["coef"]) + spec["intercept"])
    return spec, check_pool(rows, leaders(rows, cs, owner, p))

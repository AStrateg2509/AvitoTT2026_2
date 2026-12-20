import numpy as np
from scipy.special import expit

from src.common import NONE, require
from src.data.base import MASK
from src.evaluation.metrics import valid


def top(items, k=10):
    seen = set()
    result = []
    for c in sorted(items, key=lambda c: (-c["score"], tuple(c["pos"]))):
        if c["text"] in seen:
            continue
        result.append(dict(c))
        seen.add(c["text"])
        if len(result) == k:
            break
    for i, c in enumerate(result):
        c["margin"] = c["score"] - result[int(i == 0)]["score"] if len(result) > 1 else 0.0
    return result


def decode(r, w, start, end, answer, cfg):
    n = len(w.ids)
    if not any(w.offsets):
        return []
    size = min(n, cfg["max_answer"])
    # Смещение конца от начала ограничивает перебор полосой n × size.
    j = np.arange(n)[:, None] + np.arange(size)
    ends = np.minimum(j, n - 1)
    block = np.cumsum([o is None for o in w.offsets])
    allowed = np.array([bool(o) for o in w.offsets])
    ok = allowed[:, None] & (j < n) & (block[:, None] == block[ends])
    score = np.asarray(start[:n])[:, None] + np.asarray(end[:n])[ends] - start[0] - end[0]
    if cfg["bce"]:
        score += cfg["bce"] * answer
    flat = np.flatnonzero(ok)
    scores = score.ravel()[flat]
    require(np.isfinite(scores).all(), "Нечисловые логиты")
    items = {}
    for at in np.argsort(-scores, kind="stable"):
        a, d = divmod(int(flat[at]), size)
        i, x, _ = w.offsets[a]
        mi, _, y = w.offsets[a + d]
        text = r.messages[i]["text"]
        if i != mi or r.messages[i]["side"] or x >= y:
            continue
        value = text[x:y]
        if (
            value in items
            or value == NONE
            or value != value.strip()
            or value.endswith("?")
            or any(m.start() < y and m.end() > x for m in MASK.finditer(text))
        ):
            continue
        c = dict(text=value, pos=[i, x, y], score=float(scores[at]))
        if cfg["bce"]:
            c["answer"] = float(expit(answer))
        items[value] = c
        if len(items) == 10:
            break
    return top(items.values())


def merge(rows, predictions):
    out = {}
    for r in rows:
        groups = predictions.get(r.id, [])
        items = top(c for g in groups for c in g)
        for c in items:
            valid(r, c)
            c["windows"] = len(groups)
            c["repeat"] = sum(t.count(c["text"]) for t in r.buyer)
        out[r.id] = items
    return out


def choose(rows, pool, thresholds):
    return {
        r.id: cs[0] if (cs := pool[r.id]) and cs[0]["score"] >= thresholds[r.v] else None
        for r in rows
    }


def labels(selected):
    return {k: c["text"] if c else NONE for k, c in selected.items()}


def ensemble(rows, pools, thresholds, method):
    merged = {}
    for r in rows:
        union = {}
        for pool, ts in zip(pools, thresholds):
            for rank, c in enumerate(pool[r.id], 1):
                value = 1 if method == "rank" else float(expit(c["score"] - ts[r.v]))
                target = union.setdefault(c["text"], dict(c, score=0.0))
                target["score"] += value / (rank * len(pools))
                target["pos"] = min(target["pos"], c["pos"])
        merged[r.id] = top(union.values())
    return merged

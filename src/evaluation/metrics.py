import csv

from src.common import NONE, V, atomic, require
from src.data.base import MASK


def rate(a, b):
    return a / b if b else None


def metrics(rows, pred, official=True):
    by = {}
    require(set(pred) == {r.id for r in rows} and len(pred) == len(rows), "Несовпадение ID")
    for v in V:
        subset = [r for r in rows if r.v == v]
        p = sum(pred[r.id] != NONE for r in subset)
        t = sum(r.positive for r in subset)
        c = sum(r.positive and r.target == pred[r.id] for r in subset)
        require(t or not official, f"Нет положительных {v}")
        by[v] = dict(P=p, T=t, C=c, precision=rate(c, p), recall=rate(c, t), F1=rate(2 * c, p + t))
    fs = [b["F1"] for b in by.values()]
    return dict(vertical=by, macro=None if None in fs else sum(fs) / 4)


def valid(r, c):
    i, a, b = c["pos"]
    require(0 <= i < len(r.messages), "Индекс реплики")
    m = r.messages[i]
    require(
        not m["side"]
        and 0 <= a < b <= len(m["text"])
        and m["text"][a:b] == c["text"]
        and not any(x.start() < b and x.end() > a for x in MASK.finditer(m["text"])),
        f"Срез {r.id}",
    )
    return c["text"]


def export(path, rows, selected, size=3349):
    require(size == len(rows) == len(selected) == len({r.id for r in rows}), "Количество ID")
    data = [["chat_id", "target_price"]]
    for r in rows:
        c = selected[r.id]
        data.append([r.id, valid(r, c) if c else NONE])
    with atomic(path) as tmp:
        with tmp.open("w", newline="", encoding="utf8") as f:
            csv.writer(f).writerows(data)
        with tmp.open(newline="", encoding="utf8") as f:
            result = list(csv.reader(f, strict=True))
        require(result == data and all(len(x) == 2 and all(x) for x in result), "Ошибка CSV")

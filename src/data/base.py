import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from src.common import NONE, V, digest, require, sha

MASK = re.compile(r"<[^<>]+>")
NUM = re.compile(r"\d+")
NAMES = ("train", "val", "test")


@dataclass(slots=True)
class Chat:
    id: str
    v: str
    raw: str
    messages: list
    target: str | None = None

    @property
    def buyer(self):
        return [m["text"] for m in self.messages if not m["side"]]

    @property
    def length(self):
        return sum(len(m["text"]) for m in self.messages)

    @property
    def numbers(self):
        return NUM.findall(MASK.sub(" ", " ".join(self.buyer)))

    @property
    def positive(self):
        require(self.target is not None, "Нет разметки")
        return self.target != NONE


def parse(data):
    messages = json.loads(data)
    require(
        isinstance(messages, list)
        and all(
            isinstance(m, dict) and type(m.get("side")) is bool and isinstance(m.get("text"), str)
            for m in messages
        ),
        "Неверные роли или текст",
    )
    return messages


def path(name):
    return Path("input_csv") / (name + ".csv")


def hashes():
    return {n: sha(path(n)) for n in NAMES}


def read(name):
    require(name in NAMES, "Неизвестная выборка")
    rows = []
    with path(name).open(encoding="utf8", newline="") as f:
        reader = csv.reader(f, strict=True)
        fields = ["chat_id", "vertical", "payload"] + ([] if name == "test" else ["target"])
        require(next(reader) == fields, f"Схема {name}")
        for line in reader:
            require(len(line) == len(fields), f"Поля {name}")
            key, v, raw = line[:3]
            require(key and v in V, "Ошибка ID или вертикали")
            target = line[3] if name == "train" else None
            require(target != "", "Пустая метка")
            rows.append(Chat(key, v, raw, parse(raw), target))
    if name != "train":
        require(len(rows) == len({r.id for r in rows}), "Повтор ID")
    return rows


def matches(r, strict=True):
    if not r.positive:
        return []
    found = []
    for i, m in enumerate(r.messages):
        if m["side"]:
            continue
        text = m["text"]
        masks = [x.span() for x in MASK.finditer(text)]
        a = text.find(r.target)
        while a != -1:
            b = a + len(r.target)
            invalid = (
                (a and text[a - 1].isdigit() and text[a].isdigit())
                or (b < len(text) and text[b - 1].isdigit() and text[b].isdigit())
                or any(x < b and y > a for x, y in masks)
            )
            if not strict or not invalid:
                found.append((i, a, b))
            a = text.find(r.target, a + 1)
    return found


def counts(rows):
    return {
        v: dict(n=len(part), positive=sum(r.positive for r in part))
        for v in (*V, "all")
        if (part := [r for r in rows if v in (r.v, "all")])
    }


def clean(train, val):
    groups = defaultdict(list)
    for r in train:
        groups[r.v, r.raw].append(r)
    excluded = []
    overlap = {(r.v, r.raw) for r in val}
    dedup = []
    for k, group in groups.items():
        if len({r.target for r in group}) > 1:
            reason = "conflict"
        elif k in overlap:
            reason = "val_overlap"
        else:
            dedup.append(group[0])
            group = group[1:]
            reason = "duplicate"
        excluded.extend([r.id, reason] for r in group)
    keep = []
    for r in dedup:
        if r.positive and not matches(r, False):
            excluded.append(
                [
                    r.id,
                    "seller_only" if any(r.target in m["text"] for m in r.messages) else "missing",
                ]
            )
        else:
            keep.append(r)
    require(len(keep) == len({r.id for r in keep}), "Неоднозначный ID после очистки")
    strict = [r for r in keep if not r.positive or matches(r)]
    return keep, dict(
        raw=counts(train),
        clean=counts(dedup),
        literal=counts(keep),
        strict=counts(strict),
        multiple=sum(len(matches(r)) > 1 for r in keep),
        excluded=excluded,
        invalid=[r.id for r in keep if r.positive and not matches(r)],
    )


def folds(rows, seed):
    s = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    result = {}
    for fold, (fit, dev) in enumerate(
        s.split(rows, [f"{r.v}:{int(r.positive)}" for r in rows], [r.raw for r in rows])
    ):
        require(not ({rows[i].raw for i in fit} & {rows[i].raw for i in dev}), "Утечка группы")
        result.update({rows[i].id: fold for i in dev})
    require(len(result) == len(rows), "Неполное разбиение")
    return result


def split(rows):
    parts = {"train": rows}
    seeds = {}
    for parent, left, right, seed in [
        ("train", "fit", "dev", 42),
        ("fit", "core", "aux", 2026),
        ("core", "inner_fit", "inner_dev", 42),
    ]:
        seeds[parent] = seed
        idx = folds(parts[parent], seed)
        parts[left] = [r for r in parts[parent] if idx[r.id]]
        parts[right] = [r for r in parts[parent] if not idx[r.id]]
    cal = {k: folds(parts[k], 42) for k in ("dev", "inner_dev")}
    groups = {k: [r.id for r in part] for k, part in parts.items()}
    info = dict(
        sklearn=sklearn.__version__,
        seeds=seeds,
        calibration_seed=42,
        calibration=cal,
        payload={r.id: digest(r.raw) for r in rows},
        groups=groups,
        hashes={k: digest(json.dumps(ids)) for k, ids in groups.items()},
    )
    return parts, info

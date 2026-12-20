import csv
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

A = Path("artifacts")
R = Path("reports")
V = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def config(name):
    return yaml.safe_load(Path(f"configs/{name}.yaml").read_text("utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        temp = Path(f.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, data):
    with atomic(path) as tmp:
        tmp.write_text(data, encoding="utf8", newline="\n")


def save(path, data):
    write(path, json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def load(path):
    return json.loads(Path(path).read_text("utf8"))


def table(path, rows):
    with atomic(path) as tmp, tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixed(path, obj):
    if path.exists():
        require(load(path) == obj, f"Изменение зафиксированных данных {path}")
    else:
        save(path, obj)


def mutable():
    require(not (A / "frozen_model.json").exists(), "Решение зафиксировано, подбор запрещён")

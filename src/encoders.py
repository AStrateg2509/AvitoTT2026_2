"""Grouped folds and checkpointed training of the four encoders."""

from dataclasses import replace

from src.stack import check_pool, isolated

from src.common import config, fixed, load, require, save, sha
from src.data.base import folds


def partitions(parts):
    rows = parts["fit"]
    isolated(rows, parts["dev"])
    assignment = folds(rows, 2026)
    for f in range(5):
        outer = [r for r in rows if assignment[r.id] == f]
        rest = [r for r in rows if assignment[r.id] != f]
        inner = folds(rest, 42)
        fit = [r for r in rest if inner[r.id]]
        dev = [r for r in rest if not inner[r.id]]
        isolated(outer, rest)
        isolated(fit, dev)
        yield fit, dev, outer


def checked(folder):
    record = load(folder / "complete.json")
    require(
        set(record) == {"ids.json", "config.json", "best.json", "candidates.json"}
        and all(sha(folder / k) == v for k, v in record.items()),
        f"GPU output checksum {folder}",
    )
    return load(folder / "candidates.json")


VARIANTS = {
    "E1": ("rubert", 42, 0.5),
    "M6": ("xlm", 42, 0.5),
    "no_bce_1337": ("rubert", 1337, 0.0),
    "M6_2026": ("xlm", 2026, 0.5),
}
CALIBRATION = {"M1": True, "regularization": [200, 100, 50], "bootstrap": 2000}


def run_encoder(root, name, run, group, budget, micro, fixed_epochs=False):
    from src.training.engine import infer_component, train

    fit, dev, outer = group
    folder = root / run
    encoder, seed, bce = VARIANTS[name]
    cfg = dict(config("baseline"), encoder=encoder, seed=seed, bce=bce, balance=False, hard=False)
    if fixed_epochs:
        cfg["patience"] = cfg["epochs"]
    fixed(folder / "ids.json", [[r.id for r in subset] for subset in group])
    fixed(folder / "config.json", cfg)
    if (folder / "complete.json").exists():
        return check_pool(outer or dev, checked(folder))
    print("Обучение", run, flush=True)
    best = train(
        run,
        "training",
        cfg,
        CALIBRATION,
        fit,
        dev,
        folds(dev, 42),
        {},
        budget,
        min(budget.available(), 3600),
        0,
        micro,
        root=root,
    )
    history = load(folder / "history.json")
    epoch = best["epoch"]
    require(
        len(history) == cfg["epochs"] or len(history) - epoch >= cfg["patience"],
        "Бюджет закончился до завершения обучения",
    )
    require(sha(folder / f"epoch{epoch}.pt") == best["weights"], run)
    if outer:
        pool = infer_component(
            {"run": run, "epoch": epoch, "micro": best["micro"]},
            [replace(r, target=None) for r in outer],
            budget,
            "oof",
            min(900, budget.available()),
            root=root,
        )
    else:
        pool = load(folder / f"pool{epoch}.json")
    save(folder / "candidates.json", check_pool(outer or dev, pool))
    save(
        folder / "complete.json",
        {p: sha(folder / p) for p in ("ids.json", "config.json", "best.json", "candidates.json")},
    )
    return pool


def encode_all(root, parts, budget, micro):
    groups = list(partitions(parts))
    ids = [[[r.id for r in subset] for subset in group] for group in groups]
    dev, fit = {}, {}
    for name in VARIANTS:
        dev[name] = run_encoder(root, name, name, (parts["fit"], parts["dev"], []), budget, micro)
        combined = {}
        for i, group in enumerate(groups):
            pool = run_encoder(root, name, f"{name}_{i}", group, budget, micro)
            require(combined.keys().isdisjoint(pool), "OOF overlap")
            combined.update(pool)
        fit[name] = check_pool(parts["fit"], combined)
    return ids, fit, dev

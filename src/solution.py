"""Rebuild the selected model using only the original task files and public encoders."""

import argparse
import csv
from pathlib import Path

from catboost import CatBoostClassifier
from filelock import FileLock
from src.download import download
from src.encoders import VARIANTS, encode_all, run_encoder
from src.stack import crossfit, fit_lower, lower, selector
from threadpoolctl import threadpool_limits

from src.common import NONE, fixed, load, require, save, sha
from src.data.base import MASK, clean, folds, hashes, read, split
from src.evaluation.calibrate import thresholds
from src.evaluation.metrics import export, metrics
from src.inference.decode import choose, labels
from src.training.budget import Budget

ROOT = Path("artifacts/solution")
FROZEN = ROOT / "frozen_model.json"
ANSWER = Path("answer.csv")


def cutoffs(rows, pool):
    rules = thresholds(rows, pool, ["global", "0"])
    return dict(rules["global"], Services=rules["0"]["Services"])


def evaluate(dev, pool, assignments):
    held = {}
    for i in range(5):
        fit = [r for r in dev if assignments[r.id] != i]
        left = [r for r in dev if assignments[r.id] == i]
        held.update(labels(choose(left, pool, cutoffs(fit, pool))))
    return metrics(dev, held)


def stack(parts, groups, oof, raw):
    fit, dev = parts["fit"], parts["dev"]
    # Both CatBoost models are cross-fitted before fitting the final selector.
    second = crossfit(fit, groups, oof)
    spec, _ = selector(fit, {**oof, **second})
    fit_lower(fit, oof, ROOT)
    _, pool = selector(dev, lower(dev, raw, ROOT), spec)
    scores = {}
    for seed in (42, 2026, 1337):
        scores[str(seed)] = evaluate(dev, pool, folds(dev, seed))
        print("train_dev", seed, scores[str(seed)]["macro"], flush=True)
    save(ROOT / "metrics.json", scores)
    return spec, cutoffs(dev, pool)


def build(budget, micro, refit):
    fixed(ROOT / "mode.json", {"refit": refit, "micro": micro})
    fixed(ROOT / "inputs.json", hashes())
    # read("val") discards targets. Only exact payload overlaps are removed.
    kept, _ = clean(read("train"), read("val"))
    parts, info = split(kept)
    fixed(ROOT / "splits.json", info)
    print("train_fit", len(parts["fit"]), "train_dev", len(parts["dev"]), flush=True)
    download()
    if refit:
        groups, oof, raw = encode_all(ROOT, parts, budget, micro)
        spec, ts = stack(parts, groups, oof, raw)
    else:
        preset = Path("ensemble")
        params = load(preset / "parameters.json")
        for key in ("meta", "oof_joint"):
            model = CatBoostClassifier().load_model(str(preset / f"{key}.json"), format="json")
            model.save_model(str(ROOT / f"{key}.cbm"))
        for name in VARIANTS:
            run_encoder(
                ROOT, name, name, (parts["fit"], parts["dev"], []), budget, micro, fixed_epochs=True
            )
        spec, ts = params["selector"], params["thresholds"]
    components = []
    paths = [ROOT / "meta.cbm", ROOT / "oof_joint.cbm", ROOT / "inputs.json", ROOT / "splits.json"]
    for name in VARIANTS:
        folder = ROOT / name
        if refit:
            best = load(folder / "best.json")
        else:
            best = load(folder / f"epoch{params['epochs'][name]}.json")
        epoch = best["epoch"]
        weight = folder / f"epoch{epoch}.pt"
        require(sha(weight) == best["weights"], name)
        paths.extend(
            [
                weight,
                folder / "config.json",
                folder / "encoder/config.json",
                *(p for p in (folder / "tokenizer").rglob("*") if p.is_file()),
            ]
        )
        components.append({"run": name, "epoch": epoch, "micro": best["micro"]})
    fixed(
        FROZEN,
        {
            "refit": refit,
            "components": components,
            "selector": spec,
            "thresholds": ts,
            "files": {p.as_posix(): sha(p) for p in paths},
        },
    )


def predict(budget):
    from src.training.engine import infer_component

    model = load(FROZEN)
    for key, checksum in model["files"].items():
        require(sha(key) == checksum, f"Changed file {key}")
    require(sha("input_csv/test.csv") == load(ROOT / "inputs.json")["test"], "test.csv changed")
    test = read("test")
    raw = {
        c["run"]: infer_component(c, test, budget, "E6", 900, root=ROOT)
        for c in model["components"]
    }
    _, pool = selector(test, lower(test, raw, ROOT), model["selector"])
    export(ANSWER, test, choose(test, pool, model["thresholds"]))


def check():
    test = read("test")
    with ANSWER.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f, strict=True)
        require(next(reader) == ["chat_id", "target_price"], "CSV header")
        rows = list(reader)
    require(len(rows) == len(test) == 3349, "CSV size")
    for r, line in zip(test, rows, strict=True):
        require(len(line) == 2 and line[0] == r.id and line[1], "ID or empty target")
        if line[1] != NONE:
            require(
                any(line[1] in part for text in r.buyer for part in MASK.split(text)),
                "Not an exact unmasked buyer substring",
            )
    print("answer.csv OK", len(rows), "SHA256", sha(ANSWER))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only check the existing answer.csv")
    parser.add_argument("--predict", action="store_true", help="Require a completed training run")
    parser.add_argument(
        "--refit-stack", action="store_true", help="Also cross-fit and retrain the stack"
    )
    parser.add_argument("--micro", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=64)
    args = parser.parse_args()
    if args.check:
        check()
        return
    import torch

    require(torch.cuda.is_available(), "A CUDA GPU is required for encoder training and inference")
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / "run.lock"), timeout=0), threadpool_limits(limits=1, user_api="blas"):
        budget = Budget(
            ROOT / "budget.json", settings={"budget": 21600, "reserve": 2700, "seconds": {}}
        )
        if not FROZEN.exists():
            require(not args.predict, "Run training first")
            build(budget, args.micro, args.refit_stack)
        elif args.refit_stack:
            require(load(FROZEN)["refit"], "Use a clean working copy for --refit-stack")
        predict(budget)
        check()


if __name__ == "__main__":
    main()

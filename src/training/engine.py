import gc
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from src.common import A, V, atomic, fixed, load, mutable, require, save, sha
from src.data.windows import encode_set, tokenizer
from src.evaluation.calibrate import calibrate
from src.inference.decode import decode, merge
from src.models.extractor import Extractor, batch, loss
from src.training.budget import Deadline


def seed(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def precision(device="cuda"):
    return torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=str(device).startswith("cuda") and torch.cuda.is_bf16_supported(),
    )


def dump(path, state):
    with atomic(path) as tmp:
        torch.save(state, tmp)


def restore(folder, epoch):
    cfg = load(folder / "config.json")
    tok = tokenizer(cfg["encoder"], folder / "tokenizer")
    model = Extractor.create(folder / "encoder", len(tok), cfg["bce"], False)
    model.load_state_dict(
        torch.load(folder / f"epoch{epoch}.pt", map_location="cpu", weights_only=True)
    )
    return model.cuda().eval(), tok, cfg


def batches(wins, size, shuffle_seed=None):
    order = sorted(range(len(wins)), key=lambda i: len(wins[i].ids))
    out = [order[i : i + size] for i in range(0, len(order), size)]
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        for b in out:
            rng.shuffle(b)
        rng.shuffle(out)
    return out


@torch.no_grad()
def predict(model, tok, rows, wins, cfg, micro, tick):
    model.eval()
    device = next(model.parameters()).device
    by_id = {r.id: r for r in rows}
    predictions = defaultdict(list)
    total = weight = 0.0
    for ix in batches(wins, micro):
        tick(2)
        group = [wins[i] for i in ix]
        with precision(device):
            logits = model(*batch(group, tok.pad_token_id, device))
        if any(w.weight for w in group):
            total += float(
                loss(
                    logits,
                    [w.pairs or [(0, 0)] for w in group],
                    [w.weight for w in group],
                    cfg["bce"],
                )
            )
            weight += sum(w.weight for w in group)
        s, e, a = [x.cpu().numpy() if x is not None else None for x in logits]
        for j, w in enumerate(group):
            predictions[w.key].append(
                decode(by_id[w.key], w, s[j], e[j], a[j] if a is not None else None, cfg)
            )
    return merge(rows, predictions), total / weight if weight else None


def step(model, tok, group, cfg, micro, optimizer, scheduler):
    model.train()
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    value = 0.0
    for i in range(0, len(group), micro):
        chunk = group[i : i + micro]
        with precision(device):
            logits = model(*batch(chunk, tok.pad_token_id, device))
        objective = loss(
            logits, [w.pairs for w in chunk], [w.weight for w in chunk], cfg["bce"]
        ) / len(group)
        objective.backward()
        value += float(objective.detach())
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    return value


def coverage(rows, pool):
    answer = {}
    for v in (*V, "all"):
        part = [r for r in rows if r.positive and v in (r.v, "all")]
        answer[v] = {
            str(k): sum(any(c["text"] == r.target for c in pool[r.id][:k]) for r in part)
            / len(part)
            if part
            else None
            for k in (1, 5, 10)
        }
    return answer


def checkpoint(folder, model, opt, sched, pos):
    dump(
        folder / "resume.pt",
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            pos=pos,
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state(),
            python=random.getstate(),
            numpy=np.random.get_state(),
        ),
    )


def train_epoch(folder, tok, fit, dev, wins, cfg, epoch, micro, tick):
    seed(cfg["seed"])
    model = Extractor.create(Path("models") / cfg["encoder"], len(tok), cfg["bce"]).cuda()
    model.encoder.config.save_pretrained(folder / "encoder")
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], foreach=False
    )
    order = batches(fit, cfg["batch"], cfg["seed"] + epoch)
    n = len(order) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, round(n * cfg["warmup"]), n)
    start, total = 0, 0.0
    resume = folder / "resume.pt"
    if resume.exists():
        state = torch.load(resume, weights_only=False, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        current, start, total = state["pos"]
        require(current == epoch, "Несовместимый checkpoint")
        del state
    else:
        require(epoch == 1, "Нет состояния для продолжения")
    began = time.monotonic()
    for i in range(start, len(order)):
        tick(12)
        value = step(model, tok, [fit[j] for j in order[i]], cfg, micro, opt, sched)
        total += value * len(order[i])
        if (i + 1) % cfg["checkpoint_steps"] == 0:
            tick(15)
            checkpoint(folder, model, opt, sched, (epoch, i + 1, total))
    tick(12)
    dump(folder / f"epoch{epoch}.pt", model.state_dict())
    train_time = time.monotonic() - began
    begin_eval = time.monotonic()
    pool, dev_loss = predict(model, tok, dev, wins, cfg, micro, tick)
    stats = dict(
        epoch=epoch,
        train_loss=total / len(fit),
        dev_loss=dev_loss,
        peak=torch.cuda.max_memory_allocated(),
        train_seconds=train_time,
        eval_seconds=time.monotonic() - begin_eval,
        windows=len(fit),
        dev_windows=len(wins),
        micro=micro,
    )
    save(folder / f"pool{epoch}.json", pool)
    save(folder / f"stats{epoch}.json", stats)
    tick(12)
    checkpoint(folder, model, opt, sched, (epoch + 1, 0, 0.0))
    return pool, stats


def best_epoch(history):
    return max(history, key=lambda h: h["cal"]["metrics"]["macro"])


def train(
    run, stage, cfg, settings, fit, dev, folds, weights, budget, cap, final, micro, *, root=A
):
    if root == A:
        mutable()
    else:
        require(not (root / "frozen_model.json").exists(), "Frozen training directory")
    folder = root / run
    fixed(folder / "config.json", cfg)
    fixed(folder / "data.json", {p: sha(root / p) for p in ("inputs.json", "splits.json")})
    tok = tokenizer(cfg["encoder"])
    tok.save_pretrained(folder / "tokenizer")
    train_w = encode_set(fit, tok, cfg, weights, True)
    dev_w = encode_set(dev, tok, cfg)
    history = []
    before = budget.used(stage)
    for epoch in range(1, cfg["epochs"] + 1):
        path = folder / f"epoch{epoch}.json"
        if path.exists():
            entry = load(path)
        else:
            while True:
                try:
                    left = cap - budget.used(stage) + before
                    if history and left < 1.2 * (
                        history[-1]["train_seconds"] + history[-1]["eval_seconds"]
                    ):
                        return best_epoch(history)
                    with budget.stage(stage, run, left, torch.cuda.synchronize, final) as tick:
                        torch.cuda.reset_peak_memory_stats()
                        state = folder / "resume.pt"
                        if (
                            state.exists()
                            and torch.load(state, map_location="meta", weights_only=False)["pos"][0]
                            == epoch + 1
                        ):
                            pool, entry = (
                                load(folder / f"pool{epoch}.json"),
                                load(folder / f"stats{epoch}.json"),
                            )
                        else:
                            pool, entry = train_epoch(
                                folder, tok, train_w, dev, dev_w, cfg, epoch, micro, tick
                            )
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                    micro //= 2
                except Deadline:
                    if history:
                        return best_epoch(history)
                    raise
                finally:
                    release()
            cal, _, _ = calibrate(dev, folds, [pool], settings)
            entry.update(
                cal=cal, coverage=coverage(dev, pool), weights=sha(folder / f"epoch{epoch}.pt")
            )
            save(path, entry)
        history.append(entry)
        best = best_epoch(history)
        save(folder / "history.json", history)
        save(folder / "best.json", best)
        if epoch - best["epoch"] >= cfg["patience"]:
            break
    return best


def infer_component(component, rows, budget, stage, cap, final=0, *, root=A):
    folder = root / component["run"]
    cfg = load(folder / "config.json")
    tok = tokenizer(cfg["encoder"], folder / "tokenizer")
    wins = encode_set(rows, tok, cfg)
    micro = component["micro"]
    before = budget.used(stage)
    while True:
        model = None
        try:
            with budget.stage(
                stage,
                component["run"] + "_infer",
                cap - budget.used(stage) + before,
                torch.cuda.synchronize,
                final,
            ) as tick:
                model, tok, cfg = restore(folder, component["epoch"])
                return predict(model, tok, rows, wins, cfg, micro, tick)[0]
        except torch.cuda.OutOfMemoryError:
            if micro == 1:
                raise
            micro //= 2
        finally:
            del model
            release()

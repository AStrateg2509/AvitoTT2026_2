from dataclasses import dataclass, field
from pathlib import Path

from src.common import V, require
from src.data.base import MASK, matches


def tokenizer(name, root=None):
    from transformers import AutoTokenizer

    path = root or Path("models") / name
    try:
        tok = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
        require(tok.is_fast, "Нужен fast-токенизатор")
    except (OSError, ValueError, TypeError):
        if name != "rubert":
            raise
        from transformers import BertTokenizer, BertTokenizerFast

        tok = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=False)
        slow = BertTokenizer(vocab_file=str(path / "vocab.txt"), do_lower_case=False)
        for s in ["Цена 10 тысяч", "т.р. 1\xa0500 ₽", "1.5к"]:
            require(tok.encode(s) == slow.encode(s), "Различие token IDs")
    tok.add_special_tokens({"additional_special_tokens": [f"[{v}]" for v in (*V, "BUY", "SELL")]})
    return tok


@dataclass(slots=True)
class Window:
    key: str
    ids: list
    offsets: list
    pairs: list = field(default_factory=list)
    weight: float = 0.0


def encode(r, tok, cfg, weight=1.0):
    tokens, offsets, roles, boundaries = [], [], [], []
    marker = tok.convert_tokens_to_ids
    controls = set(tok.all_special_ids) - {tok.unk_token_id}
    truth = matches(r) if r.target is not None else []
    align = []
    for i, m in enumerate(r.messages):
        text = m["text"]
        masks = [x.span() for x in MASK.finditer(text)]
        role = marker("[SELL]" if m["side"] else "[BUY]")
        boundaries.append(len(tokens))
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        tokens.append(role)
        roles.append(role)
        offsets.append(None)
        for t, (a, b) in zip(enc.input_ids, enc.offset_mapping):
            require(0 <= a <= b <= len(text), "Смещения токенизатора")
            tokens.append(t)
            roles.append(role)
            offsets.append(
                None
                if m["side"] or t in controls or a == b or any(x < b and y > a for x, y in masks)
                else (i, a, b)
            )
        for j, a, b in truth:
            if i != j:
                continue
            region = range(boundaries[-1] + 1, len(tokens))
            hits = [k for k in region if offsets[k] and offsets[k][1] < b and offsets[k][2] > a]
            if (
                hits
                and offsets[hits[0]][1] == a
                and offsets[hits[-1]][2] == b
                and all(offsets[k] for k in range(hits[0], hits[-1] + 1))
            ):
                align.append((hits[0], hits[-1]))
    start = 0
    windows = []
    lengths = [b - a + 1 for a, b in align]
    contained = False
    boundary_set = set(boundaries)
    while start < len(tokens):
        prefix = [tok.cls_token_id, marker(f"[{r.v}]")]
        if start not in boundary_set:
            prefix.append(roles[start])
        end = min(len(tokens), start + cfg["length"] - len(prefix) - 1)
        if end < len(tokens):
            # Не создавать почти пустые окна ради границы сообщения.
            cut = [x for x in boundaries if max(start + cfg["overlap"], end - 96) < x <= end]
            if cut:
                end = max(cut)
        require(end > start, "Размер окна")
        w = Window(
            r.id,
            prefix + tokens[start:end] + [tok.sep_token_id],
            [None] * len(prefix) + offsets[start:end] + [None],
        )
        shift = len(prefix) - start
        for a, b in align:
            if start <= a <= b < end:
                contained = True
                if b - a + 1 <= cfg["max_answer"]:
                    w.pairs.append((a + shift, b + shift))
        if not w.pairs and r.target is not None:
            partial = any(
                o and i == o[0] and a < o[2] and b > o[1] for i, a, b in truth for o in w.offsets
            )
            if not partial:
                w.pairs = [(0, 0)]
        windows.append(w)
        if end == len(tokens):
            break
        require(end - cfg["overlap"] > start, "Нет прогресса окна")
        start = end - cfg["overlap"]
    answerable = any(w.pairs and w.pairs != [(0, 0)] for w in windows)
    if r.target is not None and (not r.positive or answerable):
        count = sum(bool(w.pairs) for w in windows)
        for w in windows:
            if w.pairs:
                w.weight = weight / count
    return windows, dict(
        tokens=len(tokens),
        windows=len(windows),
        lengths=lengths,
        strict=bool(truth),
        aligned=bool(align),
        contained=contained,
        limited=answerable,
    )


def encode_set(rows, tok, cfg, weights=None, training=False):
    result = []
    for r in rows:
        wins, _ = encode(r, tok, cfg, (weights or {}).get(r.id, 1.0))
        result.extend(w for w in wins if not training or w.weight)
    return result

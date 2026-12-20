import torch

from src.models.extractor import loss


def test_pairs_loss():
    s = torch.tensor([[0.0, 1.0, 2.0]], requires_grad=True)
    e = torch.tensor([[0.0, 2.0, 3.0]], requires_grad=True)
    a = torch.tensor([9.0], requires_grad=True)
    args = ([[(1, 1), (2, 2)]], [1.0])
    value = loss((s, e, a), *args, 0.0)
    expected = -(s.softmax(1)[0, 1:] * e.softmax(1)[0, 1:]).sum().log()
    torch.testing.assert_close(value, expected)
    assert value == loss((s, e, -a), *args, 0.0)
    value.backward()
    assert a.grad is None
    assert loss((s, e, a), *args, 0.5) < loss((s, e, -a), *args, 0.5)


def test_exact_csv(tmp_path):
    import csv

    import pytest

    from src.data.base import Chat
    from src.evaluation.metrics import export

    rows = [Chat("007", "Goods", "", [{"text": "001,25", "side": False}])]
    c = {"text": "001,25", "pos": [0, 0, 6]}
    path = tmp_path / "answer.csv"
    export(path, rows, {"007": c}, size=1)
    with path.open(newline="", encoding="utf8") as f:
        assert list(csv.reader(f)) == [["chat_id", "target_price"], ["007", "001,25"]]
    rows[0].messages[0]["side"] = True
    with pytest.raises(ValueError):
        export(path, rows, {"007": c}, size=1)


def test_selector_uses_second_candidate():
    from src.stack import NAMES, selector

    from src.data.base import Chat

    row = Chat("007", "Goods", "", [{"text": "1 2", "side": False}])
    pools = {name: {"007": []} for name in NAMES}

    def span(i):
        return {
            "pos": [0, i, i + 1],
            "text": row.buyer[0][i],
            "score": 0.6,
            "margin": 0,
            "repeat": 1,
            "windows": 1,
        }

    pools["oof_joint"]["007"] = [span(0), span(2)]
    pools["M6_2026"]["007"] = [span(2)]
    spec = {"center": [0] * 4, "scale": [1] * 4, "coef": [0] * 16, "intercept": 0}
    # Both oof_joint and M6_2026 must support the second string.
    spec["coef"][9] = spec["coef"][11] = 5
    _, pred = selector([row], pools, spec)
    assert pred["007"][0]["text"] == "2"


def test_outer_groups():
    from src.encoders import partitions

    from src.common import NONE, V
    from src.data.base import Chat

    fit = [Chat(str(i), V[i % 4], str(i // 2), [], "1" if i % 8 < 4 else NONE) for i in range(160)]
    seen = []
    for train, dev, outer in partitions({"fit": fit, "dev": []}):
        assert not {r.raw for r in outer}.intersection(r.raw for r in train + dev)
        seen.extend(r.id for r in outer)
    assert sorted(seen) == sorted(r.id for r in fit)

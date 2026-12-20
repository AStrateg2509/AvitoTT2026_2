import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel


class Extractor(nn.Module):
    def __init__(self, encoder, bce):
        super().__init__()
        self.encoder = encoder
        self.bce = bce
        self.span = nn.Linear(encoder.config.hidden_size, 2)
        self.answer = nn.Linear(encoder.config.hidden_size, 1) if bce else None

    @classmethod
    def create(cls, path, size, bce, fresh=True):
        if fresh:
            encoder = AutoModel.from_pretrained(path, local_files_only=True)
            encoder.resize_token_embeddings(size, mean_resizing=False)
        else:
            encoder = AutoModel.from_config(AutoConfig.from_pretrained(path, local_files_only=True))
        return cls(encoder, bce)

    def forward(self, ids, attention, allowed):
        h = self.encoder(input_ids=ids, attention_mask=attention).last_hidden_state
        s, e = self.span(h).float().masked_fill(~allowed[:, :, None], -torch.inf).unbind(-1)
        a = self.answer(h[:, 0]).float().flatten() if self.bce else None
        return s, e, a


def loss(logits, pairs, weights, bce):
    s, e, a = logits
    s, e = s.float().log_softmax(-1), e.float().log_softmax(-1)
    width = max(map(len, pairs))
    ij = torch.tensor([p + [(0, 0)] * (width - len(p)) for p in pairs], device=s.device)
    prob = s.gather(1, ij[:, :, 0]) + e.gather(1, ij[:, :, 1])
    mask = (
        torch.arange(width, device=s.device)[None, :]
        >= torch.tensor(list(map(len, pairs)), device=s.device)[:, None]
    )
    value = -torch.logsumexp(prob.masked_fill(mask, -torch.inf), dim=1)
    if bce:
        value = value + bce * F.binary_cross_entropy_with_logits(
            a.float(), (ij[:, 0, 0] > 0).float(), reduction="none"
        )
    return (value * torch.as_tensor(weights, device=s.device, dtype=torch.float32)).sum()


def batch(wins, pad, device):
    n = max(len(w.ids) for w in wins)
    ids = [w.ids + [pad] * (n - len(w.ids)) for w in wins]
    att = [[1] * len(w.ids) + [0] * (n - len(w.ids)) for w in wins]
    ok = [[True] + [bool(x) for x in w.offsets[1:]] + [False] * (n - len(w.ids)) for w in wins]
    return tuple(torch.tensor(x, device=device) for x in (ids, att, ok))

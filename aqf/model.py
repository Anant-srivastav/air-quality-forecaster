"""Sequence-to-sequence GRU that outputs PM2.5 quantiles for each of the next 72 hours."""
import torch
from torch import nn

QUANTILES = (0.1, 0.5, 0.9)


class Forecaster(nn.Module):
    def __init__(self, n_cities: int, n_past: int, n_cov: int, d: int = 128, dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(n_cities, 16)
        self.enc = nn.GRU(n_past + 16, d, num_layers=2, batch_first=True, dropout=dropout)
        self.dec = nn.GRU(n_cov + 16, d, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Linear(d, len(QUANTILES))

    def forward(self, city, past, future):
        e = self.emb(city)[:, None, :]
        _, h = self.enc(torch.cat([past, e.expand(-1, past.shape[1], -1)], -1))
        out, _ = self.dec(torch.cat([future, e.expand(-1, future.shape[1], -1)], -1), h)
        # Predict the change from the last observed value, so "no change" is the default.
        return past[:, -1:, :1] + self.head(out)


def pinball_loss(pred, target):
    """Quantile loss, ignoring hours where the sensor reading is missing."""
    mask = ~torch.isnan(target)
    err = torch.nan_to_num(target)[..., None] - pred
    q = torch.tensor(QUANTILES, device=pred.device)
    loss = torch.maximum(q * err, (q - 1) * err).sum(-1)
    return (loss * mask).sum() / mask.sum()

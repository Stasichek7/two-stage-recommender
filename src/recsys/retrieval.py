"""Two-tower retrieval model.

The user tower has no user-id embedding: a user is the attention-pooled sequence of
their most recent liked movies. New users can therefore be served without retraining.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TowerConfig:
    dim: int = 64
    history_len: int = 50
    dropout: float = 0.2
    temperature: float = 0.07
    epochs: int = 12
    batch_size: int = 1024
    lr: float = 2e-3
    weight_decay: float = 1e-5
    seed: int = 42


class TwoTower(nn.Module):
    def __init__(self, n_items: int, item_features: torch.Tensor, config: TowerConfig):
        super().__init__()
        self.config = config
        self.pad = n_items
        self.register_buffer("features", item_features)
        self.item_embedding = nn.Embedding(n_items + 1, config.dim, padding_idx=self.pad)
        nn.init.normal_(self.item_embedding.weight, std=0.05)
        self.feature_proj = nn.Linear(item_features.shape[1], config.dim)
        self.attention = nn.Sequential(
            nn.Linear(config.dim, config.dim), nn.Tanh(), nn.Linear(config.dim, 1)
        )
        self.recency = nn.Parameter(torch.zeros(config.history_len))
        self.user_mlp = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.dim, config.dim * 2),
            nn.GELU(),
            nn.Linear(config.dim * 2, config.dim),
        )

    def _raw_items(self) -> torch.Tensor:
        real = self.item_embedding.weight[:-1] + self.feature_proj(self.features)
        return torch.cat([real, real.new_zeros(1, real.shape[1])])

    def encode_items(self) -> torch.Tensor:
        return F.normalize(self._raw_items()[:-1], dim=-1)

    def encode_users(self, history: torch.Tensor) -> torch.Tensor:
        """history: [batch, history_len], left-padded so the newest item is last."""
        embedded = self._raw_items()[history]
        logits = self.attention(embedded).squeeze(-1) + self.recency
        logits = logits.masked_fill(history == self.pad, -1e9)
        pooled = (logits.softmax(-1).unsqueeze(-1) * embedded).sum(1)
        return F.normalize(pooled + self.user_mlp(pooled), dim=-1)


def item_features(genres: np.ndarray, years: np.ndarray) -> torch.Tensor:
    year = (years - years.mean()) / (years.std() + 1e-6)
    return torch.tensor(np.column_stack([genres, year]), dtype=torch.float32)


def pad_histories(histories: list[np.ndarray], length: int, pad: int) -> torch.Tensor:
    out = np.full((len(histories), length), pad, dtype=np.int64)
    for row, items in enumerate(histories):
        tail = items[-length:]
        if len(tail):
            out[row, -len(tail) :] = tail
    return torch.from_numpy(out)


def training_pairs(histories: list[np.ndarray], length: int, pad: int):
    """One (prefix -> next item) example for each position after the first."""
    prefixes, targets = [], []
    for items in histories:
        for t in range(1, len(items)):
            prefixes.append(items[max(0, t - length) : t])
            targets.append(items[t])
    return pad_histories(prefixes, length, pad), torch.tensor(np.array(targets, dtype=np.int64))


def fit(
    histories: list[np.ndarray],
    features: torch.Tensor,
    config: TowerConfig,
    *,
    log=lambda message: None,
) -> TwoTower:
    """Train with full softmax over the catalogue.

    At ~3.5k items this is cheap and avoids the popularity bias that sampled
    in-batch negatives would need a logQ correction for.
    """
    torch.manual_seed(config.seed)
    model = TwoTower(len(features), features, config)
    prefix, target = training_pairs(histories, config.history_len, model.pad)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps = config.epochs * int(np.ceil(len(target) / config.batch_size))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, config.lr, total_steps=steps)
    for epoch in range(config.epochs):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(target)).split(config.batch_size):
            logits = model.encode_users(prefix[batch]) @ model.encode_items().T
            loss = F.cross_entropy(logits / config.temperature, target[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() * len(batch)
        log(f"epoch {epoch + 1}/{config.epochs} loss {total / len(target):.4f}")
    return model.eval()


@torch.inference_mode()
def score(model: TwoTower, histories: list[np.ndarray], batch_size: int = 1024) -> np.ndarray:
    items = model.encode_items()
    padded = pad_histories(histories, model.config.history_len, model.pad)
    return torch.cat(
        [model.encode_users(chunk) @ items.T for chunk in padded.split(batch_size)]
    ).numpy()


def to_checkpoint(model: TwoTower) -> dict:
    return {"config": asdict(model.config), "state": model.state_dict()}


def from_checkpoint(checkpoint: dict) -> TwoTower:
    features = checkpoint["state"]["features"]
    model = TwoTower(len(features), features, TowerConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state"])
    return model.eval()

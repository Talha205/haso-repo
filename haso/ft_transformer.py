"""FT-Transformer (Section III.D), implemented in PyTorch.

Every feature is tokenised into a 32-dimensional vector; the tokens pass
through two pre-norm Transformer layers with four heads, and the prediction
is read out from a [CLS] token.  Trained with AdamW, early stopping on a
10% validation split.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn


class _FTNet(nn.Module):
    def __init__(self, n_features: int, d_token: int = 32, n_layers: int = 2,
                 n_heads: int = 4) -> None:
        super().__init__()
        # One linear token per scalar feature, plus a learned [CLS] token.
        self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        self.cls = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 2,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight + self.bias      # (B, F, d)
        cls = self.cls.expand(x.shape[0], -1, -1)
        z = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(z[:, 0]).squeeze(-1)


class FTTransformerClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, d_token: int = 32, n_layers: int = 2, n_heads: int = 4,
                 lr: float = 1e-3, weight_decay: float = 1e-5, batch_size: int = 256,
                 max_epochs: int = 100, patience: int = 10, random_state: int = 42) -> None:
        self.d_token, self.n_layers, self.n_heads = d_token, n_layers, n_heads
        self.lr, self.weight_decay = lr, weight_decay
        self.batch_size, self.max_epochs = batch_size, max_epochs
        self.patience, self.random_state = patience, random_state

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])

        Xtr, Xva, ytr, yva = train_test_split(
            X, y, test_size=0.10, random_state=self.random_state, stratify=y
        )
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = dev
        self.net_ = _FTNet(X.shape[1], self.d_token, self.n_layers, self.n_heads).to(dev)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        lossf = nn.BCEWithLogitsLoss()

        Xva_t = torch.tensor(Xva, device=dev)
        yva_t = torch.tensor(yva, device=dev)
        ds = torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
        dl = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        best, bad, best_state = float("inf"), 0, None
        for _ in range(self.max_epochs):
            self.net_.train()
            for xb, yb in dl:
                opt.zero_grad()
                loss = lossf(self.net_(xb.to(dev)), yb.to(dev))
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                vl = lossf(self.net_(Xva_t), yva_t).item()
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.net_.eval()
        X = torch.tensor(np.asarray(X, dtype=np.float32), device=self._device)
        with torch.no_grad():
            p = torch.sigmoid(self.net_(X)).cpu().numpy()
        return np.c_[1.0 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lobimpact.models.base import ImpactModel


class LSTMRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


@dataclass
class TrainConfig:
    hidden_dim: int
    num_layers: int
    dropout: float
    learning_rate: float
    batch_size: int
    epochs: int
    loss: str
    early_stopping_patience: int
    seed: int = 7


class LSTMImpactModel(ImpactModel):
    def __init__(self, input_dim: int, output_dim: int, config: TrainConfig) -> None:
        torch.manual_seed(config.seed)
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LSTMRegressor(input_dim, config.hidden_dim, config.num_layers, output_dim, config.dropout).to(
            self.device
        )
        self.loss_fn = nn.HuberLoss() if config.loss.lower() == "huber" else nn.MSELoss()
        self.best_state: dict[str, torch.Tensor] | None = None

    def _loader(self, x_sequence: np.ndarray, y: np.ndarray | None, shuffle: bool) -> DataLoader:
        x_tensor = torch.tensor(x_sequence, dtype=torch.float32)
        if y is None:
            ds = TensorDataset(x_tensor)
        else:
            y_tensor = torch.tensor(y, dtype=torch.float32)
            ds = TensorDataset(x_tensor, y_tensor)
        return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle)

    def fit(
        self,
        x_tabular: np.ndarray,
        x_sequence: np.ndarray,
        y: np.ndarray,
        x_sequence_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> None:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        train_loader = self._loader(x_sequence, y, shuffle=True)
        val_loader = self._loader(x_sequence_val, y_val, shuffle=False) if x_sequence_val is not None and y_val is not None else None
        best_val = float("inf")
        patience = 0

        for _ in range(self.config.epochs):
            self.model.train()
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                pred = self.model(xb)
                loss = self.loss_fn(pred, yb)
                loss.backward()
                optimizer.step()

            if val_loader is None:
                continue

            self.model.eval()
            losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    pred = self.model(xb)
                    losses.append(float(self.loss_fn(pred, yb).item()))
            val_loss = float(np.mean(losses))
            if val_loss < best_val:
                best_val = val_loss
                patience = 0
                self.best_state = copy.deepcopy(self.model.state_dict())
            else:
                patience += 1
                if patience >= self.config.early_stopping_patience:
                    break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

    def predict(self, x_tabular: np.ndarray, x_sequence: np.ndarray) -> np.ndarray:
        self.model.eval()
        loader = self._loader(x_sequence, y=None, shuffle=False)
        preds = []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(self.device)
                preds.append(self.model(xb).cpu().numpy())
        return np.vstack(preds).astype(np.float32)

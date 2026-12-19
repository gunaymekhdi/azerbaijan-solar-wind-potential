import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

WINDOW = 14
TARGETS = {"solar": "ALLSKY_SFC_SW_DWN", "wind": "WS50M"}


def add_inputs(df):
    """Daily input columns for the LSTM (same raw data as XGBoost)."""
    df = df.sort_values(["location", "date"]).reset_index(drop=True).copy()
    df["clear_sky_index"] = df["ALLSKY_SFC_SW_DWN"] / df["CLRSKY_SFC_SW_DWN"]
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


INPUT_COLUMNS = ["ALLSKY_SFC_SW_DWN", "clear_sky_index", "WS50M",
                 "T2M", "RH2M", "PS", "doy_sin", "doy_cos"]


def make_windows(df, target_col, window=WINDOW):
    """X: last `window` days (t-window+1 .. t), y: value on day t+1.
    The date of each sample is day t, the same convention as make_features."""
    X, y, dates, locs, today = [], [], [], [], []
    for loc, g in df.groupby("location"):
        values = g[INPUT_COLUMNS].to_numpy(dtype=np.float32)
        target = g[target_col].to_numpy(dtype=np.float32)
        for t in range(window - 1, len(g) - 1):
            X.append(values[t - window + 1: t + 1])
            y.append(target[t + 1])
            dates.append(g["date"].iloc[t])
            locs.append(loc)
            today.append(target[t])
    meta = pd.DataFrame({"date": dates, "location": locs, "today": today})
    return np.stack(X), np.array(y, dtype=np.float32), meta


class Scaler:
    """Mean/std scaling. Fit ONLY on training rows to avoid leakage."""
    def fit(self, X, y):
        self.x_mean = X.reshape(-1, X.shape[-1]).mean(axis=0)
        self.x_std = X.reshape(-1, X.shape[-1]).std(axis=0) + 1e-6
        self.y_mean, self.y_std = y.mean(), y.std()
        return self

    def x(self, X):
        return (X - self.x_mean) / self.x_std

    def y(self, y):
        return (y - self.y_mean) / self.y_std

    def y_inverse(self, y):
        return y * self.y_std + self.y_mean


class LSTMRegressor(nn.Module):
    def __init__(self, n_features, hidden=64, layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)           # out: (batch, window, hidden)
        return self.head(out[:, -1]).squeeze(-1)   # son günün gizli vəziyyəti


def _loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def predict(model, X, batch_size=2048):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            preds.append(model(torch.tensor(X[i:i + batch_size], dtype=torch.float32)).numpy())
    return np.concatenate(preds)


def train_lstm(X_tr, y_tr, X_val=None, y_val=None, epochs=50, patience=5,
               lr=1e-3, batch_size=256, hidden=64, seed=42, verbose=True):
    """Train on scaled data. With validation data: early stopping, returns the
    best model and the best epoch. Without: trains exactly `epochs` epochs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LSTMRegressor(X_tr.shape[-1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    train_dl = _loader(X_tr, y_tr, batch_size, shuffle=True)

    best_loss, best_epoch, best_state, bad = np.inf, epochs, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        if X_val is None:
            continue
        val_loss = float(np.mean((predict(model, X_val) - y_val) ** 2))
        if verbose:
            print(f"epoch {epoch:2d}  val MSE (scaled) {val_loss:.4f}")
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"early stopping, best epoch = {best_epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch
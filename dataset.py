"""FD001 loading, RUL target engineering and sliding-window Dataset."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

COLS = ["unit", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]


def load(path):
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLS)


def add_rul(df, cap=125):
    """Piecewise-linear target: RUL is capped because early wear is not observable."""
    df = df.copy()
    df["rul"] = (df.groupby("unit")["cycle"].transform("max") - df["cycle"]).clip(upper=cap)
    return df


def fit_scaler(df):
    """Fit on training engines only. Constant sensors are dropped."""
    feats = [c for c in COLS if c.startswith("s") and df[c].std() > 1e-3]
    return feats, df[feats].mean(), df[feats].std()


def scale(df, feats, mean, std):
    df = df.copy()
    df[feats] = (df[feats] - mean) / std
    return df


class WindowDataset(Dataset):
    """Windows of `window` cycles, never crossing engines. Short histories are
    left-padded with their first row. last_only=True gives one window per engine."""

    def __init__(self, df, feats, window=30, last_only=False):
        self.x, self.y = [], []
        for _, g in df.groupby("unit"):
            x = g[feats].to_numpy(np.float32)
            y = g["rul"].to_numpy(np.float32)
            if len(x) < window:
                pad = window - len(x)
                x = np.vstack([np.repeat(x[:1], pad, 0), x])
                y = np.concatenate([np.repeat(y[:1], pad), y])
            ends = [len(x)] if last_only else range(window, len(x) + 1)
            for e in ends:
                self.x.append(x[e - window:e])
                self.y.append(y[e - 1])
        self.x = torch.from_numpy(np.stack(self.x))
        self.y = torch.tensor(np.array(self.y))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

"""Tune on held-out training engines, then evaluate once on the test engines."""
import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import WindowDataset, add_rul, fit_scaler, load, scale
from model import LSTMRegressor

CAP = 125
GRID = [
    dict(window=30, hidden=64, layers=2, dropout=0.2, lr=1e-3),
    dict(window=30, hidden=128, layers=2, dropout=0.3, lr=1e-3),
    dict(window=50, hidden=64, layers=2, dropout=0.2, lr=1e-3),
]
device = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


@torch.no_grad()
def predict(model, ds):
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x, _ in DataLoader(ds, 512)]) * CAP


def rmse(pred, y):
    return torch.sqrt(torch.mean((pred - y) ** 2)).item()


def fit(cfg, tr_df, va_df, feats, epochs, resume, patience=8):
    tr = WindowDataset(tr_df, feats, cfg["window"])
    va = WindowDataset(va_df, feats, cfg["window"])
    loader = DataLoader(tr, 256, shuffle=True, pin_memory=device == "cuda")
    model = LSTMRegressor(len(feats), cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best, state, wait, history = float("inf"), None, 0, []
    start = 1
    if resume.exists():  # continue an interrupted run
        r = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        best, state, wait, history = r["best"], r["state"], r["wait"], r["history"]
        start = len(history) + 1
    for ep in range(start, epochs + 1):
        if wait >= patience:
            break
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = torch.nn.functional.mse_loss(model(x), y / CAP)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
        val = rmse(predict(model, va), va.y)
        history.append((CAP * (total / len(tr)) ** 0.5, val))
        print(f"epoch {ep:02d}  train {history[-1][0]:.2f}  val {val:.2f}", flush=True)
        if val < best:
            best, state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), best=best,
                        state=state, wait=wait, history=history), resume)
    model.load_state_dict(state)
    return model, best, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--data", default="data")
    a = p.parse_args()
    print("device:", device)

    train = add_rul(load(f"{a.data}/train_FD001.txt"), CAP)
    units = np.random.default_rng(42).permutation(train.unit.unique())
    va_df, tr_df = train[train.unit.isin(units[:20])], train[train.unit.isin(units[20:])]
    feats, mean, std = fit_scaler(tr_df)
    tr_df, va_df = scale(tr_df, feats, mean, std), scale(va_df, feats, mean, std)

    best = None
    for i, cfg in enumerate(GRID):
        print("config:", cfg)
        ckpt = Path(f"ckpt_{i}.pt")  # finished configs are reused; delete to retrain
        if ckpt.exists():
            c = torch.load(ckpt, map_location=device, weights_only=False)
            model = LSTMRegressor(len(feats), cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
            model.load_state_dict(c["model"])
            val, hist = c["val"], c["hist"]
        else:
            seed_all(42)
            model, val, hist = fit(cfg, tr_df, va_df, feats, a.epochs, Path(f"resume_{i}.pt"))
            torch.save(dict(model=model.state_dict(), val=val, hist=hist), ckpt)
        if best is None or val < best[1]:
            best = (model, val, hist, cfg)
    model, val, hist, cfg = best

    # Test set is touched only here
    test = load(f"{a.data}/test_FD001.txt")
    final = pd.read_csv(f"{a.data}/RUL_FD001.txt", header=None)[0]
    end = test.groupby("unit")["cycle"].transform("max")
    test["rul"] = test.unit.map(lambda u: final[u - 1]) + end - test.cycle
    ds = WindowDataset(scale(test, feats, mean, std), feats, cfg["window"], last_only=True)
    pred, true = predict(model, ds).clamp(0, CAP), ds.y

    result = dict(config=cfg, val_rmse=val, test_rmse_capped=rmse(pred, true.clamp(max=CAP)),
                  test_rmse_raw=rmse(pred, true))
    print(json.dumps(result, indent=2))
    json.dump(result, open("results.json", "w"), indent=2)
    torch.save(dict(model=model.state_dict(), config=cfg, features=feats,
                    mean=mean.to_dict(), std=std.to_dict()), "model.pt")

    fig, (l, r) = plt.subplots(1, 2, figsize=(12, 4))
    l.plot([h[0] for h in hist], label="train")
    l.plot([h[1] for h in hist], label="validation")
    l.set(xlabel="epoch", ylabel="RMSE (cycles)")
    order = torch.argsort(true)
    r.plot(true.clamp(max=CAP)[order], label="true (capped)")
    r.plot(pred[order], ".", label="predicted")
    r.set(xlabel="test engine (sorted)", ylabel="RUL (cycles)")
    l.legend()
    r.legend()
    fig.tight_layout()
    fig.savefig("results.png", dpi=150)


if __name__ == "__main__":
    main()

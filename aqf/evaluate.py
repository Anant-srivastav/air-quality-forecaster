"""Backtest the model and baselines on the held-out test period.

Usage: python -m aqf.evaluate
Every model forecasts 72 hours from the same issue times (every 6 hours); the
score is mean absolute error in µg/m³ against the sensor readings.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch.utils.data import DataLoader

from .data import HORIZON, TRAIN_END, VAL_END, WX, Windows, load_cities
from .train import DEVICE, MODEL_PATH, build_model

H = np.arange(HORIZON)
RESULTS = Path(__file__).resolve().parent.parent / "results"


def truth(c, t):
    return c.pm[t[:, None] + H]


def persistence(c, t):
    """Last observed value, held flat."""
    last = pd.Series(c.pm).ffill().to_numpy()[t - 1]
    return np.repeat(last[:, None], HORIZON, 1)


def diurnal_persistence(c, t):
    """Repeat the last 24 hours."""
    return pd.Series(c.pm).ffill().to_numpy()[t[:, None] - 24 + H % 24]


def gbm_features(c, t, h):
    z = c.pm_in[:, 0]
    cz = np.concatenate([[0], np.cumsum(z)])
    cwx = np.concatenate([np.zeros((1, len(WX))), np.cumsum(c.cov[:, :len(WX)], 0)])
    return np.column_stack([
        z[t[:, None] - 24 + np.arange(24)],                    # last 24 hours
        (cz[t] - cz[t - 72]) / 72, (cz[t] - cz[t - 168]) / 168,  # 3-day and 7-day means
        c.cov[t + h],                                          # weather and clock at target hour
        (cwx[t + h + 1] - cwx[t]) / (h + 1)[:, None],          # mean weather until then
        h, np.full(len(t), c.idx),
    ])


def fit_gbm(cities):
    rng = np.random.default_rng(0)
    X, y = [], []
    for c in cities:
        t = np.repeat(c.issue_times("2000-01-01", TRAIN_END, stride=2), 4)
        h = rng.integers(0, HORIZON, len(t))
        target = (np.log1p(c.pm[t + h]) - c.mu) / c.sd
        ok = ~np.isnan(target)
        X.append(gbm_features(c, t[ok], h[ok]))
        y.append(target[ok])
    gbm = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.08,
                                        early_stopping=True, random_state=0)
    return gbm.fit(np.concatenate(X), np.concatenate(y))


def gbm_predict(gbm, c, t):
    tt, hh = np.repeat(t, HORIZON), np.tile(H, len(t))
    return c.to_ugm3(gbm.predict(gbm_features(c, tt, hh))).reshape(len(t), HORIZON)


@torch.no_grad()
def model_predict(model, c, t):
    """Returns [N, 72, 3] quantiles in µg/m³."""
    ds = Windows([c], "2000-01-01", "2100-01-01")
    ds.index = [(c, i) for i in t]
    out = [model(city.to(DEVICE), past.to(DEVICE), fut.to(DEVICE)).cpu().numpy()
           for city, past, fut, _ in DataLoader(ds, batch_size=1024)]
    return c.to_ugm3(np.concatenate(out))


def main():
    cities = load_cities()
    model = build_model(cities).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    gbm = fit_gbm(cities)

    rows = []
    for c in cities:
        t = c.issue_times(VAL_END, "2100-01-01", stride=6)
        y = truth(c, t)
        q = model_predict(model, c, t)
        preds = {"persistence": persistence(c, t), "diurnal": diurnal_persistence(c, t),
                 "gbm": gbm_predict(gbm, c, t), "model": q[..., 1]}
        row = {"city": c.name, "forecasts": len(t), "mean_pm25": float(np.nanmean(y))}
        for name, p in preds.items():
            err = np.abs(p - y)
            row[name] = float(np.nanmean(err))
            for d in range(3):
                row[f"{name}_day{d + 1}"] = float(np.nanmean(err[:, d * 24:(d + 1) * 24]))
        inside = (y >= q[..., 0]) & (y <= q[..., 2])
        row["coverage_80"] = float(inside[~np.isnan(y)].mean())
        rows.append(row)

    df = pd.DataFrame(rows).set_index("city")
    df.loc["ALL"] = df.mean()  # unweighted mean across cities
    df["skill_vs_persistence"] = 1 - df.model / df.persistence
    df["skill_vs_gbm"] = 1 - df.model / df.gbm
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "backtest.json").write_text(json.dumps(df.reset_index().to_dict("records"), indent=1))
    cols = ["forecasts", "mean_pm25", "persistence", "diurnal", "gbm", "model",
            "skill_vs_persistence", "skill_vs_gbm", "coverage_80"]
    print(df[cols].round(2).to_string())
    print()
    print(df.loc[["ALL"], [f"{m}_day{d}" for m in ("persistence", "gbm", "model") for d in (1, 2, 3)]].round(2).T.to_string())


if __name__ == "__main__":
    main()

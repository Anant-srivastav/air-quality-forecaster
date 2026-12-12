"""Draw the README charts from the backtest. Usage: python -m aqf.plots"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import HORIZON, VAL_END, load_cities
from .evaluate import (H, RESULTS, fit_gbm, gbm_predict, model_predict, persistence, truth)
from .train import DEVICE, MODEL_PATH, build_model

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})


def main():
    cities = load_cities()
    model = build_model(cities).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    gbm = fit_gbm(cities)

    curves = {"Persistence": [], "Gradient boosting": [], "This model": []}
    examples = {}
    for c in cities:
        t = c.issue_times(VAL_END, "2100-01-01", stride=6)
        y, q = truth(c, t), model_predict(model, c, t)
        preds = {"Persistence": persistence(c, t), "Gradient boosting": gbm_predict(gbm, c, t),
                 "This model": q[..., 1]}
        for name, p in preds.items():
            curves[name].append(np.nanmean(np.abs(p - y), 0))
        # A typical forecast, not a flattering one: the one with this city's median error.
        err = np.nanmean(np.abs(q[..., 1] - y), 1)
        full = np.flatnonzero(np.isnan(y).mean(1) < 0.1)  # mostly observed windows
        i = full[np.argsort(err[full])[len(full) // 2]]
        examples[c.name] = (c, t[i], q[i])

    # Chart 1: error by hours ahead, averaged across cities.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, per_city), color in zip(curves.items(), (AQUA, ORANGE, BLUE)):
        m = np.mean(per_city, 0)
        ax.plot(H + 1, m, color=color, linewidth=2, label=name)
    ax.set(xlabel="Hours ahead", ylabel="Mean absolute error (µg/m³)", xlim=(1, HORIZON),
           xticks=[1, 12, 24, 36, 48, 60, 72], ylim=(0, None))
    ax.set_title("Forecast error by hours ahead, average of 8 cities", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "error_by_horizon.png", dpi=160)

    # Chart 2: one typical forecast per city.
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, (name, (c, t, q)) in zip(axes.flat, examples.items()):
        past, fut = np.arange(-72, 0), np.arange(HORIZON)
        ax.plot(past, c.pm[t - 72:t], color=MUTED, linewidth=1.5, label="Observed")
        ax.plot(fut, c.pm[t:t + HORIZON], color=MUTED, linewidth=1.5)
        ax.fill_between(fut, q[:, 0], q[:, 2], color=BLUE, alpha=0.18, linewidth=0, label="80% band")
        ax.plot(fut, q[:, 1], color=BLUE, linewidth=2, label="Forecast")
        ax.axvline(0, color=INK, linewidth=0.8, linestyle=":")
        ax.set_title(f"{name.replace('_', ' ').title()}, issued {c.time[t]:%d %b %Y}", loc="left",
                     color=INK, fontsize=10)
        ax.set(xticks=[-72, -48, -24, 0, 24, 48, 72], ylim=(0, None))
    for ax in axes[1]:
        ax.set_xlabel("Hours from forecast time")
    for ax in axes[:, 0]:
        ax.set_ylabel("PM2.5 (µg/m³)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=3)
    fig.suptitle("A typical 72-hour forecast per city (the one with that city's median error)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "example_forecasts.png", dpi=160)
    print("wrote", RESULTS / "error_by_horizon.png", "and", RESULTS / "example_forecasts.png")


if __name__ == "__main__":
    main()

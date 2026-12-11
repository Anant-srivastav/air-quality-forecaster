"""Turn per-city parquet files into model-ready arrays and forecast windows.

A forecast issued at hour t sees PM2.5 and weather for the past HIST hours,
weather for the next HORIZON hours, and must predict PM2.5 for t .. t+HORIZON-1.
"""
import numpy as np
import pandas as pd
import torch

from .cities import CITIES
from .ingest import DATA

HIST, HORIZON = 168, 72
TRAIN_END, VAL_END = "2025-09-01", "2025-12-01"  # test = everything after VAL_END
WX = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
      "wind_speed_10m", "boundary_layer_height"]


class City:
    """Arrays for one city. `cov` is known into the future; `pm` is not."""

    def __init__(self, name: str, idx: int):
        df = pd.read_parquet(DATA / f"{name}.parquet")
        self.name, self.idx, self.time = name, idx, df.index
        train = df.index < TRAIN_END

        self.pm = df.pm25.to_numpy(np.float32)  # raw µg/m³, NaN where missing
        logpm = np.log1p(df.pm25)
        self.mu, self.sd = float(logpm[train].mean()), float(logpm[train].std())
        filled = ((logpm - self.mu) / self.sd).ffill(limit=6).fillna(0.0)
        self.pm_in = np.stack([filled, df.pm25.isna()], 1).astype(np.float32)

        wx = df[WX].ffill().bfill()
        wx = (wx - wx[train].mean()) / wx[train].std()
        wdir = np.deg2rad(df.wind_direction_10m.ffill().bfill())
        local = df.index + pd.Timedelta(hours=CITIES[name]["lon"] / 15)  # solar time
        hour = 2 * np.pi * (local.hour + local.minute / 60) / 24
        doy = 2 * np.pi * local.dayofyear / 365.25
        dow = 2 * np.pi * local.dayofweek / 7
        cyc = [f(a) for a in (wdir, hour, doy, dow) for f in (np.sin, np.cos)]
        self.cov = np.column_stack([wx.to_numpy(), *cyc]).astype(np.float32)

    def issue_times(self, start: str, end: str, stride: int = 1) -> np.ndarray:
        """Indices t in [start, end) with enough history and at least one target."""
        lo = max(HIST, self.time.searchsorted(pd.Timestamp(start, tz="UTC")))
        hi = min(len(self.pm) - HORIZON, self.time.searchsorted(pd.Timestamp(end, tz="UTC")))
        ok = ~np.isnan(self.pm)
        c = np.concatenate([[0], np.cumsum(ok)])
        t = np.arange(lo, hi, stride)
        hist_ok = (c[t] - c[t - HIST]) >= 0.8 * HIST
        recent_ok = (c[t] - c[t - 6]) > 0  # an observation in the last 6h
        tgt_ok = (c[t + HORIZON] - c[t]) > 0
        return t[hist_ok & recent_ok & tgt_ok]

    def to_ugm3(self, z):
        return np.expm1(z * self.sd + self.mu)


def load_cities() -> list[City]:
    return [City(name, i) for i, name in enumerate(CITIES)]


class Windows(torch.utils.data.Dataset):
    def __init__(self, cities: list[City], start: str, end: str, stride: int = 1):
        self.cities = cities
        self.index = [(c, t) for c in cities for t in c.issue_times(start, end, stride)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        c, t = self.index[i]
        past = np.concatenate([c.pm_in[t - HIST:t], c.cov[t - HIST:t]], 1)
        target = (np.log1p(c.pm[t:t + HORIZON]) - c.mu) / c.sd  # NaN where missing
        return c.idx, past, c.cov[t:t + HORIZON], target

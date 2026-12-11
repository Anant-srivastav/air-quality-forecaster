"""Download hourly PM2.5 (OpenAQ public archive) and weather (Open-Meteo) per city.

Usage: python -m aqf.ingest [start_date] [end_date]
"""
import gzip
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .cities import CITIES

DATA = Path(__file__).resolve().parent.parent / "data"
S3 = "https://openaq-data-archive.s3.amazonaws.com/"
WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
    "wind_speed_10m", "wind_direction_10m", "boundary_layer_height",
]
HTTP = requests.Session()  # reuse connections across thousands of small files
HTTP.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=3))


def _list_keys(location_id: int, year: int) -> list[str]:
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": f"records/csv.gz/locationid={location_id}/year={year}/"}
        if token:
            params["continuation-token"] = token
        xml = HTTP.get(S3, params=params, timeout=60).text
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)<", xml)
        if not m:
            return keys
        token = m.group(1)


def _read_key(key: str) -> pd.DataFrame:
    cached = DATA / "raw" / key.rsplit("/", 1)[1]  # cache so interrupted runs resume
    if not cached.exists():
        for attempt in range(4):
            try:
                raw = HTTP.get(S3 + key, timeout=30).content
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
        cached.write_bytes(raw)
    df = pd.read_csv(io.BytesIO(gzip.decompress(cached.read_bytes())))
    return df[df.parameter == "pm25"][["location_id", "datetime", "value"]]


def fetch_pm25(location_ids: list[int], start: str, end: str) -> pd.Series:
    """Hourly PM2.5 in UTC, averaged across a city's stations."""
    lo, hi = start.replace("-", ""), end.replace("-", "")
    keys = [
        k for loc in location_ids
        for year in range(int(start[:4]), int(end[:4]) + 1)
        for k in _list_keys(loc, year)
        if lo <= k[-15:-7] <= hi
    ]
    with ThreadPoolExecutor(32) as pool:
        df = pd.concat(pool.map(_read_key, keys))
    df["time"] = pd.to_datetime(df.datetime, utc=True).dt.floor("h")
    df = df[(df.value > 0) & (df.value < 1000)]  # drop sensor error codes
    return df.groupby("time").value.mean().rename("pm25")


def fetch_weather(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
                "hourly": ",".join(WEATHER_VARS), "timezone": "UTC"},
        timeout=120,
    )
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df.time, utc=True)
    return df.set_index("time")


def main(start: str, end: str) -> None:
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    for name, c in CITIES.items():
        pm = fetch_pm25(c["locations"], start, end)
        wx = fetch_weather(c["lat"], c["lon"], start, end)
        df = wx.join(pm)  # weather index is the complete hourly grid
        df.to_parquet(DATA / f"{name}.parquet")
        print(f"{name}: {len(df)} hours, {df.pm25.notna().mean():.0%} with PM2.5")


if __name__ == "__main__":
    main(*(sys.argv[1:3] or ["2024-01-01", "2026-11-30"]))

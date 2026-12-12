# Air quality forecaster

Forecasts hourly PM2.5 for the next 72 hours in eight cities (Delhi, Bangkok,
Tokyo, Hong Kong, Taipei, London, Los Angeles, Bogotá), with an 80% uncertainty
band, and scores every forecast against real sensor readings.

## Results

Backtest on a held-out year (December 2025 to November 2026). Every model
forecasts 72 hours from the same issue times, one every 6 hours. Scores are mean
absolute error in µg/m³; lower is better.

| City | Forecasts | Mean PM2.5 | Persistence | Repeat yesterday | Gradient boosting | **This model** | vs persistence | vs boosting | 80% band coverage |
|---|---|---|---|---|---|---|---|---|---|
| Delhi | 1447 | 83.5 | 38.46 | 34.93 | 26.28 | **25.54** | 34% | 3% | 75% |
| Bangkok | 1448 | 20.9 | 4.69 | 5.37 | 4.23 | **3.45** | 26% | 18% | 82% |
| Tokyo | 1380 | 8.7 | 4.65 | 5.04 | 3.07 | **2.85** | 39% | 7% | 75% |
| Hong Kong | 1178 | 19.5 | 7.21 | 7.16 | 5.06 | **4.99** | 31% | 2% | 80% |
| Taipei | 1411 | 11.5 | 5.19 | 5.65 | **3.78** | 3.80 | 27% | 0% | 76% |
| London | 1448 | 10.1 | 4.82 | 5.15 | 3.36 | **3.05** | 37% | 9% | 80% |
| Los Angeles | 737 | 11.9 | 5.52 | 5.53 | 4.58 | **4.07** | 26% | 11% | 70% |
| Bogotá | 997 | 11.9 | 4.82 | 5.05 | 4.00 | **3.77** | 22% | 6% | 74% |
| **Average** | | 22.2 | 9.42 | 9.24 | 6.79 | **6.44** | 32% | 5% | 77% |

Average error by forecast day:

| | Day 1 | Day 2 | Day 3 |
|---|---|---|---|
| Persistence | 7.62 | 9.93 | 10.72 |
| Gradient boosting | 6.05 | 7.02 | 7.31 |
| This model | 5.61 | 6.71 | 7.00 |

![Forecast error by hours ahead](results/error_by_horizon.png)

One typical forecast per city: the one with that city's median error, not a
hand-picked good one.

![Example forecasts](results/example_forecasts.png)

### Caveats

- **Weather inputs are optimistic.** The backtest feeds every model the weather
  that actually happened (reanalysis) for the 72 hours ahead. A live forecast
  has to use a weather forecast instead, so live errors will be higher.
- **The uncertainty band is slightly too narrow.** It should contain 80% of
  readings and contains 77% on average (70% in Los Angeles).
- **Delhi 2024 is one station.** Its government stations enter the archive in
  2025, so the city average shifts when they join.
- **Data gaps.** Bogotá has no readings for April to June 2026; Los Angeles and
  Taipei have partial quarters.

## How it works

- **Data.** Hourly PM2.5 from the [OpenAQ](https://openaq.org) public archive,
  averaged over four or five stations per city, joined with hourly weather from
  [Open-Meteo](https://open-meteo.com) (temperature, humidity, rain, pressure,
  wind, boundary layer height). January 2024 to November 2026.
- **Model.** One GRU encoder-decoder shared by all cities, with a learned city
  embedding. The encoder reads 7 days of PM2.5 and weather; the decoder reads
  the next 72 hours of weather and outputs the 10th, 50th and 90th percentile
  for each hour, trained with quantile (pinball) loss. It predicts the change
  from the last reading, so "no change" is its starting point.
- **Splits.** Train to August 2025, validate September to November 2025, test
  December 2025 onward. Splits are by time, so the model never sees the future.
- **Baselines.** Persistence (last value held flat), repeat-yesterday, and a
  gradient-boosted tree model given the same history and weather.

## Run it

```bash
pip install -e .
python -m aqf.ingest      # download data (about 40,000 small files, cached in data/raw)
python -m aqf.train       # train; saves models/forecaster.pt
python -m aqf.evaluate    # backtest; writes results/backtest.json
python -m aqf.plots       # redraw the charts in results/
```

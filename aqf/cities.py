"""Cities and the OpenAQ station ids whose PM2.5 readings are averaged for each.

Stations were chosen for near-complete hourly data from 2024 through 2026.
Delhi's government stations only enter the archive in 2025, so 2024 there
comes from station 8118 alone.
"""

CITIES = {
    "delhi": {"lat": 28.61, "lon": 77.21, "locations": [8118, 6358, 6929, 5613]},
    "bangkok": {"lat": 13.76, "lon": 100.50, "locations": [1236053, 225612, 225631, 225624, 225679]},
    "tokyo": {"lat": 35.68, "lon": 139.69, "locations": [1214514, 1215541, 1215606, 1214515, 1215290]},
    "hong_kong": {"lat": 22.32, "lon": 114.17, "locations": [7728, 7734, 7731, 7732, 7735]},
    "taipei": {"lat": 25.03, "lon": 121.57, "locations": [3883, 10598, 3900, 3911, 3846]},
    "london": {"lat": 51.51, "lon": -0.13, "locations": [225803, 225850, 225713, 225719, 270693]},
    "los_angeles": {"lat": 34.05, "lon": -118.24, "locations": [947180, 947201, 947317, 947254, 947235]},
    "bogota": {"lat": 4.71, "lon": -74.07, "locations": [10834, 10615, 268067, 10535, 10626]},
}

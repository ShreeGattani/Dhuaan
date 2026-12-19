"""Download raw history for each winter season and store it (local data/ or S3).

Re-running skips seasons that are already downloaded, so an interrupted run can resume.
"""

from __future__ import annotations

from .. import config, storage
from ..ingest import firms, openaq, weather


def raw_key(kind: str, season: int) -> str:
    return f"raw/{kind}/season={season}"


def fetch_season(season: int, force: bool = False) -> None:
    start, end = config.season_dates(season)
    cities = config.load_cities()
    print(f"== Season {season}: {start} .. {end}")

    if force or storage.get_table(raw_key("fires", season)) is None:
        storage.put_table(raw_key("fires", season), firms.fetch_range(start, end))

    if force or storage.get_table(raw_key("wind", season)) is None:
        storage.put_table(raw_key("wind", season), weather.fetch_wind_grid_season(start, end))

    if force or storage.get_table(raw_key("cityweather", season)) is None:
        print("  city weather")
        storage.put_table(raw_key("cityweather", season), weather.fetch_city_weather(cities, start, end))

    if force or storage.get_table(raw_key("pm25", season)) is None:
        hourly = openaq.history_from_archive(config.load_stations(), start, end)
        daily = openaq.city_daily(hourly)
        print(f"  PM2.5: {len(hourly)} hourly rows -> {len(daily)} city-days")
        storage.put_table(raw_key("pm25", season), daily)


def fetch_all(seasons=None, force: bool = False) -> None:
    for s in seasons or config.HISTORY_SEASONS:
        fetch_season(s, force=force)

"""
weather.py - read the current weather for a place name.

The API key is read from the environment (.env file) on the SERVER only, so
it is never visible in the browser.

Because the internet is not always available, every successful reply is also
written to data/weather_cache.json. If the API cannot be reached the page can
still show the last saved reading - clearly marked with the time it was
actually fetched, so an old value is never shown as if it were current.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import requests

import config

CACHE_FILE = config.DATA_DIR / "weather_cache.json"
REQUEST_TIMEOUT = 8
ARCHIVE_TIMEOUT = 20


def _read_cache() -> dict:
    if not CACHE_FILE.exists():
        return {}
    try:
        with open(CACHE_FILE, encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {}


def _write_cache(cache: dict) -> None:
    config.DATA_DIR.mkdir(exist_ok=True)
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=2)
    except OSError:
        pass


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _annual_totals(dates: list, amounts: list) -> dict:
    """Add up daily rainfall into a running total for each calendar year."""
    totals: dict = {}
    for day, amount in zip(dates, amounts):
        if amount is None:
            continue
        year = str(day)[:4]
        totals[year] = totals.get(year, 0.0) + float(amount)
    return totals


def annual_rainfall_mm(latitude, longitude) -> float | None:
    """
    Average annual rainfall in mm for a location, or None if it cannot be had.

    The current-weather API only reports the rain of the last hour, so instead
    we take the daily rainfall of the WMO standard 30-year climate normal
    (1991-2020) from Open-Meteo's free archive, total each year, and average
    those year totals - which is what "average annual rainfall" means.

    Using the full 30-year normal (rather than only the last few years) avoids
    a run of wet or dry years skewing the figure, so it lands close to the
    official long-term averages.

    Any problem (missing coordinates, no internet, unusable reply) returns
    None so the page can honestly say "not available" rather than guess.
    """
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return None

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{config.RAINFALL_NORMAL_START_YEAR}-01-01",
        "end_date": f"{config.RAINFALL_NORMAL_END_YEAR}-12-31",
        "daily": "precipitation_sum",
        "timezone": "auto",
        "precipitation_unit": "mm",
    }

    try:
        response = requests.get(config.OPEN_METEO_URL, params=params, timeout=ARCHIVE_TIMEOUT)
        if response.status_code != 200:
            return None
        payload = response.json()
    except (requests.exceptions.RequestException, ValueError):
        return None

    daily = payload.get("daily") or {}
    totals = _annual_totals(daily.get("time") or [], daily.get("precipitation_sum") or [])
    if not totals:
        return None
    return round(sum(totals.values()) / len(totals), 1)


WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Freezing drizzle",
    61: "Slight rain", 63: "Rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Freezing rain",
    71: "Slight snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def describe_code(code) -> str:
    """Turn a WMO weather code into a short readable phrase."""
    try:
        return WMO_CODES.get(int(code), "Unknown")
    except (TypeError, ValueError):
        return "Unknown"


def daily_forecast(latitude, longitude) -> list | None:
    """
    A 7-day daily forecast for a location (today first), or None if it cannot
    be had.

    Unlike the current-weather call, this comes from Open-Meteo's forecast
    endpoint, which is free and needs no API key: one row per day with the
    weather code, minimum/maximum temperature, total rain and the highest
    chance of rain. Any problem (missing coordinates, no internet, unusable
    reply) returns None, so the page simply leaves the forecast out rather
    than inventing numbers.
    """
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return None

    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                 "precipitation_sum,precipitation_probability_max",
        "timezone": "auto",
        "forecast_days": config.FORECAST_DAYS,
    }

    try:
        response = requests.get(
            config.OPEN_METEO_FORECAST_URL, params=params, timeout=REQUEST_TIMEOUT
        )
        if response.status_code != 200:
            return None
        payload = response.json()
    except (requests.exceptions.RequestException, ValueError):
        return None

    daily = payload.get("daily") or {}
    days = daily.get("time") or []
    if not days:
        return None

    codes = daily.get("weather_code") or []
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    rain = daily.get("precipitation_sum") or []
    chance = daily.get("precipitation_probability_max") or []

    def at(values: list, index: int):
        return values[index] if index < len(values) else None

    def number(value, digits=1):
        return None if value is None else round(float(value), digits)

    forecast = []
    for index, day in enumerate(days):
        parsed = datetime.strptime(str(day), "%Y-%m-%d")
        forecast.append({
            "date": str(day),
            "weekday": parsed.strftime("%a"),
            "date_label": parsed.strftime("%d %b"),
            "is_today": index == 0,
            "condition": describe_code(at(codes, index)),
            "temp_max_c": number(at(highs, index)),
            "temp_min_c": number(at(lows, index)),
            "rainfall_mm": number(at(rain, index)),
            "rain_chance_pct": None if at(chance, index) is None else int(at(chance, index)),
        })
    return forecast


def is_configured() -> bool:
    """True when a weather API key has been set in the environment."""
    return config.weather_configured()


def get_weather(city: str) -> dict:
    """
    Look up the current weather for one city.

    Always returns a dictionary. When something goes wrong, "ok" is False and
    "error" explains the problem in plain language. If we have an older saved
    reading we return that too, with "from_cache": True.
    """
    city = (city or "").strip()
    if not city:
        return {"ok": False, "error": "Please type a city or district name."}

    if not is_configured():
        return {
            "ok": False,
            "error": "Live weather is not set up yet: the OPENWEATHER_API_KEY is missing. "
            "Add it to your .env file and restart the app.",
            "cache": _cached_for(city),
        }

    params = {
        "q": f"{city},IN",
        "appid": config.OPENWEATHER_API_KEY,
        "units": "metric",
    }

    try:
        response = requests.get(config.OPENWEATHER_URL, params=params, timeout=REQUEST_TIMEOUT)
    except requests.exceptions.Timeout:
        return {
            "ok": False,
            "error": "The weather service did not reply in time. You may be offline.",
            "cache": _cached_for(city),
        }
    except requests.exceptions.RequestException as error:
        return {
            "ok": False,
            "error": f"Could not reach the weather service ({error.__class__.__name__}). "
            "Live weather needs an internet connection.",
            "cache": _cached_for(city),
        }

    if response.status_code == 404:
        return {"ok": False, "error": f"No place called '{city}' was found in India."}
    if response.status_code == 401:
        return {
            "ok": False,
            "error": "The weather API key was rejected. Check OPENWEATHER_API_KEY in your .env "
            "file - new keys can take up to a couple of hours to activate.",
        }
    if response.status_code != 200:
        return {
            "ok": False,
            "error": f"The weather service returned status {response.status_code}.",
            "cache": _cached_for(city),
        }

    try:
        payload = response.json()
    except ValueError:
        return {"ok": False, "error": "The weather service sent an unreadable reply."}

    reading = _shape_response(payload, city)
    if reading is None:
        return {"ok": False, "error": "The weather reply was missing the expected fields."}

    cache = _read_cache()
    saved = cache.get(city.lower()) or {}
    coord = payload.get("coord") or {}
    annual = annual_rainfall_mm(coord.get("lat"), coord.get("lon"))
    if annual is None:
        annual = saved.get("annual_rainfall_mm")
    reading["annual_rainfall_mm"] = annual

    forecast = daily_forecast(coord.get("lat"), coord.get("lon"))
    reading["forecast"] = forecast if forecast is not None else saved.get("forecast")

    cache[city.lower()] = reading
    _write_cache(cache)

    return reading


def _shape_response(payload: dict, city: str) -> dict | None:
    """Turn the raw API reply into the few fields our page shows."""
    main = payload.get("main") or {}
    weather_list = payload.get("weather") or [{}]
    wind = payload.get("wind") or {}
    rain = payload.get("rain") or {}

    if "temp" not in main:
        return None

    observed = payload.get("dt")
    observed_text = (
        datetime.fromtimestamp(observed, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if observed
        else "unknown"
    )

    return {
        "ok": True,
        "error": None,
        "from_cache": False,
        "city": payload.get("name", city),
        "country": (payload.get("sys") or {}).get("country", "IN"),
        "temperature_c": round(float(main["temp"]), 1),
        "feels_like_c": round(float(main.get("feels_like", main["temp"])), 1),
        "humidity_pct": int(main.get("humidity", 0)),
        "pressure_hpa": int(main.get("pressure", 0)),
        "condition": weather_list[0].get("main", ""),
        "description": weather_list[0].get("description", ""),
        "wind_speed_ms": round(float(wind.get("speed", 0)), 1),
        "rainfall_mm": round(float(rain.get("1h", 0.0)), 2) if rain else None,
        "observed_at": observed_text,
        "fetched_at_utc": _now_utc(),
    }


def _cached_for(city: str) -> dict | None:
    """Return the last saved reading for a city, relabelled as cached data."""
    saved = _read_cache().get(city.lower())
    if not saved:
        return None
    cached = dict(saved)
    cached["from_cache"] = True
    cached["ok"] = True
    return cached

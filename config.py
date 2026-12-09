"""
config.py - one place where the whole app reads its settings.

Every secret comes from environment variables (loaded from a local ".env"
file that is never committed). Nothing secret is written into the HTML or
the JavaScript, so the browser never sees an API key it should not have.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(".env.local")
    load_dotenv(".env")
except ImportError:
    pass


def env_value(*names, default=""):
    """
    Return the first of several environment variable names that is set.

    Two spellings are accepted for the Firebase values: the plain
    FIREBASE_* names this project has always used, and the VITE_FIREBASE_*
    names that Firebase itself suggests when you register a web app. Both
    point at the same setting, so users do not have to rename anything.
    """
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return default


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
UPLOAD_DIR = BASE_DIR / "uploads"

SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-insecure-key-change-me")
FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "1") == "1"
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "5000"))

OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "").strip()
OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
RAINFALL_NORMAL_START_YEAR = 1991
RAINFALL_NORMAL_END_YEAR = 2020

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS = 7

MANDI_API_URL = os.environ.get("MANDI_API_URL", "https://mandi-api.onrender.com").strip()
DATA_GOV_API_KEY = os.environ.get("DATA_GOV_API_KEY", "").strip()
DATA_GOV_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"
DATA_GOV_URL = f"https://api.data.gov.in/resource/{DATA_GOV_RESOURCE_ID}"

FIREBASE_WEB_CONFIG = {
    "apiKey": env_value("FIREBASE_API_KEY", "VITE_FIREBASE_API_KEY"),
    "authDomain": env_value("FIREBASE_AUTH_DOMAIN", "VITE_FIREBASE_AUTH_DOMAIN"),
    "projectId": env_value("FIREBASE_PROJECT_ID", "VITE_FIREBASE_PROJECT_ID"),
    "storageBucket": env_value("FIREBASE_STORAGE_BUCKET", "VITE_FIREBASE_STORAGE_BUCKET"),
    "messagingSenderId": env_value("FIREBASE_MESSAGING_SENDER_ID", "VITE_FIREBASE_MESSAGING_SENDER_ID"),
    "appId": env_value("FIREBASE_APP_ID", "VITE_FIREBASE_APP_ID"),
}

FIREBASE_SERVICE_ACCOUNT = os.environ.get("FIREBASE_SERVICE_ACCOUNT", "serviceAccountKey.json").strip()

MAX_UPLOAD_MB = 5


def firebase_web_configured() -> bool:
    """
    True when the browser side Firebase config is complete.
    The web config is what the login / sign-up pages need in order to work.
    """
    required = ["apiKey", "authDomain", "projectId", "appId"]
    return all(FIREBASE_WEB_CONFIG.get(key) for key in required)


def firebase_admin_configured() -> bool:
    """
    True when the server side service account key file exists on disk.
    The server needs this to read and write user data in Firestore.
    """
    path = Path(FIREBASE_SERVICE_ACCOUNT)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.is_file()


def firebase_project_id() -> str:
    """
    The Firebase project id.

    It is needed on the server to check that an incoming ID token really
    belongs to this project (the token carries the project id in its
    "audience" field).
    """
    return FIREBASE_WEB_CONFIG.get("projectId", "")


def weather_configured() -> bool:
    """True when a weather API key is available."""
    return bool(OPENWEATHER_API_KEY)


def data_gov_configured() -> bool:
    """True when a data.gov.in API key is available for live mandi prices."""
    return bool(DATA_GOV_API_KEY)


def config_status() -> dict:
    """
    Small helper used by the dashboard to show the user exactly which
    integrations still need configuration.
    """
    return {
        "firebase_web": firebase_web_configured(),
        "firebase_admin": firebase_admin_configured(),
        "weather": weather_configured(),
        "live_prices": True,
    }

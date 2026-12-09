"""
app.py - Smart Agriculture Assistant (Flask web application)

This file is the entry point of the website. It contains one function per
page. Each function is short on purpose so it is easy to explain:

    1. read what the user sent   (request.form / request.files)
    2. call the matching module  (modules/...)
    3. hand the result to a page (render_template)

Run it with:   python app.py      then open http://127.0.0.1:5000
"""

import os
import uuid

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from functools import wraps

import config

from modules import crop_recommendation, disease_detection, market_prices, profitability, weather
from modules import firebase_auth
from modules import demo_auth
from modules import storage

app = Flask(__name__)
app.secret_key = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

config.UPLOAD_DIR.mkdir(exist_ok=True)
config.REPORTS_DIR.mkdir(exist_ok=True)


def current_user():
    """Return the logged-in user dict from the session, or None."""
    return session.get("user")


def login_required(view):
    """
    Decorator for pages that must not be opened without logging in.
    If the visitor is not logged in we send them to the login page.
    """

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user():
            flash("Please log in to open that page.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def safe_redirect_target(target, fallback):
    """
    Only allow "next" to point inside this website.

    Without this check somebody could write /login?next=https://bad.example and
    be bounced to another site right after logging in. A safe target is a plain
    path that starts with a single "/".
    """
    if target and target.startswith("/") and not target.startswith("//"):
        return target
    return fallback


@app.context_processor
def inject_globals():
    """Values every template can use without being passed explicitly."""
    return {
        "user": current_user(),
        "config_status": config.config_status(),
        "firebase_config": config.FIREBASE_WEB_CONFIG,
    }


@app.route("/")
@login_required
def home():
    return render_template("home.html")


@app.route("/service-worker.js")
def service_worker():
    """
    Serve the service worker from the site root.

    A service worker can only control pages inside its own folder, so when the
    file was served from /static/ it was limited to static files and could not
    handle page navigation. Serving it from "/" gives it the whole site.
    """
    response = send_from_directory(
        app.static_folder, "service-worker.js", mimetype="application/javascript"
    )
    response.headers["Service-Worker-Allowed"] = "/"
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.route("/signup", methods=["GET", "POST"])
def signup():
    return _signup_page(force_demo=False)


@app.route("/demo-signup", methods=["GET", "POST"])
def demo_signup():
    """The demo sign-up page: always the local form, whatever Firebase says."""
    return _signup_page(force_demo=True)


def _signup_page(force_demo):
    """Shared code behind /signup and /demo-signup."""
    if current_user():
        return redirect(url_for("dashboard"))

    demo_mode = force_demo or not config.firebase_web_configured()
    typed = {}
    error = None

    if request.method == "POST":
        if not demo_mode:
            flash("Please use the sign-up form on this page.", "warning")
            return redirect(url_for("signup"))

        typed = {
            "fullName": request.form.get("fullName", "").strip(),
            "email": request.form.get("email", "").strip(),
        }
        user, error = demo_auth.sign_up(
            typed["fullName"],
            typed["email"],
            request.form.get("password", ""),
        )
        if user:
            session["user"] = user
            session.permanent = True
            flash("Welcome! Your account is ready.", "success")
            return redirect(
                safe_redirect_target(request.form.get("next", ""), url_for("dashboard"))
            )

    return render_template(
        "signup.html",
        demo_mode=demo_mode,
        demo_page=force_demo,
        typed=typed,
        error=error,
        form_action=url_for("demo_signup" if force_demo else "signup"),
        login_url=url_for("demo_login") if force_demo else url_for("login"),
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    return _login_page(force_demo=False)


@app.route("/demo-login", methods=["GET", "POST"])
def demo_login():
    """The demo login page: always the local form, whatever Firebase says."""
    return _login_page(force_demo=True)


def _login_page(force_demo):
    """Shared code behind /login and /demo-login."""
    if current_user():
        return redirect(url_for("dashboard"))

    demo_mode = force_demo or not config.firebase_web_configured()
    typed_email = ""
    error = None
    next_url = request.values.get("next", "")

    if request.method == "POST":
        if not demo_mode:
            flash("Please use the login form on this page.", "warning")
            return redirect(url_for("login"))

        typed_email = request.form.get("email", "").strip()
        user, error = demo_auth.log_in(typed_email, request.form.get("password", ""))
        if user:
            session["user"] = user
            session.permanent = True
            flash("Welcome back!", "success")
            return redirect(safe_redirect_target(next_url, url_for("dashboard")))

    return render_template(
        "login.html",
        demo_mode=demo_mode,
        demo_page=force_demo,
        typed_email=typed_email,
        error=error,
        next_url=next_url,
        form_action=url_for("demo_login" if force_demo else "login"),
        signup_url=url_for("demo_signup") if force_demo else url_for("signup"),
    )


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


@app.route("/api/session", methods=["POST"])
def create_session():
    """
    Called by the browser right after a successful Firebase sign-in.
    The browser sends the Firebase ID token, the server verifies it and
    only then starts a Flask session. A token that fails verification is
    rejected - we never trust the browser by itself.
    """
    data = request.get_json(silent=True) or {}
    id_token = data.get("idToken", "")
    if not id_token:
        return jsonify({"ok": False, "error": "Missing ID token."}), 400

    if not firebase_auth.can_verify():
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Firebase is not configured on the server. "
                    "Add the Firebase web config to your .env or .env.local "
                    "file and restart the app.",
                }
            ),
            503,
        )

    claims = firebase_auth.verify_token(id_token)
    if not claims:
        return jsonify({"ok": False, "error": "Invalid or expired token."}), 401

    session["user"] = {
        "uid": claims["uid"],
        "email": claims.get("email", ""),
        "name": claims.get("name") or claims.get("email", "").split("@")[0],
        "email_verified": bool(claims.get("email_verified")),
        "mode": "firebase",
    }
    session.permanent = True
    return jsonify({"ok": True, "redirect": safe_redirect_target(data.get("redirect"), url_for("dashboard"))})


@app.route("/dashboard")
@login_required
def dashboard():
    user = current_user()
    profile = storage.get_farm_profile(user["uid"])
    predictions = storage.get_predictions(user["uid"], limit=5)
    return render_template(
        "dashboard.html",
        profile=profile,
        predictions=predictions,
        total_predictions=storage.count_predictions(user["uid"]),
    )


@app.route("/api/farm-profile", methods=["POST"])
@login_required
def save_farm_profile():
    """Save the farmer profile form shown on the dashboard."""
    fields = [
        "full_name",
        "state",
        "district",
        "farm_area_acres",
        "soil_type",
        "soil_texture",
        "elevation_m",
        "irrigation",
        "preferred_crop",
        "watch_crops",
    ]
    profile = {key: request.form.get(key, "").strip() for key in fields}

    ok, message = storage.save_farm_profile(current_user()["uid"], profile)
    flash(message, "success" if ok else "error")
    return redirect(url_for("dashboard"))


@app.route("/history")
@login_required
def history():
    kind = request.args.get("kind", "all")
    records = storage.get_predictions(current_user()["uid"], limit=100, kind=kind)
    return render_template("history.html", records=records, kind=kind)


@app.route("/crop-recommendation", methods=["GET", "POST"])
@login_required
def crop_recommendation_page():
    options = crop_recommendation.get_options()
    result = None
    form_values = {}

    if request.method == "POST":
        form_values = {key: request.form.get(key, "").strip() for key in request.form}
        result = crop_recommendation.recommend(form_values)

        if result.get("ok") and current_user():
            storage.save_prediction(
                current_user()["uid"],
                kind="crop",
                title=result["recommended"]["crop"],
                summary=f"Confidence {result['recommended']['confidence']:.1%}",
                payload={"inputs": form_values, "recommended": result["recommended"]},
            )

        if result.get("ok"):
            crops = [result["recommended"]["crop"]] + [
                item["crop"] for item in result["alternatives"]
            ]
            result["profit_ranking"] = profitability.rank_by_profit(crops)

    return render_template(
        "crop_recommendation.html",
        options=options,
        result=result,
        form_values=form_values,
        profit_reference_note=profitability.REFERENCE_SOURCE,
    )


@app.route("/api/live-crop-prices")
@login_required
def api_live_crop_prices():
    crops = [name.strip() for name in request.args.get("crops", "").split(",") if name.strip()]
    crops = crops[:6]
    state = request.args.get("state", "").strip()
    return jsonify({"ok": True, "rows": profitability.live_price_rows(crops, state=state)})


@app.route("/disease-detection", methods=["GET", "POST"])
@login_required
def disease_detection_page():
    result = None

    if request.method == "POST":
        upload = request.files.get("leaf_image")
        if not upload or not upload.filename:
            flash("Please choose a leaf image first.", "warning")
        else:
            suffix = os.path.splitext(upload.filename)[1].lower() or ".jpg"
            saved_name = f"{uuid.uuid4().hex}{suffix}"
            saved_path = config.UPLOAD_DIR / saved_name
            upload.save(saved_path)

            result = disease_detection.predict(saved_path)
            result["image_url"] = url_for("uploaded_file", filename=saved_name)

            if result.get("ok") and current_user():
                storage.save_prediction(
                    current_user()["uid"],
                    kind="disease",
                    title=f"{result['crop']} - {result['disease']}",
                    summary=f"Confidence {result['confidence']:.1%}",
                    payload={
                        "label": result["label"],
                        "confidence": result["confidence"],
                    },
                )

    return render_template(
        "disease_detection.html",
        result=result,
        labels=disease_detection.get_labels(),
        model_ready=disease_detection.is_ready(),
    )


@app.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    """Serve a leaf image that the user uploaded."""
    return send_from_directory(config.UPLOAD_DIR, filename)


@app.route("/weather", methods=["GET", "POST"])
@login_required
def weather_page():
    city = request.values.get("city", "").strip()
    data = None
    if city:
        data = weather.get_weather(city)
    return render_template(
        "weather.html",
        data=data,
        city=city,
        weather_configured=config.weather_configured(),
        default_city=request.values.get("default_city", ""),
    )


@app.route("/api/weather")
def api_weather():
    """
    Small JSON endpoint used by the Crop Recommendation page to fill the
    climate boxes from real weather.

    The browser calls THIS page, not OpenWeatherMap directly, so the API key
    stays on the server and is never visible in the page source.

    Temperature and humidity come from the live weather API. Rainfall does not:
    the API reports only the rain of the last hour, while the crop model uses
    seasonal rainfall. So rainfall is filled from the state's average in the
    training data instead of pretending the two measurements are the same.
    """
    city = request.args.get("city", "").strip()
    state = request.args.get("state", "").strip()

    if not current_user():
        return jsonify({"ok": False, "error": "Please log in first."}), 401

    if not city:
        reading = {"ok": False, "error": "Please type a city or district name."}
    else:
        reading = weather.get_weather(city)

    cached = reading.get("cache")
    if reading.get("ok"):
        source = "cache" if reading.get("from_cache") else "live"
        temperature = reading.get("temperature_c")
        humidity = reading.get("humidity_pct")
        fetched_at = reading.get("fetched_at_utc")
    elif cached:
        source = "cache"
        temperature = cached.get("temperature_c")
        humidity = cached.get("humidity_pct")
        fetched_at = cached.get("fetched_at_utc")
    else:
        source = None
        temperature = humidity = fetched_at = None

    return jsonify(
        {
            "ok": source is not None,
            "error": reading.get("error"),
            "source": source,
            "city": reading.get("city") or city,
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "fetched_at_utc": fetched_at,
            "rainfall": crop_recommendation.rainfall_for_state(state),
        }
    )


@app.route("/profitability", methods=["GET", "POST"])
@login_required
def profitability_page():
    crop = request.values.get("crop", config_profitability_default())
    result = None
    reference = profitability.reference_costs(crop)
    form_values = {}

    if request.method == "POST":
        form_values = {key: request.form.get(key, "").strip() for key in request.form}
        result = profitability.calculate(form_values)

    return render_template(
        "profitability.html",
        crops=profitability.SUPPORTED_CROPS,
        crops_with_government_data=profitability.CROPS_WITH_GOVERNMENT_DATA,
        crop=crop,
        result=result,
        reference=reference,
        form_values=form_values,
    )


def config_profitability_default():
    """Default crop shown when the profitability page is first opened."""
    return profitability.SUPPORTED_CROPS[0]


def _watched_crops(profile: dict) -> list:
    """
    The crops the farmer asked to follow for live prices.

    Read from the profile's "watch_crops" (a comma-separated list). If that is
    empty we fall back to the single "preferred_crop", so the section still does
    something sensible for a profile saved before this field existed.
    """
    text = (profile.get("watch_crops") or "").strip()
    names = [name.strip() for name in text.split(",")] if text else []
    if not names:
        single = (profile.get("preferred_crop") or "").strip()
        names = [single] if single else []

    unique = []
    for name in names:
        if name and name.lower() not in [seen.lower() for seen in unique]:
            unique.append(name)
    return unique[:6]


@app.route("/market-prices")
@login_required
def market_prices_page():
    commodity = request.args.get("commodity", "").strip()
    state = request.args.get("state", "").strip()
    rows = market_prices.search(commodity=commodity, state=state, limit=100)

    profile = storage.get_farm_profile(current_user()["uid"]) or {}
    farm_state = (profile.get("state") or "").strip()
    live_groups = []
    for crop in _watched_crops(profile):
        result = market_prices.live_prices(commodity=crop, state=farm_state, limit=25)
        live_groups.append({"crop": crop, "result": result})

    return render_template(
        "market_prices.html",
        rows=rows,
        commodity=commodity,
        state=state,
        commodities=market_prices.list_commodities(),
        states=market_prices.list_states(),
        live_groups=live_groups,
        farm_state=farm_state,
    )


@app.route("/offline")
def offline():
    """Public info page, so it can always be cached and shown when offline."""
    return render_template("offline.html")


if __name__ == "__main__":
    print("Smart Agriculture Assistant starting ...")
    status = config.config_status()
    for name, ready in status.items():
        print(f"  {name:16} {'configured' if ready else 'NOT configured'}")
    app.run(host=config.HOST, port=config.PORT, debug=config.FLASK_DEBUG)

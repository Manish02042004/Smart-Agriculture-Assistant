"""
test_pages.py - does the website start, do the pages open, and does every
link in the menu point somewhere that really exists?

These tests use Flask's own test client, so no server needs to be running.
Run them with:   python -m pytest tests -v
"""

import re

import pytest

from app import app

PUBLIC_PAGES = [
    "/signup",
    "/login",
    "/demo-signup",
    "/demo-login",
]

PRIVATE_PAGES = [
    "/",
    "/offline",
    "/dashboard",
    "/history",
    "/crop-recommendation",
    "/disease-detection",
    "/weather",
    "/profitability",
    "/market-prices",
]


@pytest.fixture()
def client():
    """A fake browser that talks to the Flask app directly."""
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture()
def logged_in(client, tmp_path, monkeypatch):
    """
    A fake browser that is already signed in.

    Because the whole site is behind the login, this is the normal case for a
    real visitor, so most of the page tests below use it. The database is
    redirected into a temporary folder so the tests never touch the real
    data/agriculture.db file.
    """
    from modules import database

    monkeypatch.setattr(database, "DB_FILE", tmp_path / "test.db")

    with client.session_transaction() as flask_session:
        flask_session["user"] = {
            "uid": "test-user-1",
            "email": "tester@example.com",
            "name": "Tester",
            "email_verified": True,
            "mode": "demo",
        }
    return client


@pytest.mark.parametrize("path", PUBLIC_PAGES)
def test_public_page_opens(client, path):
    response = client.get(path)
    assert response.status_code == 200, f"{path} returned {response.status_code}"


@pytest.mark.parametrize("path", PRIVATE_PAGES)
def test_private_page_asks_for_a_login(client, path):
    response = client.get(path)
    assert response.status_code == 302, f"{path} should redirect, not open"
    assert "/login" in response.headers["Location"]


def test_unknown_page_returns_404(client):
    assert client.get("/this-page-does-not-exist").status_code == 404


def test_every_link_on_the_home_page_opens(logged_in):
    """
    Read every href out of the home page and open it. This catches the
    classic mistake of adding a link to a page whose route was never
    created, or whose endpoint name was renamed.
    """
    home = logged_in.get("/").get_data(as_text=True)
    links = set(re.findall(r'href="(/[^"#?]*)"', home))
    assert links, "no local links found on the home page at all"

    for link in sorted(links):
        response = logged_in.get(link)
        assert response.status_code in (200, 302), f"{link} -> {response.status_code}"


def test_the_menu_reaches_every_main_feature(logged_in):
    """The main feature pages must be reachable from the menu."""
    home = logged_in.get("/").get_data(as_text=True)
    for path in ["/crop-recommendation", "/disease-detection", "/weather",
                 "/market-prices", "/profitability"]:
        assert path in home, f"the menu does not link to {path}"


def _valid_crop_form() -> dict:
    """A form that the model accepts, used as the base for the bad ones."""
    return {
        "N": "90", "P": "42", "K": "43", "Temperature_C": "21",
        "Humidity_%": "82", "pH": "6.5", "Rainfall_mm": "200",
        "Elevation_m": "100", "State": "Punjab", "Soil_Type": "Loamy",
        "Soil_Texture": "Medium", "Season": "Kharif", "Irrigation": "Yes",
        "Previous_Crop": "Rice", "Crop_Rotation_History": "Yes",
    }


def test_impossible_soil_value_is_rejected_with_a_clear_message(logged_in):
    form = _valid_crop_form()
    form["N"] = "1001"
    response = logged_in.post("/crop-recommendation", data=form)
    assert response.status_code == 200
    assert b"between 0 and 1000" in response.data


def test_a_missing_required_field_is_reported(logged_in):
    form = _valid_crop_form()
    del form["Rainfall_mm"]
    response = logged_in.post("/crop-recommendation", data=form)
    assert b"Rainfall is required" in response.data


def test_profitability_asks_for_the_numbers_it_needs(logged_in):
    response = logged_in.post("/profitability", data={"crop": "Rice"})
    assert response.status_code == 200
    assert b"Farm area (acres) is required." in response.data


def test_saving_a_profile_without_logging_in_is_blocked(client):
    response = client.post("/api/farm-profile", data={"full_name": "Someone"})
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_the_weather_api_answers_json_for_a_guest(client):
    """
    /api/weather is called with fetch(), so a guest must get JSON (401) and
    not the usual HTML redirect to the login page.
    """
    response = client.get("/api/weather?city=Pune")
    assert response.status_code == 401
    assert response.get_json()["ok"] is False


def test_the_session_api_needs_a_token(client):
    response = client.post("/api/session", json={})
    assert response.status_code == 400


def test_the_session_api_rejects_a_made_up_token(client):
    """
    A token nobody signed must never create a session.

    503 means Firebase is not configured on the server at all, 401 means it
    is configured and the token was refused. Either way the answer is
    "not logged in", which is the part that matters.
    """
    response = client.post("/api/session", json={"idToken": "made-up-token"})
    assert response.status_code in (401, 503)


def test_logout_ends_the_session(client):
    response = client.get("/logout")
    assert response.status_code == 302


def test_weather_page_explains_a_missing_api_key(logged_in):
    import config

    if config.weather_configured():
        pytest.skip("a weather API key is configured, so that message is not shown")

    response = logged_in.get("/weather?city=Pune")
    assert response.status_code == 200
    assert b"OPENWEATHER_API_KEY" in response.data


def test_disease_page_says_so_when_the_model_is_not_trained(logged_in):
    from modules import disease_detection

    if disease_detection.is_ready():
        pytest.skip("the model is trained, so that notice is not shown")

    response = logged_in.get("/disease-detection")
    assert b"not available yet" in response.data


def test_choosing_a_plant_limits_the_diseases_that_can_win():
    """
    A rice leaf must never be reported as a sugarcane disease: once the plant
    is chosen, only that plant's classes are allowed to win.
    """
    from modules import disease_detection

    labels = [
        "Corn___Common_Rust",
        "Rice___Brown_Spot",
        "Sugarcane_Bacterial Blight",
        "Sugarcane_Healthy",
    ]
    rice = disease_detection._classes_for_crop(labels, "Rice")
    assert [labels[i] for i in rice] == ["Rice___Brown_Spot"]

    assert disease_detection._classes_for_crop(labels, "") == [0, 1, 2, 3]
    assert disease_detection._classes_for_crop(labels, "Mango") == [0, 1, 2, 3]


def test_the_plant_is_detected_automatically_from_the_scores():
    """
    The plant must be named on its own, with nothing typed in: adding up the
    class scores per plant and keeping the largest is what picks the crop.
    """
    from modules import disease_detection

    labels = [
        "Rice___Brown_Spot",
        "Rice___Leaf_Blast",
        "Sugarcane_Bacterial Blight",
        "Sugarcane_Healthy",
    ]
    scores = [0.30, 0.25, 0.40, 0.05]
    assert disease_detection._detect_crop(labels, scores) == "Rice"


def test_disease_form_has_no_plant_box(logged_in):
    """Nothing is typed in for the plant - the photo is enough."""
    body = logged_in.get("/disease-detection").get_data(as_text=True)
    assert 'name="leaf_image"' in body
    assert 'name="crop"' not in body


def test_weather_api_asks_for_a_city_name(logged_in):
    """Calling the weather helper without a city must say so, not crash."""
    data = logged_in.get("/api/weather").get_json()
    assert data["ok"] is False
    assert "city" in data["error"].lower()


def test_weather_api_explains_itself_when_the_lookup_fails(logged_in):
    """
    A place that does not exist must come back with a readable message.

    This also covers being offline, so the test is useful either way.
    """
    data = logged_in.get("/api/weather?city=Zzzznotaplacezzz&state=Punjab").get_json()
    assert data["ok"] is False
    assert data["error"]


def test_weather_api_never_sends_the_api_key_to_the_browser(logged_in):
    """The key lives in .env on the server and must never reach the page."""
    import config

    if not config.OPENWEATHER_API_KEY:
        pytest.skip("no API key is set, so there is nothing to leak")

    response = logged_in.get("/api/weather?city=Pune&state=Maharashtra")
    assert config.OPENWEATHER_API_KEY not in response.get_data(as_text=True)


def test_rainfall_helper_gives_a_sensible_state_average():
    """
    Rainfall for the crop form comes from the training data, not from the
    weather API, because the API only knows the last hour of rain.
    """
    from modules import crop_recommendation

    options = crop_recommendation.get_options()
    if not options.get("ready"):
        pytest.skip("the crop dataset has not been built yet")

    state = options["states"][0]
    result = crop_recommendation.rainfall_for_state(state)

    assert result is not None
    assert result["state"] == state
    assert result["rows"] > 0
    assert result["min_mm"] <= result["mean_mm"] <= result["max_mm"]


def test_rainfall_helper_returns_nothing_for_an_unknown_state():
    from modules import crop_recommendation

    assert crop_recommendation.rainfall_for_state("Not A Real State") is None
    assert crop_recommendation.rainfall_for_state("") is None


def test_explanations_report_typical_values_and_impact():
    """
    "Why this crop" must name which inputs mattered, how much, and what a
    typical value looks like - not just a vague list of points.
    """
    from modules import crop_recommendation

    if not crop_recommendation.is_ready():
        pytest.skip("the crop model has not been trained yet")

    result = crop_recommendation.recommend(_valid_crop_form())
    assert result["ok"] is True

    explain = result["explanations"]
    assert explain["method"]
    assert explain["items"], "a prediction should have at least one factor"

    for item in explain["items"]:
        assert item["label"]
        assert item["value"]
        assert item["reference"]
        assert isinstance(item["supports"], bool)
        assert item["impact_abs"] >= 0.5
        assert 0 < item["bar_pct"] <= 100

    assert explain["items"][0]["bar_pct"] == 100.0


def test_crop_page_shows_the_why_this_crop_bars(logged_in):
    from modules import crop_recommendation

    if not crop_recommendation.get_options().get("ready"):
        pytest.skip("the crop model has not been trained yet")

    response = logged_in.post("/crop-recommendation", data=_valid_crop_form())
    body = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Why this crop" in body
    assert "typical value is" in body
    assert "bar-supports" in body or "bar-against" in body


def test_annual_rainfall_totals_group_by_year():
    """The archive's daily rainfall must be added up per calendar year."""
    from modules import weather

    dates = ["2019-06-01", "2019-06-02", "2020-06-01"]
    amounts = [10.0, 5.0, 20.0]

    totals = weather._annual_totals(dates, amounts)

    assert totals == {"2019": 15.0, "2020": 20.0}


def test_annual_rainfall_needs_real_coordinates():
    """With no usable coordinates the helper must give up, not invent a number."""
    from modules import weather

    assert weather.annual_rainfall_mm(None, None) is None
    assert weather.annual_rainfall_mm("not-a-number", "1.0") is None


def test_weather_page_shows_average_annual_rainfall(logged_in, monkeypatch):
    """The Weather page must display the average annual rainfall in mm."""
    from modules import weather

    def fake_get_weather(city):
        return {
            "ok": True,
            "from_cache": False,
            "city": "Pune",
            "country": "IN",
            "temperature_c": 28.0,
            "feels_like_c": 30.0,
            "humidity_pct": 55,
            "pressure_hpa": 1008,
            "condition": "Clear",
            "description": "clear sky",
            "wind_speed_ms": 3.0,
            "rainfall_mm": None,
            "observed_at": "2026-12-05 06:00 UTC",
            "fetched_at_utc": "2026-12-05 06:01:00 UTC",
            "annual_rainfall_mm": 1234.0,
        }

    monkeypatch.setattr(weather, "get_weather", fake_get_weather)

    body = logged_in.get("/weather?city=Pune").get_data(as_text=True)
    assert "Annual rainfall" in body
    assert "1234.0" in body


def test_weather_page_has_a_refresh_button(logged_in):
    """The dashboard needs a way to ask for a fresh reading."""
    body = logged_in.get("/weather?city=Pune").get_data(as_text=True)
    assert "Refresh" in body


def test_weather_api_labels_a_saved_reading_as_cached(logged_in, monkeypatch):
    """
    When the live call fails we still hand back the last saved reading, but it
    must be marked as cached so nobody mistakes it for current weather.
    """
    from modules import weather

    def fake_get_weather(city):
        return {
            "ok": False,
            "error": "The weather service did not reply in time.",
            "cache": {
                "city": city.title(),
                "temperature_c": 19.5,
                "humidity_pct": 64,
                "fetched_at_utc": "2026-10-20 06:00:00 UTC",
            },
        }

    monkeypatch.setattr(weather, "get_weather", fake_get_weather)

    data = logged_in.get("/api/weather?city=Pune&state=Punjab").get_json()
    assert data["ok"] is True
    assert data["source"] == "cache"
    assert data["temperature_c"] == 19.5
    assert data["humidity_pct"] == 64
    assert data["fetched_at_utc"] == "2026-10-20 06:00:00 UTC"


def test_crop_form_still_has_every_box_the_model_needs(logged_in):
    """The weather panel must not have disturbed the existing crop form."""
    body = logged_in.get("/crop-recommendation").get_data(as_text=True)
    for field in [
        "N", "P", "K", "Temperature_C", "Humidity_%", "pH",
        "Rainfall_mm", "Elevation_m", "State", "Soil_Type",
    ]:
        assert f'name="{field}"' in body, f"the crop form lost the '{field}' box"


@pytest.fixture()
def demo_files(tmp_path, monkeypatch):
    import config
    from modules import database

    monkeypatch.setattr(config, "firebase_web_configured", lambda: False)
    monkeypatch.setattr(database, "DB_FILE", tmp_path / "demo.db")
    return tmp_path


def _signup(client, email="ravi@example.com", password="secret123", name="Ravi"):
    return client.post(
        "/signup",
        data={"fullName": name, "email": email, "password": password, "next": "/dashboard"},
    )


def test_demo_signup_opens_the_dashboard(client, demo_files):
    response = _signup(client)
    assert response.status_code == 302
    assert "/dashboard" in response.headers["Location"]

    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert b"Ravi" in dashboard.data


def test_demo_signup_rejects_a_short_password(client, demo_files):
    response = _signup(client, password="123")
    assert response.status_code == 200
    assert b"at least 6 characters" in response.data


def test_demo_signup_rejects_a_bad_email(client, demo_files):
    response = _signup(client, email="not-an-email")
    assert response.status_code == 200
    assert b"does not look right" in response.data


def test_demo_signup_rejects_a_second_account_with_the_same_email(client, demo_files):
    _signup(client)
    client.get("/logout")
    response = _signup(client)
    assert response.status_code == 200
    assert b"already registered" in response.data


def test_demo_passwords_are_stored_only_as_hashes(client, demo_files):
    """The accounts table must never contain the password people typed."""
    from modules import database

    _signup(client, password="secret123")
    with database.connect() as connection:
        rows = connection.execute("SELECT password_hash FROM accounts").fetchall()
    assert rows, "the account was not written to the database"
    stored = " ".join(row["password_hash"] for row in rows)
    assert "secret123" not in stored
    assert ":" in stored


def test_demo_login_needs_the_right_password(client, demo_files):
    _signup(client)
    client.get("/logout")

    wrong = client.post("/login", data={"email": "ravi@example.com", "password": "wrong-one"})
    assert wrong.status_code == 200
    assert b"do not match" in wrong.data

    right = client.post("/login", data={"email": "ravi@example.com", "password": "secret123"})
    assert right.status_code == 302
    assert "/dashboard" in right.headers["Location"]


def test_history_opens_after_a_demo_login(client, demo_files):
    _signup(client)
    response = client.get("/history")
    assert response.status_code == 200
    assert b"Your history" in response.data


def test_a_crop_result_is_saved_to_history_while_logged_in(client, demo_files):
    from modules import crop_recommendation

    if not crop_recommendation.get_options().get("ready"):
        pytest.skip("the crop model has not been trained yet")

    _signup(client)
    client.post("/crop-recommendation", data=_valid_crop_form())

    body = client.get("/history").get_data(as_text=True)
    assert "Crop" in body
    assert "Confidence" in body


def test_login_keeps_the_redirect_inside_this_website(client, demo_files):
    """A "next" pointing at another site must be ignored, not followed."""
    _signup(client)
    client.get("/logout")

    response = client.post(
        "/login",
        data={
            "email": "ravi@example.com",
            "password": "secret123",
            "next": "https://bad.example/steal",
        },
    )
    assert response.status_code == 302
    assert "bad.example" not in response.headers["Location"]
    assert "/dashboard" in response.headers["Location"]


@pytest.fixture()
def demo_pages(tmp_path, monkeypatch):
    """Pretend Firebase IS configured, so /signup and /login show the cloud form."""
    import config
    from modules import database

    monkeypatch.setattr(config, "firebase_web_configured", lambda: True)
    monkeypatch.setattr(database, "DB_FILE", tmp_path / "pages.db")
    return tmp_path


def test_the_demo_signup_page_shows_the_local_form(client, demo_pages):
    body = client.get("/demo-signup").get_data(as_text=True)
    assert 'id="fullName"' in body
    assert 'action="/demo-signup"' in body


def test_the_demo_login_page_shows_the_local_form(client, demo_pages):
    body = client.get("/demo-login").get_data(as_text=True)
    assert 'id="password"' in body
    assert 'action="/demo-login"' in body


def test_a_demo_account_can_be_made_even_when_firebase_is_configured(client, demo_pages):
    response = client.post(
        "/demo-signup",
        data={
            "fullName": "Demo Farmer",
            "email": "demo@example.com",
            "password": "secret123",
            "next": "/dashboard",
        },
    )
    assert response.status_code == 302
    assert "/dashboard" in response.headers["Location"]
    assert client.get("/dashboard").status_code == 200


def test_the_normal_signup_page_still_uses_firebase_when_it_is_configured(client, demo_pages):
    body = client.get("/signup").get_data(as_text=True)
    assert 'id="confirmPassword"' in body


def _firebase_ready() -> bool:
    import config

    return config.firebase_web_configured()


def _logged_in_user() -> dict:
    """The session shape /api/session writes after a verified Firebase login."""
    return {
        "uid": "firebase-test-uid",
        "email": "farmer@example.com",
        "name": "Test Farmer",
        "email_verified": True,
        "mode": "firebase",
    }


def test_signup_page_asks_for_name_email_and_both_passwords(client):
    if not _firebase_ready():
        pytest.skip("Firebase is not configured, so the demo form is shown")

    body = client.get("/signup").get_data(as_text=True)
    for field in ["fullName", "email", "password", "confirmPassword"]:
        assert f'id="{field}"' in body, f"the sign-up form has no '{field}' field"


def test_login_page_offers_forgot_password(client):
    if not _firebase_ready():
        pytest.skip("Firebase is not configured, so the demo form is shown")

    body = client.get("/login").get_data(as_text=True)
    assert 'id="forgotBtn"' in body
    assert "Forgot password" in body


def test_the_firebase_pages_load_the_sdk_and_the_public_config(client):
    """The browser needs the SDK and the (public) web config to sign in."""
    if not _firebase_ready():
        pytest.skip("Firebase is not configured, so there is no SDK to load")

    body = client.get("/login").get_data(as_text=True)
    assert "window.FIREBASE_CONFIG" in body
    assert "firebase-app-compat.js" in body
    assert "firebase-auth-compat.js" in body
    assert "firebase-client.js" in body
    assert "auth.js" in body


def test_the_private_key_never_appears_on_the_login_page(client):
    """
    Only the PUBLIC web config goes to the browser. The service account key
    (the one real secret in Firebase) must never leave the server.
    """
    body = client.get("/login").get_data(as_text=True)
    assert "private_key" not in body
    assert "BEGIN PRIVATE KEY" not in body


def test_logging_in_users_are_sent_straight_to_the_dashboard(client):
    if not _firebase_ready():
        pytest.skip("Firebase is not configured, so there is no session to reuse")

    with client.session_transaction() as flask_session:
        flask_session["user"] = _logged_in_user()

    for path in ["/login", "/signup"]:
        response = client.get(path)
        assert response.status_code == 302, f"{path} should not ask again"
        assert "/dashboard" in response.headers["Location"]


def test_the_server_can_check_a_firebase_token():
    """With the web config in place the server must be able to verify tokens."""
    from modules import firebase_auth

    assert firebase_auth.verifier_mode() in ("admin", "public-keys")
    assert firebase_auth.can_verify() is True


def test_a_made_up_token_is_refused_by_the_verifier():
    """Garbage must never come back as a valid login."""
    from modules import firebase_auth

    assert firebase_auth.verify_token("not-a-real-jwt") is None
    assert firebase_auth.verify_token("") is None


def test_the_verifier_refuses_a_token_signed_for_another_project():
    """
    A token with a correct-looking shape but the wrong audience must fail.
    It is unsigned too, so it can never pass the signature check either.
    """
    import jwt

    from modules import firebase_auth

    token = jwt.encode(
        {
            "iss": "https://securetoken.google.com/someone-elses-project",
            "aud": "someone-elses-project",
            "sub": "abc123",
            "iat": 1700000000,
            "exp": 4102444800,
        },
        "not-the-real-signing-key",
        algorithm="HS256",
    )
    assert firebase_auth.verify_token(token) is None


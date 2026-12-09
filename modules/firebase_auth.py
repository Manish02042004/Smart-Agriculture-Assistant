"""
firebase_auth.py - verify logins on the SERVER side.

How the login flow works:

  1. The user types an email and password on the login page.
  2. The Firebase JavaScript SDK signs them in inside the browser and hands
     back a short-lived "ID token".
  3. The browser posts that token to /api/session.
  4. THIS file checks the token. Only if the token is genuine does the server
     create a login session.

Step 4 is the important one. Without it anyone could type any user id into
the browser and be treated as logged in. The browser is never trusted on its
own, and passwords never reach our server at all.

There are two ways to check the token, and the code uses whichever is set up:

  "admin"        the Firebase Admin SDK, which needs the service account key
                 file (serviceAccountKey.json). This is the fullest option,
                 because the same key also lets us store data in Firestore.

  "public-keys"  the token is checked against Google's published public
                 certificates. This needs no extra file - only your Firebase
                 project id - so logins work as soon as the web config is in
                 place. Google signs every ID token with a private key and
                 publishes the matching public keys; a forged token cannot
                 pass this check.

Both paths verify the signature, the expiry time and the audience, so a made
up token is rejected either way.
"""

from pathlib import Path

import config

ROOT = Path(__file__).resolve().parent.parent

GOOGLE_JWKS_URL = (
    "https://www.googleapis.com/service_accounts/v1/jwk/"
    "securetoken@system.gserviceaccount.com"
)

_state = {"initialised": False, "failed": False, "app": None}

_jwk_client = None


def _service_account_path() -> Path:
    """Locate serviceAccountKey.json (absolute path or relative to the project)."""
    path = Path(config.FIREBASE_SERVICE_ACCOUNT)
    if not path.is_absolute():
        path = ROOT / path
    return path


def is_ready() -> bool:
    """True when the Firebase Admin SDK can be used (service account key present)."""
    return _service_account_path().is_file()


def verifier_mode() -> str | None:
    """
    How logins are checked on the server: "admin", "public-keys", or None when
    Firebase is not configured at all and nobody can log in.
    """
    if is_ready():
        return "admin"
    if config.firebase_project_id():
        return "public-keys"
    return None


def can_verify() -> bool:
    """True when the server is able to check a Firebase ID token."""
    return verifier_mode() is not None


def _initialise():
    """
    Start the Firebase Admin SDK once per process.

    Returns the app object, or None when the SDK is not usable. Failures are
    remembered so we do not retry (and re-print the error) on every request.
    """
    if _state["initialised"]:
        return _state["app"]
    if _state["failed"]:
        return None

    key_path = _service_account_path()
    if not key_path.is_file():
        _state["failed"] = True
        return None

    try:
        import firebase_admin
        from firebase_admin import credentials

        if not firebase_admin._apps:
            cred = credentials.Certificate(str(key_path))
            _state["app"] = firebase_admin.initialize_app(cred)
        else:
            _state["app"] = firebase_admin.get_app()

        _state["initialised"] = True
        return _state["app"]
    except Exception as error:
        print(f"[firebase_auth] Could not start Firebase Admin SDK: {error}")
        _state["failed"] = True
        return None


def _verify_with_admin(id_token: str) -> dict | None:
    """Check the token with the Admin SDK, which needs the service account key."""
    app = _initialise()
    if app is None:
        return None

    try:
        from firebase_admin import auth

        claims = auth.verify_id_token(id_token, app=app, check_revoked=False)
        if not claims.get("uid"):
            return None
        return claims
    except Exception as error:
        print(f"[firebase_auth] Token rejected: {error.__class__.__name__}: {error}")
        return None


def _certificate_client():
    """One key client for the whole process, so it caches the keys."""
    global _jwk_client
    if _jwk_client is None:
        from jwt import PyJWKClient

        _jwk_client = PyJWKClient(GOOGLE_JWKS_URL, cache_keys=True)
    return _jwk_client


def _verify_with_public_keys(id_token: str) -> dict | None:
    """
    Check the token against Google's published public keys.

    PyJWT looks up the key matching the "kid" written in the token's header and
    verifies the RS256 signature with it. On top of the signature we ask it to
    check:

        exp  - the token has not expired
        aud  - the token was made for OUR Firebase project
        iss  - it came from Google's secure-token service
        sub  - it names a real user

    If any of those fail, PyJWT raises and we return None, which means
    "do not log this person in".
    """
    project_id = config.firebase_project_id()
    if not project_id:
        return None

    try:
        import jwt

        signing_key = _certificate_client().get_signing_key_from_jwt(id_token)
        claims = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=project_id,
            issuer=f"https://securetoken.google.com/{project_id}",
            options={"require": ["exp", "iat", "aud", "iss", "sub"]},
        )
        if not claims.get("sub"):
            return None

        claims["uid"] = claims["sub"]
        return claims
    except Exception as error:
        print(
            "[firebase_auth] Token rejected (public keys): "
            f"{error.__class__.__name__}: {error}"
        )
        return None


def verify_token(id_token: str) -> dict | None:
    """
    Check a Firebase ID token and return its claims, or None if it is not valid.

    "Returning None" covers every bad case on purpose: expired token, made-up
    token, token for a deleted user, or the verifier simply not being set up.
    In all of them the answer is the same - do not log this person in.
    """
    if not id_token:
        return None

    mode = verifier_mode()
    if mode == "admin":
        return _verify_with_admin(id_token)
    if mode == "public-keys":
        return _verify_with_public_keys(id_token)
    return None


def setup_message() -> str:
    """
    A plain-language explanation of what is still missing, shown on the
    login and sign-up pages so the user is never left guessing.
    """
    if not config.firebase_web_configured():
        return (
            "Login is not available yet. Still missing: the Firebase web config "
            "(FIREBASE_API_KEY, FIREBASE_AUTH_DOMAIN, FIREBASE_PROJECT_ID, "
            "FIREBASE_APP_ID) in your .env or .env.local file."
        )
    if not is_ready():
        return (
            "Logins are checked against Google's public certificates, so they "
            "work now. The service account key file is still optional."
        )
    return "Firebase is configured."

# Smart Agriculture Assistant

A small web application that helps an Indian farmer with six everyday jobs:

1. **Crop Recommendation** – which crop suits my soil, weather and season?
2. **Plant Disease Detection** – what is wrong with this leaf in my photo?
3. **Weather** – what is the weather in my district right now?
4. **Crop Profitability** – will this crop actually make a profit?
5. **Market Prices** – what price did this crop fetch at the mandi?
6. **History** – what did I already ask the website?

There are also **Sign Up**, **Login**, **Dashboard** and **About Project** pages.

This was built as a **B.Tech CSE college project**. The code is deliberately
simple: every file can be read from top to bottom and explained in a viva.
There is no JavaScript framework, no Docker, and no cloud deployment
requirement.

---

## 1. What you need before starting

| Item | Why |
| --- | --- |
| **Python 3.13 or 3.14** | The whole project runs on Python 3 |
| The dataset files (already in this folder) | Used to prepare the training data |
| The plant disease image folder | Only needed if you want to re-train the disease model |
| *(optional)* An OpenWeatherMap API key | Only needed for live weather |
| *(optional)* A Firebase project | Only needed to keep accounts and history in the cloud |

**Everything is optional except Python.** If you skip Firebase the site still
runs: sign up and log in then work as a **demo login** kept on this computer
(see section 4), so you can still show the Dashboard and the History page. Same
for weather.

---

## 2. Install and run

Open a terminal in the project folder.

```powershell
# 1. create a virtual environment (keeps packages away from your system Python)
python -m venv .venv

# 2. activate it
.\.venv\Scripts\Activate.ps1

# 3. install everything
pip install -r requirements.txt

# 4. create your own settings file
Copy-Item .env.example .env

# 5. start the website
python app.py
```

Now open <http://127.0.0.1:5000> in a browser.

At start-up the terminal prints which optional parts are configured:

```
Smart Agriculture Assistant starting ...
  firebase_admin   NOT configured
  firebase_web     NOT configured
  weather          NOT configured
```

`NOT configured` is fine. The About page shows the same table so you can
always check what is switched on.

### A note about the computer this was built on

TensorFlow has no installable version for Python 3.14, so the plant disease
model uses **PyTorch** instead. `pip install -r requirements.txt` handles that
automatically. Nothing else in the project depends on this choice.

The first time you train the disease model, `torchvision` downloads the
pre-trained ImageNet weights (about 14 MB). The training script stores them in
`.torch-cache/` inside this folder on purpose, because if it used the default
location on the `C:` drive a nearly-full disk would make the download fail.

---

## 3. Optional setup A – weather (5 minutes)

1. Make a free account at <https://home.openweathermap.org>.
2. Copy the API key from <https://home.openweathermap.org/api_keys>.
3. Put it in `.env`:

   ```
   OPENWEATHER_API_KEY=your_key_here
   ```
4. Restart `python app.py`.

Without a key the Weather page shows a message explaining that no key is set.
It never shows a made-up temperature.

**Offline behaviour:** every successful reading is also saved to
`data/weather_cache.json`. If the internet is down the page shows that saved
reading **with the time it was originally recorded** and says clearly that it
is a cached value, so you never mistake an old reading for today's weather.

---

## 4. Accounts and history

### The whole site is behind the login

Nothing but the informational pages opens without an account. A visitor is
always sent to the login page first, and only after signing in can they open
the home page, the crop recommendation, the disease detection, the weather, the
market prices or the profitability page. `login_required` in `app.py` is the
single decorator that does this.

Only these stay open, because a visitor could never log in otherwise:

| Open to everyone | Why |
| --- | --- |
| `/login`, `/signup` | the normal login and sign-up pages |
| `/demo-login`, `/demo-signup` | the demo login and sign-up pages (below) |
| `/logout`, `/api/session` | logging out, and the call Firebase makes right after a sign-in |

### Demo login (always available, no setup)

`/demo-signup` and `/demo-login` **always** show a small local form kept in the
project, even after Firebase is configured. That means there is always a way in
during a demonstration, on a laptop with no internet, or while the Firebase
project is still being set up. On the normal pages a link at the bottom points
to these demo pages, and back again.

| File | What it holds |
| --- | --- |
| `data/agriculture.db` | the website's own SQLite database: one row per demo account (the password is stored only as a one-way hash), your farm details and your saved crop/disease results |

To try it: open **Demo Sign Up**, create an account, and you are taken to the
Dashboard. Run a crop recommendation or a disease check while logged in and it
will appear on the **History** page. The database file is listed in `.gitignore`
and is never committed.

How the demo password check works (worth saying in a viva): the password is put
through `werkzeug.security.generate_password_hash`, and at log-in time the typed
password is hashed again and the two hashes are compared. The real password is
never written to disk and never kept in the browser session.

This is meant for showing the project on one machine. It is not for the open
internet, it has no email verification and no OTP (that would need a real SMS
provider). Adding Firebase below upgrades the same pages to real cloud accounts
with no changes to the rest of the site.

### Why Firebase (optional upgrade)

Writing your own password system is the classic student-project mistake: you
end up storing passwords, and doing it badly. Firebase Authentication stores
the passwords for us, and `firebase-admin` lets our server check that the login
was genuine before it trusts anybody.

**Passwords never reach our server.** The browser signs in with the Firebase
JavaScript SDK, gets back a short-lived ID token, and posts *that* to
`/api/session`. The server checks the token really came from your project and
only then creates a session. Without that check, anyone could type any user id
into the browser and be treated as logged in.

The server can check the token in **two ways**, and picks one automatically:

- **Public keys** (default) – it downloads Google's public certificates and
  verifies the signature and the project id. This needs *only* the six public
  values in Step 4, so **Firebase login works with no service-account file**.
- **Admin SDK** – used only if `serviceAccountKey.json` is present. It is a
  little stricter, and it is **required if you want Firestore** (Step 5) to
  store the history in the cloud.

### Step 1 – create the Firebase project

1. Go to <https://console.firebase.google.com> and click **Add project**.
2. Give it a name (for example `smart-agriculture-assistant`) and continue.
3. Google Analytics is not needed; you can turn it off.

### Step 2 – turn on Email/Password sign-in

1. In the left menu: **Build > Authentication > Get started**.
2. Open the **Sign-in method** tab.
3. Click **Email/Password**, switch it **on**, and save.

*(Do not enable "Email link (passwordless)". This project does not do OTP, and
it is better to have no such feature than a fake one.)*

### Step 3 – create the database

1. In the left menu: **Build > Firestore Database > Create database**.
2. Choose **Start in production mode** and pick a location near you
   (`asia-south1` for India).
3. Open the **Rules** tab and paste this, then publish:

   ```
   rules_version = '2';
   service cloud.firestore {
     match /databases/{database}/documents {
       // A signed-in user may only read and write their own folder.
       match /users/{userId} {
         allow read, write: if request.auth != null
                            && request.auth.uid == userId;
         match /predictions/{document} {
           allow read, write: if request.auth != null
                              && request.auth.uid == userId;
         }
       }
     }
   }
   ```

### Step 4 – add the web config to `.env` or `.env.local`

1. Click the gear icon > **Project settings** > **General**.
2. Scroll to **Your apps**, click the **`</>`** (Web) icon, and register an app.
3. Firebase shows a `firebaseConfig` object. Copy the six values into `.env`
   (or `.env.local` – both are read, and `.env.local` wins if both exist):

   ```
   FIREBASE_API_KEY=...
   FIREBASE_AUTH_DOMAIN=...
   FIREBASE_PROJECT_ID=...
   FIREBASE_STORAGE_BUCKET=...
   FIREBASE_MESSAGING_SENDER_ID=...
   FIREBASE_APP_ID=...
   ```

   The `VITE_FIREBASE_...` spelling that Firebase shows for web apps also works
   for every one of the six, so you can paste the block exactly as Firebase
   gives it to you.

   These six are **public by design** – they only identify the project. Real
   protection comes from the Firestore rules above.

### Step 5 – add the server key (optional; a real secret if you do)

This step is **only needed for Firestore** (saving the history in the cloud).
Login, sign-up, forgot-password and email verification all work without it.

1. Still in **Project settings**, open the **Service accounts** tab.
2. Click **Generate new private key** and confirm. A `.json` file downloads.
3. Rename it to `serviceAccountKey.json` and put it in this project folder.
4. It is already listed in `.gitignore`, so it will not be committed. **Never
   paste this file's contents into a template, a script or a chat.**

### Step 6 – restart and check

Restart `python app.py`. The start-up list should now show
`firebase_web configured`. Sign up, and the Dashboard and History pages start
working. If you added the service account in Step 5, `firebase_admin` also
shows `configured`.

> If the six web values are missing altogether, the pages fall back to the demo
> login instead – nothing is silently half-working.

### Where the data is kept

Your farm profile, your saved crop/disease results and any demo accounts are
all stored in the website's own SQLite database:

```
data/agriculture.db
    accounts     one row per login account (the password is stored only as a hash)
    profiles     one row per user - the farm details
    predictions  one row per saved crop / disease result
```

The database is created automatically the first time the site runs, and it is
listed in `.gitignore` so it is never committed.

---

## 5. Training the models (only if you want to re-do it)

Both training scripts live in `training/` and are **completely separate from the
website**. The website only loads the finished model file. The 4 GB+ image
folder is never copied into the web app.

### Crop recommendation model

```powershell
python training\prepare_data.py        # builds data/*.csv from the source files
python training\train_crop_model.py
```

- **Algorithm:** `HistGradientBoostingClassifier` inside a scikit-learn
  `Pipeline`.
- The scaler and the one-hot encoder live **inside** the saved pipeline, so
  training and prediction apply exactly the same preprocessing. This is the
  single most common bug in student projects – the model is fine, the
  preprocessing differs by one step, and the accuracy collapses.
- `Location` is deliberately **excluded** as a feature. It looks helpful but it
  leaks the answer, so the model would score well in testing and fail in real
  use.
- Writes `models/crop_model.joblib` and `models/crop_model_metrics.json`
  (cross-validation leaderboard, test accuracy, F1, confusion matrix,
  permutation feature importance).

### Plant disease model

```powershell
python training\train_disease_model.py --dataset "C:\path\to\Crop Diseases"
```

- **Algorithm:** MobileNetV2 transfer learning (PyTorch). The ImageNet
  backbone is frozen first, then the last few blocks are fine-tuned.
- Useful extra flags: `--epochs`, `--fine-tune-epochs`, `--batch-size`,
  `--max-per-class` (a small number makes a quick smoke test),
  `--workers`.
- The script **checks** the images: it verifies every file opens, drops corrupt
  files and exact duplicates, and reports the counts.
- Duplicates are removed **before** the train/validation/test split, otherwise
  the same photo could sit in both training and testing and the accuracy number
  would be a lie.
- Classes with fewer than 3 images cannot be split three ways, so they are kept
  in training and listed in a warning.
- Class folder names are sorted; that sorted order **is** the model's output
  index and is written to `models/disease_labels.json`.
- Writes `models/disease_mobilenetv2.pt`, `models/disease_labels.json`,
  `models/disease_metrics.json` and `reports/disease_report.md`.

**The image preprocessing used by the website must match the training script
exactly** – `Resize(256)` → `CenterCrop(224)` → `ToTensor` → `Normalize` with
the ImageNet mean and standard deviation. Both files say so in a comment,
because changing one without the other silently ruins predictions.

---

## 6. Project structure

```
app.py                     every page/route of the website
config.py                  reads .env / .env.local, exposes paths and config_status()
requirements.txt           all Python packages
.env.example               settings template - copy to .env (or .env.local)

modules/                   one file per feature, no Flask in here
  crop_recommendation.py     validates the form, calls the model, explains it
  disease_detection.py       loads the PyTorch model, predicts, flags uncertainty
  weather.py                 OpenWeatherMap client + offline cache
  profitability.py           cost / revenue / profit arithmetic
  market_prices.py           reads the mandi price CSV, writes price_sync_log.csv
  firebase_auth.py           server-side ID-token verification
  demo_auth.py               local demo sign up / log in (used when Firebase is absent)
  storage.py                 farm profile and saved predictions (Firestore, or a local file)

templates/                 13 Jinja2 pages (base.html holds the nav bar)
static/
  css/style.css              white background, green accents, one file
  js/firebase-client.js     starts Firebase once and shares it with every page
  js/auth.js                Firebase sign-up / login / logout / password reset
  js/main.js                small form helpers
  service-worker.js         offline cache for public pages
  manifest.webmanifest      makes the site installable
  img/favicon.svg

training/                  run by hand, never imported by the website
  prepare_data.py
  train_crop_model.py
  train_disease_model.py

data/                      generated CSVs + weather cache
data/raw/                  the original (raw) datasets read by training/
models/                    the trained model files
reports/                   the evaluation reports
uploads/                   leaf photos uploaded by users
tests/                     pytest suite
```

---

## 7. Running the tests

```powershell
python -m pytest tests -v
```

The suite covers: the login pages and the informational pages open to anyone,
**every feature page asks a guest to log in**, unknown URLs give 404, every link
on the home page works, the menu reaches every feature, impossible form values
are rejected with a readable message, missing required fields are reported,
saving a profile without logging in is blocked, and the login API refuses a
missing or fake token. The demo login is covered too: creating an account,
refusing a short password / bad email / duplicate email, refusing a wrong
password, storing passwords only as hashes, and opening the Dashboard and
History after logging in. The demo pages are covered as well: `/demo-signup`
and `/demo-login` still show the local form **after** Firebase is configured,
and a demo account made there can open the Dashboard.

Some tests **skip** instead of failing when an optional part is not set up –
for example the "model not trained yet" test skips once a model file exists.
That is on purpose: a test should not fail just because you have not bought an
API key.

---

## 8. Honest limitations

These are real and worth stating in your report. They are also the questions
an examiner is most likely to ask.

1. **The disease model only knows the classes it was trained on.** If you
   upload a photo of a tomato leaf and the model was trained without tomato
   data, it still has to choose one of its known classes. It will sound
   confident and be wrong. When the top confidence is below the threshold the
   page says the answer is **not reliable** instead of hiding the problem.
2. **A leaf photo is not a diagnosis.** Lighting, blur, background leaves and
   the angle all change the result. One photo from one plant is not the whole
   field.
3. **No pesticide names or doses are given anywhere.** Dosages depend on the
   crop stage, the local rules and the exact strain. That advice has to come
   from an agriculture officer or the product label. The site only gives
   general symptoms, prevention and management.
4. **Market prices are historical, not live.** They come from the downloaded
   AGMARKNET / data.gov.in arrivals file, and the page shows the sync date. The
   project never invents today's price. Live mandi prices need a paid API or a
   government data feed.
5. **Cultivation costs are either government data or the user's own numbers.**
   Verified cost data exists for very few crops, so most crops show a form
   where the farmer enters their own costs, and the result is clearly labelled
   **"User-input estimate"** rather than being passed off as official.
6. **The crop model is a guide, not an order.** It is trained on a dataset of
   soil and climate readings. Your actual field, your water supply and the
   market you sell into can easily matter more than the model.
7. **Offline mode is read-only and limited.** Cached public pages and saved
   prices/weather will open. Live weather and live prices genuinely do not work
   offline, and the Offline page says so. The **demo** pages (`/demo-login`,
   `/demo-signup`) work with no internet at all, because everything they need is
   on this computer; the Firebase cloud login does not.
8. **The demo login is for one machine.** It keeps accounts in a local JSON
   file, so it is perfect for a demonstration but not for the open internet.
   Firebase is a proper upgrade: the code for it is complete, it just needs your
   own project keys.
9. **Accuracy numbers on the pages are read from the metrics files** written by
   the training scripts. If you never ran training, the page says the model was
   not trained. Nothing is typed in by hand.

---

## 9. Putting it on the internet (optional)

The project runs fine on `http://127.0.0.1:5000` for a demonstration, which is
usually enough for a college submission. If you do want it online:

1. **Do not commit `.env` or `serviceAccountKey.json`.** Both are in
   `.gitignore` – check with `git status` before your first push.
2. Set `FLASK_DEBUG=0` in the hosting environment.
3. Set a **new, random** `SECRET_KEY` – never reuse the development one.
4. Add your live domain to **Firebase Console > Authentication > Settings >
   Authorised domains**, or sign-in will be rejected.
5. Run it behind a real WSGI server (waitress on Windows, gunicorn on Linux)
   instead of `python app.py`, which is a development server only.
6. PythonAnywhere, Render and Railway all have free tiers that can host a small
   Flask app. Whichever you use, remember the model files must be uploaded too.

The site uses `Pillow`, `scikit-learn` and `PyTorch`, so pick a host with
enough disk space and RAM – this is a heavier app than a plain Flask demo.

---

## 10. Credits and data sources

- **Crop recommendation data:** the supplied
  `data/raw/Crop recommendation dataset/expanded_agriculture_dataset_20_locations_per_state (3).xlsx`
  (soil nutrients, temperature, humidity, rainfall, elevation, state, soil type
  and season).
- **Mandi prices:** the supplied `data/raw/Mandi price dataset.csv` (AGMARKNET /
  data.gov.in APMC daily arrivals). Every import is recorded in
  `data/price_sync_log.csv` so the page can show where a number came from.
- **Crop economics:** the supplied `data/raw/Crop economics.csv`.
- **Plant disease images:** the supplied dataset of 17 class folders across
  corn, potato, rice, sugarcane and wheat.
- **Weather:** OpenWeatherMap.
- **Authentication and storage:** Firebase Authentication and Cloud Firestore.
- **Libraries:** Flask, Jinja2, pandas, NumPy, scikit-learn, PyTorch,
  torchvision, Pillow, Matplotlib, requests.

"""
modules/ - the logic behind every page of the website.

Each file in this folder does one job:

    crop_recommendation.py   suggests a crop from soil and climate values
    disease_detection.py     looks at a leaf photo and names the disease
    weather.py               reads current weather from an online API
    market_prices.py         live mandi prices (data.gov.in) + bundled dataset
    profitability.py         cost / revenue / profit calculator
    firebase_auth.py         verifies Firebase login tokens (server side)
    storage.py               saves and reads a user's own data (Firestore)

The pages in app.py stay short because all the real work happens here.
"""

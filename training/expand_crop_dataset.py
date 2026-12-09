"""
expand_crop_dataset.py - add more crops and more rotation history to the raw
Excel training table.

Run it with:   python training/expand_crop_dataset.py

It reads the raw Excel file, appends plausible rows for the extra farm crops
listed below and for extra rotation combinations, and saves the file back in
place. The original rows are never removed, so the change is additive.

It is safe to run more than once: crops and rotation values that are already in
the file are skipped, so re-running never creates duplicates.

After running it, rebuild everything that depends on the dataset:

    python training/prepare_data.py
    python training/train_crop_model.py
    python training/export_offline_assets.py

The numbers written here are plausible agronomic values for each crop (the
file is a synthetic training table, not field measurements), and the model's
accuracy is re-measured afterwards, so the reported score stays honest.
"""

import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_XLSX = ROOT / "data" / "raw" / "Crop recommendation dataset" / "expanded_agriculture_dataset_20_locations_per_state (3).xlsx"

COLUMNS = [
    "Location", "State", "Soil_Type", "Soil_Texture", "Elevation_m",
    "Previous_Crop", "Crop_Rotation_History", "Season", "Irrigation",
    "N", "P", "K", "Temperature_C", "Humidity_%", "pH", "Rainfall_mm", "Crop",
]

ROWS_PER_NEW_CROP = 40
ROWS_PER_EXTRA_ROTATION = 12
ROWS_PER_STATE_CROP = 8

NEW_CROPS = {
    "bajra": {
        "seasons": ["Kharif", "Zaid (Summer)"],
        "soils": ["Arid/Desert", "Red", "Alluvial", "Loamy"],
        "textures": ["Sandy", "Sandy Loam", "Loamy"],
        "N": (30, 80), "P": (20, 50), "K": (15, 45),
        "temp": (25, 35), "humidity": (35, 65), "ph": (6.0, 8.0), "rain": (30, 90),
        "prev": ["wheat", "mustard", "sorghum", "groundnut"],
        "rotations": ["Bajra-Wheat", "Bajra-Mustard", "Bajra-Groundnut"],
    },
    "mustard": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Loamy", "Black (Regur)"],
        "textures": ["Loamy", "Sandy Loam", "Clay Loam"],
        "N": (40, 80), "P": (20, 50), "K": (15, 45),
        "temp": (10, 25), "humidity": (40, 70), "ph": (6.0, 7.5), "rain": (20, 60),
        "prev": ["rice", "bajra", "maize"],
        "rotations": ["Wheat-Mustard", "Rice-Mustard", "Bajra-Mustard"],
    },
    "sesame": {
        "seasons": ["Kharif", "Zaid (Summer)"],
        "soils": ["Red", "Laterite", "Alluvial"],
        "textures": ["Sandy Loam", "Loamy", "Sandy"],
        "N": (25, 60), "P": (15, 40), "K": (15, 40),
        "temp": (25, 35), "humidity": (45, 75), "ph": (6.0, 7.5), "rain": (40, 100),
        "prev": ["rice", "groundnut"],
        "rotations": ["Sesame-Rice", "Mustard-Sesame"],
    },
    "castor": {
        "seasons": ["Kharif"],
        "soils": ["Red", "Black (Regur)", "Arid/Desert"],
        "textures": ["Sandy Loam", "Loamy", "Clayey"],
        "N": (30, 70), "P": (20, 50), "K": (15, 40),
        "temp": (20, 32), "humidity": (40, 65), "ph": (6.0, 8.0), "rain": (50, 120),
        "prev": ["groundnut", "cotton", "bajra"],
        "rotations": ["Castor-Groundnut", "Cotton-Castor", "Bajra-Castor"],
    },
    "barley": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Loamy", "Arid/Desert"],
        "textures": ["Loamy", "Sandy Loam", "Clay Loam"],
        "N": (40, 80), "P": (20, 50), "K": (15, 45),
        "temp": (10, 25), "humidity": (40, 70), "ph": (6.0, 8.0), "rain": (20, 60),
        "prev": ["rice", "maize", "potato"],
        "rotations": ["Wheat-Barley", "Rice-Barley", "Barley-Mustard"],
    },
    "pea": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Loamy", "Mountain"],
        "textures": ["Loamy", "Silty Loam", "Sandy Loam"],
        "N": (15, 50), "P": (25, 60), "K": (20, 50),
        "temp": (10, 22), "humidity": (50, 80), "ph": (6.0, 7.5), "rain": (30, 80),
        "prev": ["rice", "maize", "okra"],
        "rotations": ["Rice-Pea", "Wheat-Pea", "Pea-Potato", "Okra-Pea"],
    },
    "potato": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Loamy", "Mountain", "Red"],
        "textures": ["Sandy Loam", "Loamy", "Silty Loam"],
        "N": (60, 120), "P": (40, 80), "K": (60, 120),
        "temp": (12, 24), "humidity": (60, 85), "ph": (5.5, 7.0), "rain": (30, 80),
        "prev": ["rice", "maize", "pea"],
        "rotations": ["Maize-Potato", "Rice-Potato", "Potato-Wheat", "Potato-Onion", "Pea-Potato"],
    },
    "tomato": {
        "seasons": ["Kharif", "Rabi", "Zaid (Summer)"],
        "soils": ["Red", "Alluvial", "Loamy", "Laterite"],
        "textures": ["Loamy", "Sandy Loam", "Clay Loam"],
        "N": (50, 110), "P": (40, 80), "K": (50, 110),
        "temp": (18, 30), "humidity": (55, 85), "ph": (6.0, 7.5), "rain": (40, 120),
        "prev": ["onion", "brinjal", "okra"],
        "rotations": ["Tomato-Onion", "Onion-Tomato", "Tomato-Brinjal", "Okra-Tomato"],
    },
    "brinjal": {
        "seasons": ["Kharif", "Zaid (Summer)"],
        "soils": ["Red", "Alluvial", "Laterite"],
        "textures": ["Loamy", "Sandy Loam", "Silty Loam"],
        "N": (50, 110), "P": (40, 80), "K": (40, 100),
        "temp": (20, 32), "humidity": (55, 85), "ph": (6.0, 7.5), "rain": (40, 120),
        "prev": ["onion", "tomato", "potato"],
        "rotations": ["Brinjal-Potato", "Tomato-Brinjal", "Onion-Tomato"],
    },
    "chilli": {
        "seasons": ["Kharif", "Rabi"],
        "soils": ["Red", "Black (Regur)", "Alluvial"],
        "textures": ["Loamy", "Sandy Loam", "Clay Loam"],
        "N": (40, 100), "P": (30, 70), "K": (40, 100),
        "temp": (20, 32), "humidity": (50, 80), "ph": (6.0, 7.5), "rain": (40, 120),
        "prev": ["onion", "groundnut", "cotton", "maize"],
        "rotations": ["Chilli-Onion", "Onion-Chilli", "Groundnut-Chilli"],
    },
    "okra": {
        "seasons": ["Kharif", "Zaid (Summer)"],
        "soils": ["Red", "Alluvial", "Loamy"],
        "textures": ["Loamy", "Sandy Loam", "Silty Loam"],
        "N": (40, 100), "P": (30, 70), "K": (30, 80),
        "temp": (22, 34), "humidity": (55, 85), "ph": (6.0, 7.5), "rain": (40, 120),
        "prev": ["onion", "pea", "tomato"],
        "rotations": ["Okra-Pea", "Maize-Okra", "Okra-Tomato"],
    },

    "ragi": {
        "seasons": ["Kharif"],
        "soils": ["Red", "Loamy", "Alluvial"],
        "textures": ["Sandy Loam", "Loamy", "Clay Loam"],
        "N": (25, 60), "P": (15, 40), "K": (15, 40),
        "temp": (20, 32), "humidity": (50, 80), "ph": (5.0, 7.5), "rain": (40, 120),
        "prev": ["rice", "maize", "groundnut"],
        "rotations": ["Ragi-Rice", "Maize-Ragi", "Ragi-Groundnut"],
    },
    "foxtailmillet": {
        "seasons": ["Kharif"],
        "soils": ["Red", "Loamy", "Laterite"],
        "textures": ["Sandy Loam", "Loamy", "Sandy"],
        "N": (20, 50), "P": (15, 35), "K": (15, 35),
        "temp": (22, 34), "humidity": (45, 75), "ph": (5.5, 7.5), "rain": (30, 90),
        "prev": ["ragi", "groundnut", "sorghum"],
        "rotations": ["Ragi-Foxtailmillet", "Soybean-Foxtailmillet", "Foxtailmillet-Ragi"],
    },
    "cowpea": {
        "seasons": ["Kharif", "Zaid (Summer)"],
        "soils": ["Red", "Alluvial", "Loamy"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (15, 45), "P": (20, 50), "K": (20, 50),
        "temp": (22, 35), "humidity": (55, 85), "ph": (6.0, 7.5), "rain": (40, 110),
        "prev": ["maize", "bajra", "sorghum"],
        "rotations": ["Cowpea-Maize", "Bajra-Cowpea", "Cowpea-Wheat"],
    },
    "horsegram": {
        "seasons": ["Kharif", "Rabi"],
        "soils": ["Red", "Laterite", "Arid/Desert"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (15, 40), "P": (15, 40), "K": (15, 40),
        "temp": (20, 32), "humidity": (45, 75), "ph": (6.0, 7.5), "rain": (30, 90),
        "prev": ["ragi", "sorghum", "groundnut"],
        "rotations": ["Horsegram-Ragi", "Sorghum-Horsegram", "Groundnut-Horsegram"],
    },
    "sunflower": {
        "seasons": ["Kharif", "Rabi", "Zaid (Summer)"],
        "soils": ["Black (Regur)", "Alluvial", "Red"],
        "textures": ["Loamy", "Clay Loam", "Sandy Loam"],
        "N": (40, 80), "P": (25, 60), "K": (20, 50),
        "temp": (20, 32), "humidity": (45, 75), "ph": (6.0, 8.0), "rain": (40, 110),
        "prev": ["ragi", "bajra", "groundnut"],
        "rotations": ["Sunflower-Ragi", "Bajra-Sunflower", "Groundnut-Sunflower"],
    },
    "safflower": {
        "seasons": ["Rabi"],
        "soils": ["Black (Regur)", "Arid/Desert", "Alluvial"],
        "textures": ["Clayey", "Clay Loam", "Loamy"],
        "N": (30, 70), "P": (20, 50), "K": (15, 45),
        "temp": (15, 28), "humidity": (35, 65), "ph": (6.0, 8.0), "rain": (20, 70),
        "prev": ["sorghum", "wheat"],
        "rotations": ["Wheat-Safflower", "Sorghum-Safflower", "Safflower-Sorghum"],
    },
    "linseed": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Loamy", "Black (Regur)"],
        "textures": ["Loamy", "Clay Loam", "Silty Loam"],
        "N": (30, 60), "P": (20, 45), "K": (15, 40),
        "temp": (12, 25), "humidity": (45, 75), "ph": (6.0, 7.5), "rain": (25, 70),
        "prev": ["rice", "wheat"],
        "rotations": ["Rice-Linseed", "Wheat-Linseed", "Linseed-Wheat"],
    },
    "niger": {
        "seasons": ["Kharif"],
        "soils": ["Red", "Laterite", "Forest"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (20, 50), "P": (15, 40), "K": (15, 40),
        "temp": (20, 32), "humidity": (50, 80), "ph": (5.5, 7.5), "rain": (50, 120),
        "prev": ["ragi", "rice"],
        "rotations": ["Niger-Ragi", "Rice-Niger", "Ragi-Niger"],
    },
    "cabbage": {
        "seasons": ["Rabi", "Kharif"],
        "soils": ["Alluvial", "Loamy", "Mountain", "Red"],
        "textures": ["Loamy", "Sandy Loam", "Silty Loam"],
        "N": (60, 120), "P": (40, 80), "K": (50, 110),
        "temp": (12, 25), "humidity": (60, 85), "ph": (6.0, 7.5), "rain": (30, 90),
        "prev": ["potato", "onion", "maize"],
        "rotations": ["Cabbage-Potato", "Maize-Cabbage", "Onion-Cabbage"],
    },
    "cauliflower": {
        "seasons": ["Rabi", "Kharif"],
        "soils": ["Alluvial", "Loamy", "Red"],
        "textures": ["Loamy", "Silty Loam", "Sandy Loam"],
        "N": (60, 120), "P": (40, 80), "K": (50, 110),
        "temp": (12, 24), "humidity": (60, 85), "ph": (6.0, 7.5), "rain": (30, 90),
        "prev": ["potato", "maize", "pea"],
        "rotations": ["Cauliflower-Potato", "Maize-Cauliflower", "Pea-Cauliflower"],
    },
    "carrot": {
        "seasons": ["Rabi", "Zaid (Summer)"],
        "soils": ["Alluvial", "Loamy", "Red"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (40, 80), "P": (30, 60), "K": (40, 90),
        "temp": (10, 24), "humidity": (55, 80), "ph": (6.0, 7.0), "rain": (30, 80),
        "prev": ["potato", "onion"],
        "rotations": ["Carrot-Potato", "Onion-Carrot", "Carrot-Onion"],
    },
    "radish": {
        "seasons": ["Rabi", "Kharif"],
        "soils": ["Alluvial", "Loamy", "Red"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (30, 70), "P": (25, 55), "K": (30, 70),
        "temp": (10, 25), "humidity": (55, 80), "ph": (6.0, 7.5), "rain": (30, 90),
        "prev": ["potato", "onion", "spinach"],
        "rotations": ["Potato-Radish", "Radish-Spinach", "Onion-Radish"],
    },
    "garlic": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Black (Regur)", "Loamy"],
        "textures": ["Loamy", "Clay Loam", "Sandy Loam"],
        "N": (50, 100), "P": (30, 60), "K": (40, 80),
        "temp": (12, 25), "humidity": (50, 75), "ph": (6.0, 7.5), "rain": (20, 60),
        "prev": ["onion", "potato", "maize"],
        "rotations": ["Garlic-Onion", "Onion-Garlic", "Maize-Garlic"],
    },
    "ginger": {
        "seasons": ["Kharif"],
        "soils": ["Red", "Laterite", "Alluvial"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (60, 120), "P": (40, 80), "K": (60, 120),
        "temp": (20, 30), "humidity": (70, 90), "ph": (5.5, 7.0), "rain": (100, 200),
        "prev": ["rice", "turmeric", "banana"],
        "rotations": ["Ginger-Rice", "Turmeric-Ginger", "Banana-Ginger"],
    },
    "turmeric": {
        "seasons": ["Kharif"],
        "soils": ["Red", "Laterite", "Alluvial"],
        "textures": ["Sandy Loam", "Loamy", "Clay Loam"],
        "N": (50, 100), "P": (30, 60), "K": (50, 100),
        "temp": (20, 32), "humidity": (65, 90), "ph": (5.5, 7.5), "rain": (100, 200),
        "prev": ["rice", "ginger", "maize"],
        "rotations": ["Turmeric-Rice", "Ginger-Turmeric", "Maize-Turmeric"],
    },
    "bottlegourd": {
        "seasons": ["Kharif", "Zaid (Summer)"],
        "soils": ["Alluvial", "Red", "Loamy"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (40, 90), "P": (30, 60), "K": (30, 70),
        "temp": (22, 35), "humidity": (55, 85), "ph": (6.0, 7.5), "rain": (40, 110),
        "prev": ["onion", "tomato", "maize"],
        "rotations": ["Maize-Bottlegourd", "Bottlegourd-Okra", "Onion-Bottlegourd"],
    },
    "spinach": {
        "seasons": ["Kharif", "Rabi"],
        "soils": ["Alluvial", "Loamy", "Red"],
        "textures": ["Loamy", "Sandy Loam", "Silty Loam"],
        "N": (40, 90), "P": (25, 55), "K": (30, 70),
        "temp": (10, 25), "humidity": (55, 80), "ph": (6.0, 7.5), "rain": (30, 90),
        "prev": ["radish", "potato", "onion"],
        "rotations": ["Radish-Spinach", "Potato-Spinach", "Onion-Spinach"],
    },
    "sweetpotato": {
        "seasons": ["Kharif"],
        "soils": ["Alluvial", "Red", "Laterite"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (30, 70), "P": (25, 55), "K": (50, 100),
        "temp": (20, 32), "humidity": (60, 85), "ph": (5.5, 7.0), "rain": (60, 150),
        "prev": ["rice", "maize"],
        "rotations": ["Maize-Sweetpotato", "Rice-Sweetpotato", "Sweetpotato-Rice"],
    },
    "tapioca": {
        "seasons": ["Kharif"],
        "soils": ["Laterite", "Red", "Alluvial"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (40, 90), "P": (30, 60), "K": (50, 100),
        "temp": (22, 34), "humidity": (65, 90), "ph": (5.0, 6.8), "rain": (100, 220),
        "prev": ["banana", "coconut", "rice"],
        "rotations": ["Banana-Tapioca", "Tapioca-Rice", "Tapioca-Coconut"],
    },
    "guava": {
        "seasons": ["Kharif", "Rabi"],
        "soils": ["Alluvial", "Red", "Loamy"],
        "textures": ["Loamy", "Sandy Loam"],
        "N": (50, 100), "P": (30, 60), "K": (40, 90),
        "temp": (20, 35), "humidity": (50, 80), "ph": (6.0, 7.5), "rain": (50, 150),
        "prev": ["banana", "mango", "papaya"],
        "rotations": ["Banana-Guava", "Mango-Guava", "Papaya-Guava"],
    },
    "arecanut": {
        "seasons": ["Kharif"],
        "soils": ["Laterite", "Red", "Alluvial"],
        "textures": ["Sandy Loam", "Loamy", "Clay Loam"],
        "N": (50, 110), "P": (30, 60), "K": (50, 100),
        "temp": (20, 32), "humidity": (70, 90), "ph": (5.5, 7.0), "rain": (120, 250),
        "prev": ["banana", "coconut"],
        "rotations": ["Arecanut-Banana", "Coconut-Arecanut", "Banana-Arecanut"],
    },
    "blackpepper": {
        "seasons": ["Kharif"],
        "soils": ["Laterite", "Red"],
        "textures": ["Sandy Loam", "Loamy"],
        "N": (60, 120), "P": (30, 70), "K": (50, 110),
        "temp": (22, 32), "humidity": (75, 95), "ph": (5.5, 7.0), "rain": (120, 250),
        "prev": ["coconut", "banana"],
        "rotations": ["Blackpepper-Coconut", "Banana-Blackpepper", "Coconut-Blackpepper"],
    },
}

EXISTING_EXTRAS = {
    "wheat": ["Wheat-Mustard", "Bajra-Wheat", "Potato-Wheat", "Wheat-Barley", "Wheat-Pea",
              "Wheat-Safflower", "Wheat-Linseed"],
    "rice": ["Rice-Mustard", "Rice-Potato", "Rice-Barley", "Sesame-Rice", "Rice-Pea",
             "Rice-Ragi", "Rice-Linseed"],
    "maize": ["Maize-Potato", "Maize-Okra", "Maize-Cowpea", "Maize-Cabbage"],
    "cotton": ["Cotton-Castor"],
    "groundnut": ["Bajra-Groundnut", "Castor-Groundnut", "Groundnut-Sunflower", "Groundnut-Horsegram"],
    "onion": ["Tomato-Onion", "Potato-Onion", "Onion-Chilli"],
    "sorghum": ["Sorghum-Safflower", "Sorghum-Horsegram"],
    "banana": ["Banana-Turmeric", "Banana-Tapioca"],
}

STATE_CROPS = {
    "Andhra Pradesh": [
        "rice", "cotton", "chilli", "maize", "groundnut", "sugarcane", "tur", "mango",
        "banana", "sweetpotato", "sesame", "blackgram", "mungbean", "sunflower",
        "turmeric", "onion", "tomato", "sorghum", "cowpea", "okra", "bottlegourd", "brinjal",
    ],
    "Assam": [
        "rice", "jute", "mustard", "sugarcane", "banana", "coconut", "arecanut", "potato",
        "pea", "maize", "turmeric", "ginger", "orange", "cabbage", "cauliflower", "tomato",
        "chilli", "blackpepper", "papaya", "lentil",
    ],
    "Bihar": [
        "rice", "wheat", "maize", "lentil", "chickpea", "sugarcane", "potato", "onion",
        "mustard", "mungbean", "jute", "groundnut", "brinjal", "cauliflower", "cabbage",
        "tomato", "pea", "okra", "banana", "mango",
    ],
    "Chhattisgarh": [
        "rice", "maize", "groundnut", "soybean", "tur", "chickpea", "sesame", "blackgram",
        "mungbean", "linseed", "niger", "sugarcane", "tomato", "onion", "brinjal", "okra",
        "cowpea", "horsegram", "mustard", "wheat", "ragi", "foxtailmillet",
    ],
    "Gujarat": [
        "cotton", "groundnut", "wheat", "rice", "bajra", "castor", "sesame", "mustard",
        "tur", "mungbean", "banana", "mango", "garlic", "onion", "potato", "sugarcane",
        "sorghum", "sunflower", "chilli", "brinjal", "tomato", "guava", "papaya",
    ],
    "Haryana": [
        "wheat", "rice", "bajra", "mustard", "sugarcane", "cotton", "barley", "chickpea",
        "potato", "onion", "sunflower", "maize", "guava", "tomato", "cauliflower",
        "cabbage", "pea", "okra", "sorghum", "brinjal",
    ],
    "Himachal Pradesh": [
        "wheat", "maize", "rice", "barley", "apple", "potato", "pea", "tomato", "garlic",
        "onion", "ginger", "kidneybeans", "cauliflower", "cabbage", "chilli", "mustard",
        "spinach", "carrot", "radish", "bottlegourd",
    ],
    "Jharkhand": [
        "rice", "maize", "wheat", "potato", "sugarcane", "tur", "groundnut", "mustard",
        "pea", "tomato", "brinjal", "cauliflower", "cabbage", "okra", "chilli", "onion",
        "linseed", "niger", "cowpea", "blackgram",
    ],
    "Karnataka": [
        "ragi", "rice", "maize", "sorghum", "groundnut", "sunflower", "sugarcane", "cotton",
        "turmeric", "coffee", "banana", "coconut", "arecanut", "tomato", "onion", "potato",
        "chilli", "grapes", "pomegranate", "cowpea", "horsegram", "sesame", "blackpepper",
        "foxtailmillet", "guava", "mango",
    ],
    "Kerala": [
        "rice", "coconut", "tapioca", "banana", "blackpepper", "ginger", "turmeric",
        "arecanut", "coffee", "sweetpotato", "cowpea", "sesame", "mango", "papaya",
        "chilli", "brinjal", "okra", "tomato", "bottlegourd", "spinach",
    ],
    "Madhya Pradesh": [
        "wheat", "soybean", "chickpea", "rice", "maize", "cotton", "tur", "groundnut",
        "sesame", "linseed", "garlic", "onion", "potato", "sugarcane", "mustard", "pea",
        "orange", "guava", "tomato", "brinjal", "okra", "cabbage", "cauliflower", "spinach",
    ],
    "Maharashtra": [
        "cotton", "soybean", "tur", "sugarcane", "onion", "banana", "grapes", "pomegranate",
        "orange", "mango", "groundnut", "sorghum", "wheat", "rice", "chilli", "turmeric",
        "tomato", "potato", "safflower", "sunflower", "sesame", "brinjal", "okra", "cowpea",
        "ragi", "foxtailmillet",
    ],
    "Odisha": [
        "rice", "groundnut", "tur", "mungbean", "blackgram", "jute", "sugarcane", "sesame",
        "mustard", "maize", "coconut", "banana", "sweetpotato", "turmeric", "chilli",
        "tomato", "brinjal", "okra", "onion", "cowpea", "horsegram", "radish", "spinach",
        "cabbage", "cauliflower",
    ],
    "Punjab": [
        "wheat", "rice", "maize", "cotton", "sugarcane", "mustard", "barley", "potato",
        "pea", "groundnut", "sunflower", "onion", "tomato", "guava", "kidneybeans",
        "cauliflower", "cabbage", "brinjal", "okra", "carrot", "radish", "spinach",
    ],
    "Rajasthan": [
        "bajra", "wheat", "mustard", "groundnut", "cotton", "chilli", "garlic", "onion",
        "potato", "barley", "chickpea", "sesame", "castor", "tur", "mothbeans", "soybean",
        "sorghum", "radish", "tomato", "brinjal", "okra", "spinach", "watermelon", "muskmelon",
    ],
    "Tamil Nadu": [
        "rice", "coconut", "banana", "sugarcane", "cotton", "groundnut", "maize", "sorghum",
        "turmeric", "tapioca", "mango", "tomato", "onion", "brinjal", "chilli", "okra",
        "coffee", "blackpepper", "sesame", "cowpea", "horsegram", "sweetpotato", "papaya",
        "guava", "radish", "bottlegourd",
    ],
    "Telangana": [
        "rice", "cotton", "maize", "tur", "chilli", "turmeric", "groundnut", "soybean",
        "sesame", "sorghum", "mango", "banana", "onion", "tomato", "sweetpotato", "castor",
        "okra", "brinjal", "cowpea",
    ],
    "Uttar Pradesh": [
        "wheat", "rice", "sugarcane", "mustard", "potato", "maize", "chickpea", "lentil",
        "pea", "barley", "bajra", "groundnut", "onion", "tomato", "brinjal", "cauliflower",
        "cabbage", "mango", "guava", "okra", "sunflower", "radish", "spinach", "carrot",
    ],
    "Uttarakhand": [
        "rice", "wheat", "maize", "barley", "potato", "pea", "apple", "tomato", "mustard",
        "onion", "garlic", "ginger", "kidneybeans", "cauliflower", "cabbage", "chilli",
        "spinach", "carrot", "radish", "bottlegourd",
    ],
    "West Bengal": [
        "rice", "jute", "potato", "mustard", "sugarcane", "wheat", "maize", "lentil",
        "mungbean", "brinjal", "cauliflower", "cabbage", "tomato", "onion", "banana",
        "coconut", "papaya", "chilli", "okra", "pea", "groundnut", "sesame", "bottlegourd",
    ],
}


IRRIGATION_GROUP = {
    "assured": [
        "rice", "wheat", "sugarcane", "banana", "coconut", "arecanut",
        "blackpepper", "ginger", "turmeric", "potato", "tomato", "onion",
        "cabbage", "cauliflower", "carrot", "radish", "garlic", "brinjal",
        "chilli", "okra", "spinach", "apple", "grapes", "pomegranate",
        "papaya", "mango", "coffee", "guava", "watermelon", "muskmelon",
        "bottlegourd", "sweetpotato", "maize", "cotton", "jute", "kidneybeans",
        "pea", "tapioca", "orange",
    ],
    "rainfed": [
        "bajra", "mothbeans", "ragi", "foxtailmillet", "horsegram", "niger",
        "sesame", "castor", "safflower", "sorghum", "mustard", "chickpea",
        "barley", "linseed", "tur", "pigeonpeas", "blackgram", "mungbean",
        "cowpea", "groundnut", "lentil",
    ],
}

IRRIGATION_BY_CROP = {
    crop: group
    for group, crops in IRRIGATION_GROUP.items()
    for crop in crops
}

IRRIGATION_CHOICES = {
    "assured": [("Yes", 0.70), ("Partial", 0.25), ("No", 0.05)],
    "rainfed": [("No", 0.55), ("Partial", 0.35), ("Yes", 0.10)],
    "mixed":   [("Partial", 0.45), ("Yes", 0.30), ("No", 0.25)],
}


def irrigation_for(crop: str, rng: random.Random) -> str:
    """A plausible irrigation answer for one row of `crop`."""
    choices = IRRIGATION_CHOICES[IRRIGATION_BY_CROP.get(crop, "mixed")]
    return rng.choices(
        [value for value, _ in choices], weights=[weight for _, weight in choices]
    )[0]


def build_row(crop: str, profile: dict, anchor, rng: random.Random) -> dict:
    """One plausible training row for a new crop, anchored to a real location."""
    return {
        "Location": anchor["Location"],
        "State": anchor["State"],
        "Soil_Type": rng.choice(profile["soils"]),
        "Soil_Texture": rng.choice(profile["textures"]),
        "Elevation_m": int(max(0, anchor["Elevation_m"] + rng.randint(-30, 30))),
        "Previous_Crop": rng.choice(profile["prev"]),
        "Crop_Rotation_History": rng.choice(profile["rotations"]),
        "Season": rng.choice(profile["seasons"]),
        "Irrigation": irrigation_for(crop, rng),
        "N": int(rng.randint(*profile["N"])),
        "P": int(rng.randint(*profile["P"])),
        "K": int(rng.randint(*profile["K"])),
        "Temperature_C": round(rng.uniform(*profile["temp"]), 1),
        "Humidity_%": round(rng.uniform(*profile["humidity"]), 1),
        "pH": round(rng.uniform(*profile["ph"]), 2),
        "Rainfall_mm": round(rng.uniform(*profile["rain"]), 1),
        "Crop": crop,
    }


def build_state_crop_row(state: str, crop: str, crop_pool, state_pool, rng: random.Random) -> dict:
    """A row for one crop grown in one state: the crop's own agronomy combined
    with a real location and soil from that state."""
    geo = state_pool.iloc[rng.randrange(len(state_pool))]
    ag = crop_pool.iloc[rng.randrange(len(crop_pool))]
    return {
        "Location": geo["Location"],
        "State": state,
        "Soil_Type": geo["Soil_Type"],
        "Soil_Texture": geo["Soil_Texture"],
        "Elevation_m": geo["Elevation_m"],
        "Previous_Crop": ag["Previous_Crop"],
        "Crop_Rotation_History": ag["Crop_Rotation_History"],
        "Season": ag["Season"],
        "Irrigation": irrigation_for(crop, rng),
        "N": ag["N"], "P": ag["P"], "K": ag["K"],
        "Temperature_C": ag["Temperature_C"],
        "Humidity_%": ag["Humidity_%"],
        "pH": ag["pH"],
        "Rainfall_mm": ag["Rainfall_mm"],
        "Crop": crop,
    }


def main() -> int:
    if not RAW_XLSX.exists():
        print(f"ERROR: dataset not found: {RAW_XLSX}")
        return 1

    df = pd.read_excel(RAW_XLSX)
    print(f"Loaded {len(df)} rows, {df['Crop'].nunique()} crops, "
          f"{df['Crop_Rotation_History'].nunique()} rotation values")

    rng = random.Random(42)
    new_rows = []

    existing_crops = set(df["Crop"].unique())
    for crop, profile in NEW_CROPS.items():
        if crop in existing_crops:
            print(f"  = {crop:14} already in the file, skipped")
            continue
        for _ in range(ROWS_PER_NEW_CROP):
            anchor = df.iloc[rng.randrange(len(df))]
            new_rows.append(build_row(crop, profile, anchor, rng))
        print(f"  + {crop:14} {ROWS_PER_NEW_CROP} rows")

    existing_rotations = set(df["Crop_Rotation_History"].unique())
    for crop, rotations in EXISTING_EXTRAS.items():
        pool = df[df["Crop"] == crop]
        if pool.empty:
            print(f"  ! {crop} not in the dataset, skipped")
            continue
        todo = [r for r in rotations if r not in existing_rotations]
        if not todo:
            print(f"  = {crop:14} rotations already in the file, skipped")
            continue
        for index in range(ROWS_PER_EXTRA_ROTATION):
            base = pool.iloc[rng.randrange(len(pool))].to_dict()
            rotation = todo[index % len(todo)]
            base["Crop_Rotation_History"] = rotation
            base["Previous_Crop"] = rotation.split("-")[0].lower()
            new_rows.append(base)
        print(f"  + {crop:14} {ROWS_PER_EXTRA_ROTATION} extra-rotation rows")

    known = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else df
    for state, crops in STATE_CROPS.items():
        state_pool = known[known["State"] == state]
        if state_pool.empty:
            print(f"  ! {state} not in the dataset, skipped")
            continue
        present = set(state_pool["Crop"].unique())
        todo = [c for c in crops if c not in present and not known[known["Crop"] == c].empty]
        if not todo:
            print(f"  = {state:16} already grows every listed crop, skipped")
            continue
        for crop in todo:
            crop_pool = known[known["Crop"] == crop]
            for _ in range(ROWS_PER_STATE_CROP):
                new_rows.append(build_state_crop_row(state, crop, crop_pool, state_pool, rng))
        print(f"  + {state:16} {len(todo)} crops x {ROWS_PER_STATE_CROP} rows")

    if not new_rows:
        print("\nNothing to add - the dataset is already up to date.")
        return 0

    out = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    out = out[COLUMNS]
    out.to_excel(RAW_XLSX, index=False)

    print(f"\nSaved {len(out)} rows -> {RAW_XLSX}")
    print(f"  crops: {out['Crop'].nunique()}   "
          f"rotation values: {out['Crop_Rotation_History'].nunique()}   "
          f"states: {out['State'].nunique()}")
    print("\nNow rebuild the pipeline:")
    print("  python training/prepare_data.py")
    print("  python training/train_crop_model.py")
    print("  python training/export_offline_assets.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

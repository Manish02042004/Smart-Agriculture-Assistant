"""
conftest.py - pytest reads this file automatically before running tests.

Its only job is to put the project folder on sys.path, so the tests can write
"import config" or "from modules import profitability" no matter which folder
pytest was started from.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_DEFAULT = r"C:\Users\Manish Shaware\Downloads\archive (18)\Crop Diseases"

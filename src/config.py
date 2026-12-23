"""Shared settings and the meaning of each value, used by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

CATALOG_SIZE = 300          # number of ads in the fixed catalog
PRICE_BINS = 5              # price is grouped into this many ranges (quantiles)
CHUNK_ROWS = 2_000_000      # rows read at a time from raw_sample.csv
TZ_OFFSET_HOURS = 8         # Taobao timestamps are Beijing time (UTC+8)

# The six values a user gives about themselves, and the four ad fields.
USER_FIELDS = ["gender", "age", "consumption", "shopping", "student", "city"]
AD_FIELDS = ["ad", "category", "brand", "price"]
FIELDS = USER_FIELDS + AD_FIELDS

# Column in user_profile.csv -> our field name
PROFILE_COLUMNS = {
    "final_gender_code": "gender",
    "age_level": "age",
    "pvalue_level": "consumption",
    "shopping_level": "shopping",
    "occupation": "student",
    "new_user_class_level": "city",
}

# Readable labels. Only meanings given in the dataset description are used;
# age and city are numbered levels because the dataset does not give their ranges.
LABELS = {
    "gender": {"1": "Male", "2": "Female"},
    "age": {str(i): f"Age level {i}" for i in range(7)},
    "consumption": {"1": "Low", "2": "Medium", "3": "High", "unknown": "Unknown"},
    "shopping": {"1": "Shallow", "2": "Moderate", "3": "Deep"},
    "student": {"0": "Not a student", "1": "Student"},
    "city": {str(i): f"City level {i}" for i in range(1, 5)} | {"unknown": "Unknown"},
}
FIELD_TITLES = {
    "gender": "Gender", "age": "Age group", "consumption": "Consumption level",
    "shopping": "Shopping depth", "student": "Student", "city": "City level",
    "ad": "Ad", "category": "Category", "brand": "Brand", "price": "Price range",
}

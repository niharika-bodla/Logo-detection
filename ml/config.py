"""Paths and constants shared by the pipeline, the API and the tests."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.environ.get("LOGOGUARD_DATASET_DIR", ROOT / "data" / "external" / "kaggle_logo"))
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_CSV = PROCESSED_DIR / "manifest.csv"
SPLIT_CSV = PROCESSED_DIR / "splits" / "main_split.csv"
BRAND_FOLDS_CSV = PROCESSED_DIR / "splits" / "brand_folds.csv"
MODELS_DIR = Path(os.environ.get("LOGOGUARD_MODELS_DIR", ROOT / "ml" / "models"))
REPORTS_DIR = Path(os.environ.get("LOGOGUARD_REPORTS_DIR", ROOT / "ml" / "reports"))
FIGURES_DIR = REPORTS_DIR / "figures"
REFERENCES_DIR = Path(os.environ.get("LOGOGUARD_REFERENCES_DIR", ROOT / "data" / "references"))

SEED = 42
CLASSES = ("real", "fake")  # index 1 ("fake") is the positive class everywhere
DATASET_ID = "kaggle:prosperchuks/fakereal-logo-detection-dataset@v5"
DISCLAIMER = (
    "Image-pattern screening only. 'Fake' means the image resembles the dataset's synthetic "
    "manipulations (30-degree rotation or 0.8x rescaling of scraped logos). It does not verify "
    "brand authorization, trademark rights or product authenticity."
)

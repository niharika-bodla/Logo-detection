"""Prepare a faculty demo: register a few dataset "Genuine" images (TRAIN split) as
clearly-labelled, unverified references and print the demo checklist.

    python scripts/prepare_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from ml import config  # noqa: E402
from ml.reference import add_reference  # noqa: E402

BRANDS = ["Nike", "Pepsi", "Starbucks", "Adidas", "Apple", "Tesla"]

if __name__ == "__main__":
    split = pd.read_csv(config.SPLIT_CSV)
    genuine = split[(split.split == "train") & (split.fake_type == "none")]
    for brand in BRANDS:
        rows = genuine[genuine.brand == brand].sort_values("rel_path")
        if rows.empty:
            continue
        row = rows.iloc[0]
        meta = add_reference(
            (config.DATASET_DIR / row.rel_path).read_bytes(),
            ref_id=f"dataset-{brand.lower().replace(' ', '-')}",
            brand=brand,
            origin=f"Kaggle Fake/Real Logo dataset, Genuine class ({row.rel_path}); scraped by the dataset author",
            right_to_use="CC0 dataset listing (academic demo); the logo itself remains a trademark of its owner",
            variant="unknown (70x70 scraped copy)",
            verified_official=False,
        )
        print(f"registered reference {meta['id']} ({brand})")
    test = split[split.split == "test"]
    print("\nDemo checklist:")
    print("  1. uvicorn backend.app.main:app --host 127.0.0.1 --port 8000   (serves API + built UI)")
    print("  2. open http://127.0.0.1:8000/  -> Overview, then Analyze Logo")
    print("  3. 'Try a held-out test sample': one genuine, one rotated, one rescaled fake")
    for t in ("none", "rotate_30", "scale_0.8"):
        r = test[test.fake_type == t].iloc[0]
        print(f"       {t:10s} {r.brand:14s} {config.DATASET_DIR / r.rel_path}")
    print("  4. Processing Lab, Model Comparison, Dataset Intelligence; see docs/DEMO_SCRIPT.md")

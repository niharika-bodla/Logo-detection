"""Build data/processed/manifest.csv: one row per image with hashes, size, format,
channels, labels (from the dataset's own file_mapping.csv), brand and derivation id."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml import config  # noqa: E402
from ml.audit import build_manifest  # noqa: E402

if __name__ == "__main__":
    if not (config.DATASET_DIR / "file_mapping.csv").exists():
        sys.exit(f"Dataset not found at {config.DATASET_DIR}. Run scripts/download_datasets.py first.")
    manifest = build_manifest()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(config.MANIFEST_CSV, index=False)
    print(f"wrote {config.MANIFEST_CSV} ({len(manifest)} rows)")
    print(manifest.groupby(["label", "fake_type"]).size().to_string())
    print(manifest["validation_status"].value_counts().to_string())

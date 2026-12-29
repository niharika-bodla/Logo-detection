"""Download (or import) the primary dataset into data/external/kaggle_logo/.

    python scripts/download_datasets.py                 # Kaggle download
    python scripts/download_datasets.py --from-zip X.zip  # import a legally obtained copy

The dataset is public (CC0 per its Kaggle listing), so the public download endpoint
normally works without credentials. If Kaggle requires login, set KAGGLE_USERNAME and
KAGGLE_KEY in the environment (never commit them). Optional sources (Roboflow,
FlickrLogos-32, LogoDet-3K) need accounts/agreements: see data/SOURCES.md.
"""

import argparse
import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "external" / "kaggle_logo"
REF = "prosperchuks/fakereal-logo-detection-dataset"
URL = f"https://www.kaggle.com/api/v1/datasets/download/{REF}"
REQUIRED = ["file_mapping.csv", "output/", "genLogoOutput/"]


def fetch(url: str, out: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "logoguard-dataset-fetch"})
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        req.add_header("Authorization", "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode())
    with urllib.request.urlopen(req, timeout=120) as r, open(out, "wb") as f:
        shutil.copyfileobj(r, f)


def safe_extract(zip_path: Path, dest: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for n in names:
            parts = n.replace("\\", "/").split("/")
            if n.startswith(("/", "\\")) or ".." in parts or ":" in parts[0]:
                raise SystemExit(f"Refusing unsafe archive member: {n!r}")
        missing = [r for r in REQUIRED if not any(n.startswith(r) for n in names)]
        if missing:
            raise SystemExit(f"Archive does not look like {REF}: missing {missing}")
        dest.mkdir(parents=True, exist_ok=True)
        z.extractall(dest)
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-zip", type=Path, help="import a local copy of the Kaggle archive instead of downloading")
    ap.add_argument("--force", action="store_true", help="re-extract even if the dataset is already present")
    args = ap.parse_args()
    if (DEST / "file_mapping.csv").exists() and not args.force:
        print(f"Dataset already present at {DEST} (use --force to re-extract).")
        return
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = args.from_zip or Path(tmp) / "dataset.zip"
        if not args.from_zip:
            print(f"Downloading {URL} ...")
            try:
                fetch(URL, zip_path)
            except Exception as exc:  # network / 401 / 403
                sys.exit(
                    f"Download failed ({exc}). Options: set KAGGLE_USERNAME/KAGGLE_KEY, or download the archive "
                    f"manually from https://www.kaggle.com/datasets/{REF} and run with --from-zip PATH."
                )
        digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        names = safe_extract(zip_path, DEST)
    record = {
        "dataset": REF,
        "source": str(args.from_zip) if args.from_zip else URL,
        "archive_sha256": digest,
        "archive_members": len(names),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license_per_listing": "CC0: Public Domain (Kaggle listing; logos remain trademarks of their owners)",
    }
    out = ROOT / "data" / "processed" / "download_record.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

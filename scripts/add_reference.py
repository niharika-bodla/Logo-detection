"""Register a reference logo for the optional similarity viewer.

    python scripts/add_reference.py path/to/logo.png --id acme-2024 --brand Acme \
        --origin "Acme press kit, downloaded 2026-01-10" --right-to-use "Press-kit licence, academic use"

Only register images you have the right to use, and record where they came from.
`--verified-official` should be set only with documentary evidence of official origin.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.reference import add_reference  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--id", required=True)
    ap.add_argument("--brand", required=True)
    ap.add_argument("--origin", required=True)
    ap.add_argument("--right-to-use", required=True)
    ap.add_argument("--variant", default="unspecified")
    ap.add_argument("--captured-date", default="unknown")
    ap.add_argument("--verified-official", action="store_true")
    a = ap.parse_args()
    meta = add_reference(a.image.read_bytes(), a.id, a.brand, a.origin, a.right_to_use, variant=a.variant,
                         captured_date=a.captured_date, verified_official=a.verified_official)
    print(json.dumps(meta, indent=2))

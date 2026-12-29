"""End-to-end smoke test: start the real server, upload a real held-out test image,
check the verdict comes from the saved model, then fetch the UI and metrics.

    python scripts/smoke_test.py            # prints PASS/FAIL per check, exit 1 on failure
"""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml import config  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'  - ' + detail if detail else ''}")

    try:
        for _ in range(60):
            try:
                health = httpx.get(f"{base}/api/v1/health", timeout=2).json()
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        else:
            check("server starts", False, "no response within 30 s")
            return 1
        check("health endpoint", health["ready"], f"status={health['status']} model={health['default_model']}")
        import pandas as pd

        split = pd.read_csv(config.SPLIT_CSV)
        for fake_type in ("none", "rotate_30", "scale_0.8"):
            row = split[(split.split == "test") & (split.fake_type == fake_type)].iloc[0]
            data = (config.DATASET_DIR / row.rel_path).read_bytes()
            r = httpx.post(f"{base}/api/v1/analyze-logo", files={"file": (Path(row.rel_path).name, data, "image/jpeg")}, timeout=60)
            body = r.json()
            report = json.loads((config.REPORTS_DIR / "models" / f"{health['default_model']['id']}.json").read_text())
            ok = r.status_code == 200 and body["model"]["version"] == report["version"] and body["probabilities"] is not None
            check(f"analyze held-out {fake_type} image", ok, f"truth={row.label} verdict={body.get('verdict')} p_fake={body.get('probabilities', {}).get('fake')}")
        bad = httpx.post(f"{base}/api/v1/analyze-logo", files={"file": ("x.png", b"not an image", "image/png")}, timeout=10)
        check("rejects non-image bytes", bad.status_code == 415, bad.json()["error"]["code"])
        lab = httpx.post(f"{base}/api/v1/processing-lab", files={"file": ("a.jpg", data, "image/jpeg")}, timeout=60)
        check("processing lab", lab.status_code == 200 and len(lab.json()["stages"]) >= 10)
        metrics = httpx.get(f"{base}/api/v1/models/metrics", timeout=10).json()
        check("metrics come from generated reports", bool(metrics["comparison"]) and len(metrics["models"]) >= 1, f"{len(metrics['models'])} model reports")
        ui = httpx.get(f"{base}/", timeout=10)
        built = (ROOT / "frontend" / "dist" / "index.html").is_file()
        check("built UI is served at /", (ui.status_code == 200 and "LogoGuard" in ui.text) if built else True, "frontend/dist present" if built else "frontend not built (skipped)")
    finally:
        server.terminate()
        server.wait(timeout=10)
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())

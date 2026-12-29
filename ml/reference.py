"""Optional reference-logo comparison: measured visual similarity between an uploaded
image and a registered reference image (data/references/<id>.png + <id>.json).

High similarity is NOT verification: references may be outdated variants, and the
scores are sensitive to crop, orientation, rasterisation and print conditions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

from ml import config
from ml.explain import png_base64
from ml.preprocessing import decode_image, letterbox, to_gray

SIZE = 256
SAFE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
CAVEATS = [
    "Similarity is not authorization: brands redesign logos and use many official variants.",
    "Scores depend on crop, orientation, background, resolution and compression.",
    "References here are only as trustworthy as their documented origin.",
]


def ssim(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Structural similarity (Wang et al., 2004) with an 11x11 Gaussian window, sigma 1.5."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2, blur(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (s_aa + s_bb + c2))
    return float(m.mean()), m


def _hist_corr(a_rgb: np.ndarray, b_rgb: np.ndarray) -> float:
    ha, hb = (cv2.calcHist([cv2.cvtColor(x, cv2.COLOR_RGB2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256]) for x in (a_rgb, b_rgb))
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    return float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))


def compare(query_rgb: np.ndarray, ref_rgb: np.ndarray) -> dict:
    q, r = letterbox(query_rgb, SIZE), letterbox(ref_rgb, SIZE)
    gq, gr = to_gray(q), to_gray(r)
    ssim_raw, _ = ssim(gq, gr)
    orb = cv2.ORB_create(nfeatures=800)
    kq, dq = orb.detectAndCompute(gq, None)
    kr, dr = orb.detectAndCompute(gr, None)
    matches = []
    if dq is not None and dr is not None:
        matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(dq, dr), key=lambda m: m.distance)
    inliers, aligned_ssim, aligned_png, diff_png, homography_ok = 0, None, None, None, False
    if len(matches) >= 10:
        src = np.float32([kq[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kr[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is not None:
            inliers = int(mask.sum())
            # Reject degenerate warps (mirroring / extreme scaling) that signal a false match.
            det = float(np.linalg.det(H[:2, :2]))
            homography_ok = inliers >= 10 and 0.2 < det < 5.0
        if homography_ok:
            warped = cv2.warpPerspective(q, H, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
            aligned_ssim, smap = ssim(to_gray(warped), gr)
            aligned_png = png_base64(warped)
            diff = cv2.applyColorMap(((1 - np.clip(smap, 0, 1)) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1]
            diff_png = png_base64(diff)
    return {
        "ssim_unaligned": round(ssim_raw, 4),
        "ssim_aligned": None if aligned_ssim is None else round(aligned_ssim, 4),
        "orb_matches": len(matches),
        "orb_ransac_inliers": inliers,
        "inlier_ratio": round(inliers / len(matches), 4) if matches else 0.0,
        "homography_found": homography_ok,
        "color_histogram_correlation": round(_hist_corr(q, r), 4),
        "aligned_query_png_base64": aligned_png,
        "difference_map_png_base64": diff_png,
        "caveats": CAVEATS,
    }


def list_references(ref_dir: Path = config.REFERENCES_DIR) -> list[dict]:
    out = []
    for meta in sorted(ref_dir.glob("*.json")):
        m = json.loads(meta.read_text())
        if SAFE_ID.match(m.get("id", "")) and (ref_dir / f"{m['id']}.png").is_file():
            out.append(m)
    return out


def load_reference(ref_id: str, ref_dir: Path = config.REFERENCES_DIR) -> tuple[dict, np.ndarray]:
    if not SAFE_ID.match(ref_id):
        raise KeyError(ref_id)
    meta_path, img_path = ref_dir / f"{ref_id}.json", ref_dir / f"{ref_id}.png"
    if not (meta_path.is_file() and img_path.is_file()):
        raise KeyError(ref_id)
    return json.loads(meta_path.read_text()), decode_image(img_path.read_bytes()).rgb


def add_reference(image_bytes: bytes, ref_id: str, brand: str, origin: str, right_to_use: str, *, variant: str = "unspecified",
                  captured_date: str = "unknown", verified_official: bool = False, ref_dir: Path = config.REFERENCES_DIR) -> dict:
    if not SAFE_ID.match(ref_id):
        raise ValueError("reference id must match [a-z0-9][a-z0-9_-]{0,63}")
    dec = decode_image(image_bytes)
    ref_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ref_dir / f"{ref_id}.png"), cv2.cvtColor(dec.rgb, cv2.COLOR_RGB2BGR))
    meta = {
        "id": ref_id, "brand": brand, "origin": origin, "right_to_use": right_to_use, "variant": variant,
        "captured_date": captured_date, "verified_official": verified_official, "expected_orientation": "upright",
        "had_transparency": dec.had_alpha, "width": dec.width, "height": dec.height,
    }
    (ref_dir / f"{ref_id}.json").write_text(json.dumps(meta, indent=2))
    return meta

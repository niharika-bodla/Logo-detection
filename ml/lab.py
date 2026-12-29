"""Image-processing laboratory: every stage of the classical pipeline, computed from the
uploaded image with the same functions the model uses (128 px canvas)."""

from __future__ import annotations

import cv2
import numpy as np

from ml.explain import png_base64
from ml.features import FEATURE_NAMES, GROUPS, H_BINS, S_BINS, V_BINS, _lbp, diagnostics, extract, foreground_mask, lbp_codes
from ml.preprocessing import CANVAS, Decoded, denoise, enhance_contrast, letterbox, to_gray

PREVIEW_MAX = 384


def _preview(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = PREVIEW_MAX / max(h, w)
    return rgb if s >= 1 else cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _hog_glyphs(gray: np.ndarray, cell: int = 16, scale: int = 4) -> np.ndarray:
    """Per-cell unsigned gradient-orientation histograms (9 bins, magnitude weighted) on the
    64x64 HOG input, drawn as line glyphs along the dominant edge directions."""
    g = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180
    out = np.zeros((64 * scale, 64 * scale), np.uint8)
    n = 64 // cell
    hists = np.zeros((n, n, 9))
    for i in range(n):
        for j in range(n):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            hists[i, j] = np.bincount((ang[sl] // 20).astype(int).ravel() % 9, weights=mag[sl].ravel(), minlength=9)
    hists /= hists.max() or 1.0
    r = cell * scale / 2 - 2
    for i in range(n):
        for j in range(n):
            cy, cx = (i + 0.5) * cell * scale, (j + 0.5) * cell * scale
            for b in range(9):
                theta = np.deg2rad(b * 20 + 10 + 90)  # edge direction is perpendicular to the gradient
                dx, dy = r * np.cos(theta), r * np.sin(theta)
                cv2.line(out, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), int(255 * hists[i, j, b]), 1, cv2.LINE_AA)
    return out


def processing_stages(dec: Decoded) -> dict:
    canvas = letterbox(dec.rgb, CANVAS)
    gray = to_gray(canvas)
    den = denoise(canvas)
    diff = np.clip(np.abs(canvas.astype(int) - den.astype(int)).sum(-1) * 8, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gray, 50, 150)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    sobel = cv2.magnitude(gx, gy)
    sobel = (255 * sobel / (sobel.max() or 1)).astype(np.uint8)
    fg = foreground_mask(gray)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_img = canvas.copy()
    cv2.drawContours(contour_img, contours, -1, (14, 165, 164), 1)
    if contours:
        cv2.drawContours(contour_img, [cv2.convexHull(max(contours, key=cv2.contourArea))], -1, (235, 104, 52), 1)
    lbp_hist = _lbp(gray)
    hsv = cv2.cvtColor(canvas, cv2.COLOR_RGB2HSV)
    n = canvas.shape[0] * canvas.shape[1]
    vec = extract(canvas)
    named = {name: round(float(vec[i]), 5) for i, name in enumerate(FEATURE_NAMES) if not name.startswith("hog.")}
    normalized = canvas.astype(np.float32) / 255.0
    stages = [
        ("original", "Decoded original (EXIF-rotated, alpha flattened onto white)", _preview(dec.rgb)),
        ("letterboxed", f"Aspect-preserving resize + median-border padding to {CANVAS}x{CANVAS} (model input)", canvas),
        ("denoised", "Mild non-local-means denoising (h=3) - ablation option", den),
        ("denoise_difference", "What denoising removed (|difference| x 8)", diff),
        ("contrast_clahe", "Cautious CLAHE contrast on L channel (preview only, not used by the model)", enhance_contrast(canvas)),
        ("grayscale", "Grayscale (input to edge, shape, HOG and texture features)", gray),
        ("edges_canny", "Canny edges (thresholds 50/150)", edges),
        ("sobel_magnitude", "Sobel gradient magnitude", sobel),
        ("foreground_mask", "Otsu foreground mask (border polarity = background)", fg * 255),
        ("contours", "External contours (teal) and convex hull of the largest (orange)", contour_img),
        ("hog_cells", "Gradient-orientation histograms per 16x16 cell of the 64x64 HOG input", _hog_glyphs(gray)),
        ("lbp_codes", "Local Binary Pattern codes (rotation-invariant uniform, P=8, R=1)", np.pad((lbp_codes(gray) * 25).astype(np.uint8), 1)),
    ]
    return {
        "canvas_size": CANVAS,
        "stages": [{"id": i, "caption": c, "png_base64": png_base64(img)} for i, c, img in stages],
        "normalization": {
            "range": [round(float(normalized.min()), 4), round(float(normalized.max()), 4)],
            "channel_mean": [round(float(v), 4) for v in normalized.reshape(-1, 3).mean(0)],
            "channel_std": [round(float(v), 4) for v in normalized.reshape(-1, 3).std(0)],
        },
        "color_histograms": {
            "hue": (cv2.calcHist([hsv], [0], None, [H_BINS], [0, 180]).ravel() / n).round(4).tolist(),
            "saturation": (cv2.calcHist([hsv], [1], None, [S_BINS], [0, 256]).ravel() / n).round(4).tolist(),
            "value": (cv2.calcHist([hsv], [2], None, [V_BINS], [0, 256]).ravel() / n).round(4).tolist(),
        },
        "lbp_histogram": [round(float(v), 4) for v in lbp_hist],
        "diagnostics": diagnostics(canvas),
        "feature_vector": {"length": int(len(vec)), "groups": {k: len(v) for k, v in GROUPS.items()}, "named_values": named},
    }


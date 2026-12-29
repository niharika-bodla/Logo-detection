"""Handcrafted descriptors of colour, edges, shape/design structure (HOG, Hu moments,
contours) and texture patterns (LBP), computed on a letterboxed RGB canvas.

`extract` returns a fixed-length float32 vector; FEATURE_NAMES labels every column
and GROUPS maps each family to its column indices (used for ablations and
group permutation importance).
"""

from __future__ import annotations

import cv2
import numpy as np

from ml.preprocessing import to_gray

H_BINS, S_BINS, V_BINS = 12, 8, 8
HOG = cv2.HOGDescriptor((64, 64), (32, 32), (16, 16), (16, 16), 9)
_LBP_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]  # circular order


def _color(rgb: np.ndarray) -> list[float]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    n = rgb.shape[0] * rgb.shape[1]
    hists = [
        cv2.calcHist([hsv], [ch], None, [bins], [0, rng]).ravel() / n
        for ch, bins, rng in ((0, H_BINS, 180), (1, S_BINS, 256), (2, V_BINS, 256))
    ]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return [*np.concatenate(hists), *lab.mean(0), *lab.std(0), colorfulness(rgb)]


def colorfulness(rgb: np.ndarray) -> float:
    """Hasler & Suesstrunk (2003) colourfulness metric."""
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def _edges(gray: np.ndarray) -> list[float]:
    canny = cv2.Canny(gray, 50, 150)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return [canny.mean() / 255.0, mag.mean(), mag.std(), np.percentile(mag, 90), np.log1p(lap_var)]


def foreground_mask(gray: np.ndarray) -> np.ndarray:
    """Otsu binarisation; the polarity shared by most border pixels is background."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
    background = 255 if (border > 127).mean() >= 0.5 else 0
    return (binary != background).astype(np.uint8)


def _shape(gray: np.ndarray) -> list[float]:
    fg = foreground_mask(gray)
    hu = cv2.HuMoments(cv2.moments(fg, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = extent = circularity = aspect = 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        area, perim = cv2.contourArea(c), cv2.arcLength(c, True)
        hull = cv2.contourArea(cv2.convexHull(c))
        _, _, w, h = cv2.boundingRect(c)
        solidity = area / hull if hull > 0 else 0.0
        extent = area / (w * h) if w * h > 0 else 0.0
        circularity = 4 * np.pi * area / perim**2 if perim > 0 else 0.0
        aspect = w / h if h > 0 else 0.0
    return [*hu, np.log1p(len(contours)), float(fg.mean()), solidity, extent, circularity, aspect]


def lbp_codes(gray: np.ndarray) -> np.ndarray:
    """Rotation-invariant uniform LBP (P=8, R=1) code per interior pixel, values 0..9."""
    g = gray.astype(np.int16)
    h, w = g.shape
    center = g[1:-1, 1:-1]
    bits = np.stack([g[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx] >= center for dy, dx in _LBP_OFFSETS]).astype(np.int8)
    transitions = np.abs(np.diff(np.concatenate([bits, bits[:1]]), axis=0)).sum(0)
    return np.where(transitions <= 2, bits.sum(0), 9)


def _lbp(gray: np.ndarray) -> np.ndarray:
    codes = lbp_codes(gray)
    return np.bincount(codes.ravel(), minlength=10) / codes.size


def extract(canvas_rgb: np.ndarray) -> np.ndarray:
    gray = to_gray(canvas_rgb)
    hog = HOG.compute(cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)).ravel()
    vec = np.concatenate([_color(canvas_rgb), _edges(gray), hog, _shape(gray), _lbp(gray)]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _names() -> list[str]:
    names = [f"color.hue_bin{i}" for i in range(H_BINS)]
    names += [f"color.sat_bin{i}" for i in range(S_BINS)] + [f"color.val_bin{i}" for i in range(V_BINS)]
    names += ["color.L_mean", "color.a_mean", "color.b_mean", "color.L_std", "color.a_std", "color.b_std"]
    names += ["color.colorfulness"]
    names += ["edge.canny_density", "edge.sobel_mean", "edge.sobel_std", "edge.sobel_p90", "edge.log_laplacian_var"]
    names += [f"hog.{i}" for i in range(HOG.getDescriptorSize())]
    names += [f"shape.hu{i + 1}" for i in range(7)]
    names += ["shape.log_n_contours", "shape.foreground_ratio", "shape.solidity", "shape.extent"]
    names += ["shape.circularity", "shape.bbox_aspect"]
    names += [f"texture.lbp{i}" for i in range(10)]
    return names


FEATURE_NAMES = _names()
GROUPS = {g: [i for i, n in enumerate(FEATURE_NAMES) if n.startswith(g + ".")] for g in ("color", "edge", "hog", "shape", "texture")}


def corner_darkness(rgb: np.ndarray) -> float:
    """Mean grey level of the four 10% corner patches (0 = black). Diagnostic only:
    the dataset's rotated fakes have black corners, a known shortcut."""
    gray = to_gray(rgb)
    k = max(1, gray.shape[0] // 10)
    return float(np.mean([gray[:k, :k].mean(), gray[:k, -k:].mean(), gray[-k:, :k].mean(), gray[-k:, -k:].mean()]))


def diagnostics(canvas_rgb: np.ndarray) -> dict:
    """Human-readable measurements for the UI. Observations, not proof of tampering."""
    gray = to_gray(canvas_rgb)
    edges = _edges(gray)
    shape = _shape(gray)
    hsv = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2HSV)
    saturated = hsv[..., 1] > 60
    dominant_hue = float(np.median(hsv[..., 0][saturated]) * 2) if saturated.mean() > 0.02 else None
    return {
        "edge_density": round(float(edges[0]), 4),
        "sharpness_log_laplacian_var": round(float(edges[4]), 3),
        "colorfulness": round(colorfulness(canvas_rgb), 2),
        "dominant_hue_degrees": None if dominant_hue is None else round(dominant_hue, 1),
        "foreground_ratio": round(float(shape[8]), 4),
        "n_contours": int(round(np.expm1(shape[7]))),
        "solidity": round(float(shape[9]), 4),
        "circularity": round(float(shape[11]), 4),
        "corner_darkness": round(corner_darkness(canvas_rgb), 1),
    }

"""Secure decoding and preprocessing shared by training, evaluation and the API.

Training and serving both call `decode_image` -> `letterbox`, so the model always
sees identically prepared pixels (no train/serve skew).
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 16_000_000  # decompression-bomb guard on the *declared* width x height
MIN_SIDE = 24
MAX_ASPECT = 4.0
CANVAS = 128
_PIL_FORMATS = ["PNG", "JPEG", "WEBP"]


class ImageRejected(ValueError):
    """The bytes are not a safe, decodable PNG/JPEG/WebP image."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Decoded:
    rgb: np.ndarray  # H x W x 3 uint8, RGB channel order
    fmt: str  # png | jpeg | webp
    width: int
    height: int
    had_alpha: bool
    exif_rotated: bool


def sniff_format(data: bytes) -> str | None:
    """Identify the format from magic bytes; never trust extensions or MIME headers."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def decode_image(data: bytes, max_bytes: int = MAX_BYTES, max_pixels: int = MAX_PIXELS) -> Decoded:
    if not data:
        raise ImageRejected("EMPTY_FILE", "The uploaded file is empty.")
    if len(data) > max_bytes:
        raise ImageRejected("FILE_TOO_LARGE", f"Files must be at most {max_bytes // (1024 * 1024)} MB.")
    fmt = sniff_format(data)
    if fmt is None:
        raise ImageRejected("UNSUPPORTED_TYPE", "Only PNG, JPEG and WebP images are accepted.")
    try:
        with Image.open(io.BytesIO(data), formats=_PIL_FORMATS) as im:
            # Header is parsed, pixels are not decoded yet: reject bombs before load().
            if im.width * im.height > max_pixels:
                raise ImageRejected("TOO_MANY_PIXELS", f"Images must have at most {max_pixels:,} pixels.")
            if (im.format or "").lower() != fmt:
                raise ImageRejected("TYPE_MISMATCH", "File contents do not match a single supported image type.")
            orientation = im.getexif().get(0x0112, 1)
            im = ImageOps.exif_transpose(im)
            had_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
            if had_alpha:  # composite transparent pixels onto white, as logos are usually shown
                rgba = im.convert("RGBA")
                im = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)
    except ImageRejected:
        raise
    except Exception as exc:  # Pillow raises many exception types for malformed input
        raise ImageRejected("CORRUPT_IMAGE", "The file could not be decoded as an image.") from exc
    h, w = rgb.shape[:2]
    return Decoded(rgb, fmt, w, h, had_alpha, orientation not in (None, 1))


def letterbox(rgb: np.ndarray, size: int = CANVAS) -> np.ndarray:
    """Aspect-preserving resize to size x size; pads with the median border colour.

    Median-border padding (not black) matters here: the dataset's rotated fakes have
    black corners, so black padding would inject a fake-looking artifact.
    """
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    out = cv2.resize(rgb, (nw, nh), interpolation=interp)
    if nw == size and nh == size:
        return out
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    pad = [int(v) for v in np.median(border, axis=0)]
    top, left = (size - nh) // 2, (size - nw) // 2
    return cv2.copyMakeBorder(out, top, size - nh - top, left, size - nw - left, cv2.BORDER_CONSTANT, value=pad)


def denoise(rgb: np.ndarray) -> np.ndarray:
    """Mild non-local-means denoising (h=3) so fine logo strokes survive."""
    return cv2.fastNlMeansDenoisingColored(rgb, None, 3, 3, 7, 21)


def enhance_contrast(rgb: np.ndarray) -> np.ndarray:
    """Cautious CLAHE on the L channel only (used for the processing-lab preview)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def prepare(data: bytes, size: int = CANVAS, use_denoise: bool = False) -> tuple[Decoded, np.ndarray]:
    """bytes -> (decoded original, letterboxed canvas). The one entry point for pixels."""
    dec = decode_image(data)
    canvas = letterbox(dec.rgb, size)
    return dec, denoise(canvas) if use_denoise else canvas


def input_checks(dec: Decoded, canvas: np.ndarray, blur_floor: float | None = None) -> tuple[list, list]:
    """Input-suitability filter. Returns (blocking reasons, warnings) as {code, message} dicts.

    This is a heuristic gate, not a trained logo detector: it stops inputs the model
    cannot meaningfully score from receiving a confident verdict.
    """
    block, warn = [], []
    short, long_ = min(dec.width, dec.height), max(dec.width, dec.height)
    gray = to_gray(canvas)
    if short < MIN_SIDE:
        block.append({"code": "TOO_SMALL", "message": f"Shortest side is {short}px; at least {MIN_SIDE}px is needed."})
    if long_ / max(short, 1) > MAX_ASPECT:
        block.append({"code": "EXTREME_ASPECT_RATIO", "message": "Aspect ratio is too extreme for a logo crop."})
    if float(gray.std()) < 3.0:
        block.append({"code": "BLANK_IMAGE", "message": "The image is essentially a single flat colour."})
    if blur_floor is not None and laplacian_variance(gray) < blur_floor:
        block.append({"code": "TOO_BLURRY", "message": "The image is blurrier than any training image."})
    if dec.had_alpha:
        warn.append({"code": "TRANSPARENCY_FLATTENED", "message": "Transparent background was composited onto white."})
    if dec.width != dec.height:
        warn.append({"code": "LETTERBOXED", "message": "Non-square image was padded to a square; all training images are square."})
    if dec.exif_rotated:
        warn.append({"code": "EXIF_ROTATED", "message": "Image was rotated according to its EXIF orientation tag."})
    if short < 56:
        warn.append({"code": "LOW_RESOLUTION", "message": "Very low resolution; upscaling blur can resemble the dataset's rescaled fakes."})
    return block, warn

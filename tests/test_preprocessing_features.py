import io

import numpy as np
import pytest
from PIL import Image

from conftest import png_bytes, rotate_black, synthetic_logo
from ml.features import FEATURE_NAMES, GROUPS, diagnostics, extract
from ml.preprocessing import CANVAS, ImageRejected, decode_image, input_checks, letterbox, prepare


def _encode(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_decodes_supported_formats(fmt):
    dec = decode_image(_encode(Image.new("RGB", (40, 30), (10, 200, 30)), fmt))
    assert dec.rgb.shape == (30, 40, 3) and dec.rgb.dtype == np.uint8


@pytest.mark.parametrize(
    "data,code",
    [(b"", "EMPTY_FILE"), (b"hello world, not an image", "UNSUPPORTED_TYPE"), (b"\x89PNG\r\n\x1a\n" + b"\x00" * 50, "CORRUPT_IMAGE"), (b"GIF89a" + b"\x00" * 20, "UNSUPPORTED_TYPE")],
)
def test_rejects_bad_bytes(data, code):
    with pytest.raises(ImageRejected) as e:
        decode_image(data)
    assert e.value.code == code


def test_rejects_decompression_bomb_before_decoding():
    bomb = _encode(Image.new("L", (5000, 4000)), "PNG")  # 20 MP of zeros compresses to a few KB
    assert len(bomb) < 200_000
    with pytest.raises(ImageRejected) as e:
        decode_image(bomb)
    assert e.value.code == "TOO_MANY_PIXELS"


def test_rejects_oversized_file():
    with pytest.raises(ImageRejected) as e:
        decode_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * (6 * 2**20))
    assert e.value.code == "FILE_TOO_LARGE"


def test_alpha_is_composited_on_white():
    rgba = Image.new("RGBA", (20, 20), (255, 0, 0, 0))
    dec = decode_image(_encode(rgba, "PNG"))
    assert dec.had_alpha and (dec.rgb == 255).all()


def test_exif_orientation_is_applied():
    img = Image.new("RGB", (40, 20), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW
    dec = decode_image(_encode(img, "JPEG", exif=exif))
    assert dec.exif_rotated and (dec.width, dec.height) == (20, 40)


def test_letterbox_is_square_and_pads_with_border_colour_not_black():
    img = np.full((40, 100, 3), 255, np.uint8)
    out = letterbox(img, CANVAS)
    assert out.shape == (CANVAS, CANVAS, 3)
    assert out[0, 0].tolist() == [255, 255, 255]  # black padding would mimic rotated fakes


def test_input_checks_flag_blank_tiny_and_extreme_aspect():
    blank = decode_image(png_bytes(np.full((64, 64, 3), 128, np.uint8)))
    block, _ = input_checks(blank, letterbox(blank.rgb))
    assert {b["code"] for b in block} == {"BLANK_IMAGE"}
    tiny = decode_image(png_bytes(np.random.default_rng(0).integers(0, 255, (10, 10, 3), dtype=np.uint8)))
    assert "TOO_SMALL" in {b["code"] for b in input_checks(tiny, letterbox(tiny.rgb))[0]}
    wide = decode_image(png_bytes(np.random.default_rng(0).integers(0, 255, (30, 200, 3), dtype=np.uint8)))
    codes = {b["code"] for b in input_checks(wide, letterbox(wide.rgb))[0]}
    assert "EXTREME_ASPECT_RATIO" in codes


def test_feature_vector_shape_names_and_determinism():
    rgb = synthetic_logo(np.random.default_rng(1))
    canvas = letterbox(rgb)
    v1, v2 = extract(canvas), extract(canvas.copy())
    assert v1.shape == (len(FEATURE_NAMES),) and np.isfinite(v1).all()
    # SIMD reductions may differ in the last float32 bits with buffer alignment (seen on
    # Linux CI), so features are compared to tolerance; pixels are compared exactly below.
    np.testing.assert_allclose(v1, v2, rtol=1e-5, atol=1e-6)
    assert sum(len(c) for c in GROUPS.values()) == len(FEATURE_NAMES)


def test_training_and_serving_preprocessing_are_identical():
    data = png_bytes(synthetic_logo(np.random.default_rng(2)))
    _, canvas = prepare(data)
    serving_canvas = letterbox(decode_image(data).rgb)
    assert canvas.dtype == np.uint8 and np.array_equal(canvas, serving_canvas)  # identical model input pixels
    np.testing.assert_allclose(extract(canvas), extract(serving_canvas), rtol=1e-5, atol=1e-6)


def test_rotation_with_black_fill_darkens_corners():
    rgb = synthetic_logo(np.random.default_rng(3))
    assert diagnostics(letterbox(rgb))["corner_darkness"] > 200
    assert diagnostics(letterbox(rotate_black(rgb)))["corner_darkness"] < 20

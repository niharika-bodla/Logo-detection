"""SYNTHETIC robustness set + no-logo distractors (python -m ml.robustness).

Benign transformations are applied to TEST-split images and run through the full
inference pipeline (input gate + model + abstention). This measures stability and
shortcut reliance; it is not evidence of real-world counterfeit detection.
"""

from __future__ import annotations

import json
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from ml import config
from ml.infer import Registry, analyze
from ml.preprocessing import decode_image


def _png(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def _jpeg(rgb: np.ndarray, q: int) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def _rotate(rgb, angle, border):
    h, w = rgb.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(rgb, m, (w, h), borderMode=border, borderValue=(0, 0, 0))


def _perspective(rgb, rng):
    h, w = rgb.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src + rng.uniform(-0.06, 0.06, (4, 2)) * [w, h]).astype(np.float32)
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)


def _clutter(rgb, rng):
    h, w = rgb.shape[:2]
    bg = cv2.GaussianBlur(rng.integers(0, 256, (int(h * 1.6), int(w * 1.6), 3), dtype=np.uint8), (0, 0), 3)
    y, x = (bg.shape[0] - h) // 2, (bg.shape[1] - w) // 2
    bg[y : y + h, x : x + w] = rgb
    return bg


def _transparent(rgb):
    corners = np.array([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], dtype=float)
    bg = np.median(corners, axis=0)
    alpha = np.where(np.abs(rgb.astype(float) - bg).sum(-1) < 30, 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])
    return cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))[1].tobytes()


TRANSFORMS = {
    "identity": lambda rgb, rng: _png(rgb),
    "brightness_plus_25pct": lambda rgb, rng: _png(np.clip(rgb * 1.25, 0, 255).astype(np.uint8)),
    "brightness_minus_25pct": lambda rgb, rng: _png(np.clip(rgb * 0.75, 0, 255).astype(np.uint8)),
    "jpeg_quality_30": lambda rgb, rng: _jpeg(rgb, 30),
    "resolution_halved_then_restored": lambda rgb, rng: _png(
        cv2.resize(cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    ),
    "grayscale": lambda rgb, rng: _png(cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)),
    "rotate_5_replicate_border": lambda rgb, rng: _png(_rotate(rgb, 5, cv2.BORDER_REPLICATE)),
    "rotate_15_replicate_border": lambda rgb, rng: _png(_rotate(rgb, 15, cv2.BORDER_REPLICATE)),
    "rotate_30_replicate_border": lambda rgb, rng: _png(_rotate(rgb, 30, cv2.BORDER_REPLICATE)),
    "rotate_30_black_border_like_generator": lambda rgb, rng: _png(_rotate(rgb, 30, cv2.BORDER_CONSTANT)),
    "perspective_mild": lambda rgb, rng: _png(_perspective(rgb, rng)),
    "background_clutter": lambda rgb, rng: _png(_clutter(rgb, rng)),
    "transparent_background_png": lambda rgb, rng: _transparent(rgb),
}


def distractors(rng) -> list[tuple[str, bytes]]:
    from sklearn.datasets import load_sample_images

    out = []
    for img in load_sample_images().images:
        out.append(("natural_photo_full", _jpeg(img, 90)))
        for _ in range(6):
            y, x = rng.integers(0, img.shape[0] - 160), rng.integers(0, img.shape[1] - 160)
            out.append(("natural_photo_crop", _png(np.ascontiguousarray(img[y : y + 160, x : x + 160]))))
    for _ in range(4):
        out.append(("uniform_noise", _png(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8))))
    for _ in range(4):
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, 128)[None, :, None]
        out.append(("smooth_gradient", _png(np.repeat((a + (b - a) * t).astype(np.uint8), 128, axis=0))))
    for _ in range(3):
        out.append(("solid_colour", _png(np.full((96, 96, 3), rng.integers(0, 256, 3), dtype=np.uint8))))
    for _ in range(2):
        board = ((np.indices((128, 128)) // 8).sum(0) % 2 * 255).astype(np.uint8)
        out.append(("checkerboard", _png(np.dstack([board] * 3))))
    for word in ("SALE", "Hello", "ACME"):
        canvas = np.full((70, 70, 3), 255, np.uint8)
        cv2.putText(canvas, word, (4, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (int(rng.integers(0, 200)), 30, 90), 2, cv2.LINE_AA)
        out.append(("plain_text_on_white", _png(canvas)))
    return out


def _tally(results: list[dict]) -> dict:
    c = Counter(r["verdict"] for r in results)
    reasons = Counter(b["code"] for r in results for b in r["inconclusive_reasons"])
    n = len(results)
    return {
        "n": n,
        "real_like_rate": round(c["REAL_LIKE"] / n, 4),
        "fake_like_rate": round(c["FAKE_LIKE"] / n, 4),
        "inconclusive_rate": round(c["INCONCLUSIVE"] / n, 4),
        "inconclusive_reasons": dict(reasons),
        "mean_p_fake_when_model_ran": None
        if not any(r["probabilities"] for r in results)
        else round(float(np.mean([r["probabilities"]["fake"] for r in results if r["probabilities"]])), 4),
    }


def evaluate_model(registry: Registry, model_id: str, test: pd.DataFrame) -> dict:
    rng = np.random.default_rng(config.SEED)  # identical perturbations for every model
    images = {lab: [decode_image((config.DATASET_DIR / p).read_bytes()).rgb for p in test.loc[test.label == lab, "rel_path"]] for lab in config.CLASSES}
    out = {"transforms": {}, "distractors": {}}
    for name, fn in TRANSFORMS.items():
        out["transforms"][name] = {lab: _tally([analyze(fn(rgb, rng), registry, model_id, explain=False) for rgb in imgs]) for lab, imgs in images.items()}
    by_kind: dict[str, list] = {}
    for kind, data in distractors(rng):
        by_kind.setdefault(kind, []).append(analyze(data, registry, model_id, explain=False))
    out["distractors"] = {k: _tally(v) for k, v in by_kind.items()}
    return out


def figure(results: dict, path):
    from ml import viz

    plt = viz.plt
    names = list(TRANSFORMS)
    models = list(results["models"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.36 * len(names) + 1.2), sharey=True)
    h = 0.8 / len(models)
    for ax, key, title in ((axes[0], "fake_like_rate", "Genuine test logos flagged fake-like"), (axes[1], "inconclusive_rate", "Genuine test logos marked inconclusive")):
        for j, m in enumerate(models):
            vals = [results["models"][m]["transforms"][t]["real"][key] for t in names]
            ax.barh(np.arange(len(names)) + j * h, vals, height=h * 0.9, color=viz.SERIES[j], label=results["display_names"][m])
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(names)) + h * (len(models) - 1) / 2, [n.replace("_", " ") for n in names])
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=len(models), fontsize=8)
    fig.suptitle("Synthetic robustness set (test split, n=41 genuine per transform)", x=0.01, y=1.02, ha="left", fontsize=10, color=viz.INK)
    viz.save(fig, path)


def unseen_design_probe(registry: Registry, model_ids: list[str]) -> dict:
    """A logo design no model has seen (docs/images/fictional_logo_*.png, drawn for this
    project), upright and with the generator's 30-degree black-corner rotation, at its native
    256 px and at the dataset's 70 px. Anecdotal (4 images) but reproducible."""
    out = {}
    for name in ("upright", "rotated30_black"):
        img = cv2.imread(str(config.ROOT / "docs" / "images" / f"fictional_logo_{name}.png"))
        for size in (256, 70):
            data = cv2.imencode(".png", img if size == 256 else cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))[1].tobytes()
            out[f"{name}@{size}px"] = {
                m: {"verdict": (r := analyze(data, registry, m, explain=False))["verdict"], "p_fake": None if not r["probabilities"] else r["probabilities"]["fake"]}
                for m in model_ids
            }
    return {"expected": {"upright": "REAL_LIKE", "rotated30_black": "FAKE_LIKE"}, "results": out}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-only", action="store_true", help="only (re)compute the unseen-design probe in robustness.json")
    args = ap.parse_args()
    registry = Registry()
    if not registry.ready:
        raise SystemExit("No serving model / input gate available.")
    if args.probe_only:
        path = config.REPORTS_DIR / "robustness.json"
        results = json.loads(path.read_text())
        results["unseen_design_probe"] = unseen_design_probe(registry, list(results["models"]))
        path.write_text(json.dumps(results, indent=2))
        for k, v in results["unseen_design_probe"]["results"].items():
            print(k, {m: (x["verdict"], x["p_fake"]) for m, x in v.items()})
        return
    comparison = json.loads((config.REPORTS_DIR / "model_comparison.json").read_text())
    rows = comparison["table"]
    pick = [registry.default_id]
    for fam in ("classical", "transfer", "cnn"):
        cands = [r for r in rows if r["family"] == fam and not r["model_id"].startswith("dummy") and r["model_id"] in registry.reports]
        if cands and cands[0]["model_id"] not in pick:
            pick.append(cands[0]["model_id"])
    split = pd.read_csv(config.SPLIT_CSV)
    test = split[split.split == "test"]
    results = {
        "note": "SYNTHETIC robustness experiment on test-split images and generated/sample distractors; not a measure of real counterfeit detection.",
        "display_names": {m: registry.reports[m]["display_name"] for m in pick},
        "models": {m: evaluate_model(registry, m, test) for m in pick},
        "unseen_design_probe": unseen_design_probe(registry, pick),
    }
    (config.REPORTS_DIR / "robustness.json").write_text(json.dumps(results, indent=2))
    figure(results, config.FIGURES_DIR / "robustness.png")
    for m, r in results["models"].items():
        print(f"robustness [{m}]")
        for t, v in r["transforms"].items():
            print(f"   {t:40s} genuine: fake-like {v['real']['fake_like_rate']:.2f} inconclusive {v['real']['inconclusive_rate']:.2f} | fakes: fake-like {v['fake']['fake_like_rate']:.2f}")
        for k, v in r["distractors"].items():
            print(f"   distractor {k:22s} n={v['n']:2d} inconclusive {v['inconclusive_rate']:.2f} reasons {v['inconclusive_reasons']}")


if __name__ == "__main__":
    main()

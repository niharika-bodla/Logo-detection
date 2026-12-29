"""Manifest, integrity / duplicate / leakage audit and EDA for the Kaggle
"Fake/Real Logo Detection Dataset" (prosperchuks, version 5).

Label semantics are verified, not assumed:
  * file_mapping.csv (shipped inside the dataset) gives Label in {Genuine, Fake}.
  * The upstream generator (github.com/ProsperChuks/logo-data-scraping-processing,
    fake_logo_gen.py) makes every Fake by transforming a Genuine image: a 30-degree
    cv2.warpAffine rotation at the same size (black corners) and a 0.8x cv2.resize
    saved with the prefix "scal_". Each genuine image and its two derivatives form
    one derivation group that must never be split across partitions.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from ml import config
from ml.features import _edges, colorfulness, corner_darkness
from ml.preprocessing import ImageRejected, decode_image, letterbox, to_gray

FOLDER_LABEL = {"output": "Genuine", "genLogoOutput": "Fake"}
LABEL_MAP = {"Genuine": "real", "Fake": "fake"}
# Two images are near-duplicates when BOTH perceptual hashes are this close (of 64 bits).
NEAR_DUP_PHASH, NEAR_DUP_DHASH = 10, 10


def phash(gray: np.ndarray) -> str:
    """64-bit DCT perceptual hash (hex)."""
    g = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(g)[:8, :8].ravel()
    return np.packbits(low > np.median(low[1:])).tobytes().hex()


def dhash(gray: np.ndarray) -> str:
    """64-bit difference hash (hex)."""
    g = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel()).tobytes().hex()


def hamming_matrix(hex_hashes) -> np.ndarray:
    bits = np.unpackbits(np.array([np.frombuffer(bytes.fromhex(h), np.uint8) for h in hex_hashes]), axis=1)
    bits = bits.astype(np.int32)
    return bits @ (1 - bits).T + (1 - bits) @ bits.T


def build_manifest(dataset_dir: Path = config.DATASET_DIR) -> pd.DataFrame:
    mapping = pd.read_csv(dataset_dir / "file_mapping.csv", encoding_errors="replace")
    mapping["rel_path"] = mapping["Filename"].str.replace("\\", "/", regex=False)
    listed = mapping.drop_duplicates("rel_path").set_index("rel_path")
    files = sorted(
        p
        for top in FOLDER_LABEL
        for p in (dataset_dir / top).rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    rows = []
    for i, path in enumerate(files):
        rel = path.relative_to(dataset_dir).as_posix()
        top, brand_folder, name = rel.split("/")
        data = path.read_bytes()
        src = listed.loc[rel] if rel in listed.index else None
        label_source = None if src is None else str(src["Label"])
        stem = name[5:] if name.startswith("scal_") else name
        row = {
            "image_id": f"kfr-{i:04d}",
            "dataset_id": config.DATASET_ID,
            "original_filename": name,
            "rel_path": rel,
            "sha256": hashlib.sha256(data).hexdigest(),
            "file_bytes": len(data),
            "brand": brand_folder if src is None else str(src["Brand Name"]),
            "brand_folder": brand_folder,
            "label_source": label_source,
            "label": LABEL_MAP.get(label_source),
            "folder_label_agrees": label_source == FOLDER_LABEL[top],
            "fake_type": "none" if top == "output" else ("scale_0.8" if name.startswith("scal_") else "rotate_30"),
            "source_id": f"{brand_folder}/{Path(stem).stem}",
            "has_tagline": src is not None and isinstance(src.get("Tagline"), str),
        }
        try:
            with Image.open(io.BytesIO(data)) as im:
                row.update(format=im.format, mode=im.mode, channels=len(im.getbands()), has_exif=len(im.getexif()) > 0)
            dec = decode_image(data)
            canvas = letterbox(dec.rgb)
            gray = to_gray(canvas)
            edges = _edges(gray)
            row.update(
                width=dec.width,
                height=dec.height,
                has_alpha=dec.had_alpha,
                phash=phash(gray),
                dhash=dhash(gray),
                gray_mean=round(float(gray.mean()), 2),
                corner_darkness=round(corner_darkness(canvas), 2),
                edge_density=round(float(edges[0]), 5),
                log_laplacian_var=round(float(edges[4]), 4),
                colorfulness=round(colorfulness(canvas), 3),
                validation_status="ok" if label_source in LABEL_MAP else "unlisted_in_file_mapping",
            )
        except (ImageRejected, OSError) as exc:
            row["validation_status"] = f"corrupt:{getattr(exc, 'code', type(exc).__name__)}"
        rows.append(row)
    return pd.DataFrame(rows)


def _union_find_groups(ids: list[str], links: list[tuple[int, int]]) -> list[str]:
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in links:
        parent[find(a)] = find(b)
    # Name each final group after its alphabetically-first member for stable ids.
    root_name = {}
    for i in sorted(range(len(ids)), key=lambda k: ids[k]):
        root_name.setdefault(find(i), ids[i])
    return [root_name[find(i)] for i in range(len(ids))]


def assign_groups(manifest: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Group each genuine image with its derived fakes, then merge derivation groups whose
    genuine sources are near-duplicates (pHash AND dHash close), so no visual near-copy
    can leak across splits.

    Near-duplicates are searched among genuine sources only: every fake is already tied to
    its source, and rotated fakes of unrelated logos match each other through their shared
    black corners (artifact similarity), which would otherwise chain unrelated brands."""
    ok = manifest[manifest["validation_status"] == "ok"].reset_index(drop=True)
    dp, dd = hamming_matrix(ok["phash"]), hamming_matrix(ok["dhash"])
    near = np.triu((dp <= NEAR_DUP_PHASH) & (dd <= NEAR_DUP_DHASH), k=1)
    src = ok["source_id"].to_numpy()
    kind = ok["fake_type"].to_numpy()
    same_source = src[:, None] == src[None, :]
    pairs = [(int(a), int(b)) for a, b in np.argwhere(near) if not same_source[a, b]]
    cross = [(a, b) for a, b in pairs if kind[a] == kind[b] == "none"]
    rotated_only = [(a, b) for a, b in pairs if kind[a] == kind[b] == "rotate_30"]
    brand = ok["brand"].to_numpy()
    first_of_source = {}
    links = [(first_of_source.setdefault(s, i), i) for i, s in enumerate(src)]
    ok["group_id"] = _union_find_groups(list(src), links + cross)

    def pair_rows(idx_pairs, limit=40):
        return [
            {"a": ok.at[a, "rel_path"], "b": ok.at[b, "rel_path"], "phash_dist": int(dp[a, b]), "dhash_dist": int(dd[a, b])}
            for a, b in idx_pairs[:limit]
        ]

    # Distance distributions that justify the thresholds and confirm derivations.
    genuine = ok.index[ok["fake_type"] == "none"]
    by_src_type = {(s, t): i for i, (s, t) in enumerate(zip(ok["source_id"], ok["fake_type"]))}
    to_scaled = [dp[i, by_src_type[(src[i], "scale_0.8")]] for i in genuine if (src[i], "scale_0.8") in by_src_type]
    to_rotated = [dp[i, by_src_type[(src[i], "rotate_30")]] for i in genuine if (src[i], "rotate_30") in by_src_type]
    unrelated = dp[np.triu(~same_source, k=1)]
    groups = ok.groupby("group_id")
    report = {
        "thresholds": {"phash_max": NEAR_DUP_PHASH, "dhash_max": NEAR_DUP_DHASH, "bits": 64},
        "hash_matches_across_sources_any_type": len(pairs),
        "genuine_near_duplicate_pairs": len(cross),
        "genuine_near_duplicate_pairs_cross_brand": int(sum(brand[a] != brand[b] for a, b in cross)),
        "genuine_near_duplicate_examples": pair_rows(cross),
        "rotated_fake_matches_excluded_as_corner_artifact": len(rotated_only),
        "phash_distance_genuine_to_own_scaled_fake": _describe(to_scaled),
        "phash_distance_genuine_to_own_rotated_fake": _describe(to_rotated),
        "phash_distance_unrelated_pairs": _describe(unrelated),
        "n_derivation_groups": int(ok["source_id"].nunique()),
        "n_final_groups": int(ok["group_id"].nunique()),
        "group_size_distribution": {str(k): int(v) for k, v in groups.size().value_counts().sort_index().items()},
        "groups_merged_by_near_duplicates": int(ok["source_id"].nunique() - ok["group_id"].nunique()),
    }
    out = manifest.merge(ok[["image_id", "group_id"]], on="image_id", how="left")
    return out, report


def _describe(values) -> dict:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"n": 0}
    q = np.percentile(v, [0, 5, 50, 95, 100])
    return {"n": int(v.size), "min": q[0], "p5": q[1], "median": q[2], "p95": q[3], "max": q[4], "mean": round(float(v.mean()), 3)}


def shortcut_probes(manifest: pd.DataFrame) -> dict:
    """How far can trivial non-content cues go? Group-aware 5-fold CV on the whole
    dataset. High scores mean the benchmark is partly solvable without 'seeing' logos."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    ok = manifest[manifest["validation_status"] == "ok"]
    y = (ok["label"] == "fake").astype(int).to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    probes = {
        "metadata_width_height_bytes": ["width", "height", "file_bytes"],
        "corner_darkness_only": ["corner_darkness"],
        "metadata_plus_corner_darkness": ["width", "height", "file_bytes", "corner_darkness"],
    }
    out = {}
    for name, cols in probes.items():
        X = ok[cols].to_numpy(dtype=float)
        for model_name, model in {
            "decision_tree_depth3": DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=config.SEED),
            "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        }.items():
            s = cross_validate(model, X, y, groups=ok["group_id"], cv=cv, scoring=["accuracy", "balanced_accuracy", "f1_macro"])
            out[f"{name}/{model_name}"] = {
                k.replace("test_", ""): {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4)}
                for k, v in s.items()
                if k.startswith("test_")
            }
    return out


def audit(manifest: pd.DataFrame, dataset_dir: Path = config.DATASET_DIR) -> tuple[pd.DataFrame, dict]:
    manifest, dup_report = assign_groups(manifest)
    ok = manifest[manifest["validation_status"] == "ok"]
    mapping = pd.read_csv(dataset_dir / "file_mapping.csv", encoding_errors="replace")
    mapped_paths = set(mapping["Filename"].str.replace("\\", "/", regex=False))
    exact = manifest.groupby("sha256")["rel_path"].apply(list)
    exact = exact[exact.map(len) > 1]
    exact_cross_label = [paths for h, paths in exact.items() if manifest.loc[manifest.sha256 == h, "label"].nunique() > 1]
    logos_txt = [s.strip() for s in (dataset_dir / "Logos.txt").read_text(encoding="utf-8", errors="replace").splitlines() if s.strip()]
    size_table = ok.groupby(["fake_type", "width", "height"]).size().reset_index(name="count")
    per_brand = ok.groupby(["brand", "label"]).size().unstack(fill_value=0)
    numeric = ["corner_darkness", "edge_density", "log_laplacian_var", "colorfulness", "gray_mean", "file_bytes"]
    report = {
        "dataset_id": config.DATASET_ID,
        "n_files": int(len(manifest)),
        "n_valid": int(len(ok)),
        "validation_status_counts": manifest["validation_status"].value_counts().to_dict(),
        "file_mapping_rows": int(len(mapping)),
        "file_mapping_duplicate_rows": int(mapping.duplicated("Filename").sum()),
        "file_mapping_paths_without_file": sorted(mapped_paths - set(manifest["rel_path"])),
        "folder_label_disagreements": int((~manifest["folder_label_agrees"]).sum()),
        "brand_name_differs_from_folder": manifest.loc[manifest.brand != manifest.brand_folder, ["brand", "brand_folder"]]
        .drop_duplicates()
        .to_dict("records"),
        "label_mapping": {"Genuine": "real", "Fake": "fake", "positive_class": "fake"},
        "class_counts": ok["label"].value_counts().to_dict(),
        "fake_type_counts": ok["fake_type"].value_counts().to_dict(),
        "imbalance_ratio_fake_to_real": round(float((ok.label == "fake").sum() / max((ok.label == "real").sum(), 1)), 3),
        "n_brands": int(ok["brand"].nunique()),
        "images_per_brand": _describe(ok.groupby("brand").size()),
        "genuine_images_per_brand": _describe(per_brand.get("real", pd.Series(dtype=float))),
        "formats": ok["format"].value_counts().to_dict(),
        "modes": ok["mode"].value_counts().to_dict(),
        "with_alpha": int(ok["has_alpha"].sum()),
        "with_exif": int(ok["has_exif"].sum()),
        "with_tagline_text": int(manifest["has_tagline"].sum()),
        "sizes_by_fake_type": size_table.to_dict("records"),
        "aspect_ratios": (ok["width"] / ok["height"]).round(3).value_counts().to_dict(),
        "exact_duplicate_sets": [list(p) for p in exact.tolist()],
        "exact_duplicates_across_labels": exact_cross_label,
        "duplicates": dup_report,
        "per_fake_type_stats": {
            t: {c: _describe(g[c]) for c in numeric} for t, g in ok.groupby("fake_type")
        },
        "shortcut_probes_group_cv": shortcut_probes(manifest),
        "logos_txt": {"entries": len(logos_txt), "unique": len(set(logos_txt)), "repeated": sorted({s for s in logos_txt if logos_txt.count(s) > 1})},
        "notes": [
            "Fake images are synthetic transforms of the Genuine images (upstream fake_logo_gen.py): 30-degree rotation with black fill and 0.8x downscale.",
            "Scaled fakes are 56x56 while every genuine image is 70x70: raw image size alone identifies half of the fake class.",
            "Taglines in file_mapping.csv are text metadata (synonym-perturbed for fakes); they are not used by any image model.",
            "Labels come from the dataset author's generation process; no independent verification of 'genuine' logo provenance exists.",
        ],
    }
    return manifest, report


def eda_figures(manifest: pd.DataFrame, report: dict, out_dir: Path = config.FIGURES_DIR, dataset_dir: Path = config.DATASET_DIR):
    from ml import viz

    plt = viz.plt
    ok = manifest[manifest["validation_status"] == "ok"]
    order = [("none", "Genuine (real)"), ("rotate_30", "Fake: rotated 30°"), ("scale_0.8", "Fake: rescaled 0.8×")]
    colors = {"none": viz.SERIES[0], "rotate_30": viz.SERIES[1], "scale_0.8": viz.SERIES[2]}

    fig, ax = plt.subplots(figsize=(6, 2.2))
    counts = [int((ok.fake_type == t).sum()) for t, _ in order]
    ax.barh([lbl for _, lbl in order][::-1], counts[::-1], color=[colors[t] for t, _ in order][::-1], height=0.55)
    for y, c in enumerate(counts[::-1]):
        ax.text(c + 4, y, str(c), va="center", color=viz.INK2)
    ax.set_title("Images per class and generation type")
    ax.set_xlabel("images")
    ax.grid(axis="y", visible=False)
    viz.save(fig, out_dir / "class_composition.png")

    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, (col, title) in zip(
        axes,
        [
            ("corner_darkness", "Corner grey level (0 = black)"),
            ("log_laplacian_var", "Sharpness, log Laplacian var."),
            ("edge_density", "Canny edge density"),
            ("colorfulness", "Colourfulness"),
        ],
    ):
        bins = np.histogram_bin_edges(ok[col], bins=24)
        # Rescaled fakes share the genuine pixels, so draw them wider underneath.
        for t, lbl in order[::-1]:
            ax.hist(ok.loc[ok.fake_type == t, col], bins=bins, histtype="step", linewidth=3.5 if t == "scale_0.8" else 2, color=colors[t], label=lbl)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("images" if ax is axes[0] else "")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0, -0.25), ncol=3)
    axes[0].text(128, axes[0].get_ylim()[1] * 0.6, "genuine and rescaled\noverlap here", fontsize=7, color=viz.INK2, ha="center")
    fig.suptitle("Feature distributions on the 128 px canvas, by generation type", x=0.01, y=1.08, ha="left", fontsize=10, color=viz.INK)
    viz.save(fig, out_dir / "feature_distributions.png")

    fig, ax = plt.subplots(figsize=(6, 2.6))
    gm = ok.set_index(["source_id", "fake_type"])["phash"]
    genuine = ok[ok.fake_type == "none"]
    series = {
        "genuine → own rescaled fake": [_hd(gm.get((s, "none")), gm.get((s, "scale_0.8"))) for s in genuine.source_id],
        "genuine → own rotated fake": [_hd(gm.get((s, "none")), gm.get((s, "rotate_30"))) for s in genuine.source_id],
    }
    rng = np.random.default_rng(config.SEED)
    a, b = rng.integers(0, len(ok), 3000), rng.integers(0, len(ok), 3000)
    keep = ok.source_id.to_numpy()[a] != ok.source_id.to_numpy()[b]
    series["unrelated pairs (sample)"] = [_hd(ok.phash.iloc[i], ok.phash.iloc[j]) for i, j in zip(a[keep], b[keep])]
    bins = np.arange(0, 66, 2)
    for (lbl, vals), c in zip(series.items(), viz.SERIES):
        vals = [v for v in vals if v is not None]
        ax.hist(vals, bins=bins, histtype="step", linewidth=2, color=c, label=lbl, density=True)
    ax.axvline(NEAR_DUP_PHASH, color=viz.MUTED, linewidth=1)
    ax.text(NEAR_DUP_PHASH + 1, ax.get_ylim()[1] * 0.9, f"near-duplicate threshold ≤ {NEAR_DUP_PHASH}", color=viz.INK2, fontsize=8)
    ax.set_xlabel("pHash Hamming distance (64 bits)")
    ax.set_ylabel("density")
    ax.set_title("Perceptual-hash distances confirm the derivation structure")
    ax.legend(loc="upper right", fontsize=8)
    viz.save(fig, out_dir / "phash_distances.png")

    # Thumbnails contain trademark logos: written locally, git-ignored (samples*.png).
    brands = sorted(ok.brand_folder.unique())[:12]
    fig, axes = plt.subplots(len(brands), 3, figsize=(3.6, 1.25 * len(brands)))
    for r, brand in enumerate(brands):
        sub = ok[(ok.brand_folder == brand)]
        src_id = sorted(sub.source_id.unique())[0]
        for c, (t, lbl) in enumerate(order):
            ax = axes[r, c]
            ax.axis("off")
            row = sub[(sub.source_id == src_id) & (sub.fake_type == t)]
            if len(row):
                ax.imshow(Image.open(dataset_dir / row.rel_path.iloc[0]).convert("RGB"))
            if r == 0:
                ax.set_title(lbl.split(":")[-1].strip(), fontsize=7)
    viz.save(fig, out_dir / "samples_derivation_groups.png")


def _hd(a, b):
    if a is None or b is None:
        return None
    return int(np.unpackbits(np.frombuffer(bytes.fromhex(a), np.uint8) ^ np.frombuffer(bytes.fromhex(b), np.uint8)).sum())

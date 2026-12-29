"""Leakage-safe, reproducible splits.

* main: ~70/15/15 train/val/test assigned per group_id, so a genuine image, its two
  derived fakes and any near-duplicate genuine sources always share one partition.
  Every derivation group is 1 real : 2 fake, so grouping also preserves class ratio.
* brand folds: 5 folds by brand for the separate unseen-brand experiment.

Run: python -m ml.split
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml import config
from ml.audit import NEAR_DUP_DHASH, NEAR_DUP_PHASH, hamming_matrix

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
COLUMNS = ["image_id", "rel_path", "label", "fake_type", "brand", "source_id", "group_id"]


def main_split(manifest: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    ok = manifest[manifest["validation_status"] == "ok"]
    sizes = ok.groupby("group_id").size()
    order = sizes.index.to_numpy()[np.random.default_rng(seed).permutation(len(sizes))]
    train_end, val_end = FRACTIONS["train"] * len(ok), (FRACTIONS["train"] + FRACTIONS["val"]) * len(ok)
    assign, seen = {}, 0
    for g in order:
        assign[g] = "train" if seen < train_end else "val" if seen < val_end else "test"
        seen += sizes[g]
    out = ok[COLUMNS].copy()
    out["split"] = out["group_id"].map(assign)
    return out.reset_index(drop=True)


def brand_folds(manifest: pd.DataFrame, k: int = 5, seed: int = config.SEED) -> pd.DataFrame:
    ok = manifest[manifest["validation_status"] == "ok"]
    brands = np.array(sorted(ok["brand"].unique()))
    brands = brands[np.random.default_rng(seed).permutation(len(brands))]
    fold_of = {b: i % k for i, b in enumerate(brands)}
    out = ok[COLUMNS].copy()
    out["brand_fold"] = out["brand"].map(fold_of)
    return out.reset_index(drop=True)


def leakage_checks(split: pd.DataFrame, manifest: pd.DataFrame, part_col: str = "split") -> dict:
    m = split.merge(manifest[["image_id", "sha256", "phash", "dhash"]], on="image_id")
    groups_spanning = int((m.groupby("group_id")[part_col].nunique() > 1).sum())
    sha_spanning = int((m.groupby("sha256")[part_col].nunique() > 1).sum())
    sources_spanning = int((m.groupby("source_id")[part_col].nunique() > 1).sum())
    g = m[m["fake_type"] == "none"].reset_index(drop=True)
    near = (hamming_matrix(g["phash"]) <= NEAR_DUP_PHASH) & (hamming_matrix(g["dhash"]) <= NEAR_DUP_DHASH)
    parts = g[part_col].to_numpy()
    cross_near = int(np.triu(near & (parts[:, None] != parts[None, :]), k=1).sum())
    return {
        "groups_spanning_partitions": groups_spanning,
        "derivation_sources_spanning_partitions": sources_spanning,
        "exact_hashes_spanning_partitions": sha_spanning,
        "genuine_near_duplicate_pairs_across_partitions": cross_near,
        "passed": groups_spanning == sources_spanning == sha_spanning == cross_near == 0,
    }


def summarize(split: pd.DataFrame, part_col: str) -> dict:
    table = split.groupby([part_col, "fake_type"]).size().unstack(fill_value=0)
    return {
        str(p): {
            "images": int((split[part_col] == p).sum()),
            "real": int(((split[part_col] == p) & (split.label == "real")).sum()),
            "fake": int(((split[part_col] == p) & (split.label == "fake")).sum()),
            "by_fake_type": {k: int(v) for k, v in table.loc[p].items()},
            "groups": int(split.loc[split[part_col] == p, "group_id"].nunique()),
            "brands": int(split.loc[split[part_col] == p, "brand"].nunique()),
        }
        for p in sorted(split[part_col].unique(), key=str)
    }


def main() -> None:
    manifest = pd.read_csv(config.MANIFEST_CSV)
    split, folds = main_split(manifest), brand_folds(manifest)
    config.SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.SPLIT_CSV, index=False)
    folds.to_csv(config.BRAND_FOLDS_CSV, index=False)
    train_brands = set(split.loc[split.split == "train", "brand"])
    summary = {
        "seed": config.SEED,
        "fractions": FRACTIONS,
        "unit_of_assignment": "group_id (derivation group merged with near-duplicate genuine sources)",
        "main": summarize(split, "split"),
        "main_leakage_checks": leakage_checks(split, manifest, "split"),
        "test_brands_also_in_train": int(len(set(split.loc[split.split == "test", "brand"]) & train_brands)),
        "brand_folds": summarize(folds, "brand_fold"),
        "brand_fold_leakage_checks": leakage_checks(folds, manifest, "brand_fold"),
        "group_size_by_split": {
            p: {str(k): int(v) for k, v in s.groupby("group_id").size().value_counts().sort_index().items()}
            for p, s in split.groupby("split")
        },
    }
    out = config.REPORTS_DIR / "split_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    for p, s in summary["main"].items():
        print(f"{p:5s} images={s['images']:4d} real={s['real']:3d} fake={s['fake']:3d} groups={s['groups']:3d} brands={s['brands']}")
    print("main leakage checks:", summary["main_leakage_checks"])
    print("brand-fold leakage checks:", summary["brand_fold_leakage_checks"])


if __name__ == "__main__":
    main()

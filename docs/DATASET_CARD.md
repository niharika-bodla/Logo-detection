# Dataset card — Kaggle Fake/Real Logo Detection Dataset (v5)

All numbers below were measured by `scripts/build_manifest.py`, `scripts/audit_datasets.py`
and `ml/split.py` (outputs: `data/processed/manifest.csv`, `ml/reports/dataset_audit.json`,
`ml/reports/split_summary.json`).

## Identity and access

| | |
|---|---|
| Name | Fake/Real Logo Detection Dataset ("A dataset to detect Fake logos using semantic similarity") |
| Link | https://www.kaggle.com/datasets/prosperchuks/fakereal-logo-detection-dataset |
| Version | 5 (2023-05-18) |
| Licence | CC0: Public Domain per the Kaggle listing; logos remain trademarks of their owners |
| Access | Public download, no credentials needed (verified 2026-12-29); archive SHA-256 in `data/processed/download_record.json` |
| Redistribution | Not redistributed in this repository; download with `python scripts/download_datasets.py` |

## Composition

| Class (file_mapping.csv) | Folder | Images | Size | How it was made |
|---|---|---|---|---|
| Genuine → `real` | `output/<brand>/` | 275 | 70×70 | scraped by the dataset author, resized to 70×70 |
| Fake → `fake` (rotated) | `genLogoOutput/<brand>/<name>` | 275 | 70×70 | genuine image rotated 30° with `cv2.warpAffine`; uncovered corners black |
| Fake → `fake` (rescaled) | `genLogoOutput/<brand>/scal_<name>` | 275 | 56×56 | genuine image resized by 0.8 with `cv2.resize` |

* 825 images, all valid RGB JPEG, no alpha, no EXIF, all square. 63 brands, 9–15 images per
  brand (3–5 genuine). Imbalance 2 fake : 1 real.
* `file_mapping.csv` has 825 rows, no duplicates; every row matches a file and its folder.
  Columns: `Filename, Brand Name, Label, Tagline`. Taglines (813 rows) are text, synonym-
  perturbed for fakes; they are **not used** by any model.
* `Logos.txt` lists 66 scraping queries (63 unique; Fila, Pepsi, Twitter repeated).

**Label meaning.** Labels come from the dataset author's generation process
(`fake_logo_gen.py` in https://github.com/ProsperChuks/logo-data-scraping-processing).
"Fake" = a synthetic geometric transform of a genuine image. No real counterfeit logos are
included and the provenance of the "genuine" scrapes was not independently verified.

## Duplicates, groups and leakage

* Exact duplicates: 3 SHA-256 sets, all YouTube (`000003` = `000005`, and their derived
  fakes); none across labels.
* Perceptual hashes (pHash and dHash ≤ 10 of 64 bits) on genuine images: **46 near-duplicate
  pairs, all within the same brand** (0 cross-brand) — the same logo scraped several times.
* Rescaled fakes are near-copies of their source (pHash median distance 0, max 6). Rotation
  breaks the hash (median 28).
* 58 hash matches between rotated fakes of *different* sources were excluded from grouping:
  the similarity comes from the shared black corners, not logo content.
* **Groups:** 275 derivation groups (genuine + its 2 fakes) → **235 final groups** after
  merging near-duplicate sources (204 of size 3, 23 of 6, 7 of 9, 1 of 12).

## Shortcuts (measured)

| Cue (group 5-fold CV, whole dataset) | Balanced accuracy |
|---|---|
| width + height + file bytes, logistic regression | 0.958 ± 0.009 |
| width + height + file bytes, depth-3 tree | 0.955 ± 0.017 |
| corner grey level only, depth-3 tree | 0.729 ± 0.016 |
| metadata + corner grey level, logistic regression | 0.977 ± 0.011 |

Medians: file size 1,859 B genuine vs 3,897 B rotated vs 2,324 B rescaled; corner grey
level 243 genuine vs 0.1 rotated; log Laplacian variance (sharpness on the 128 px canvas)
6.26 genuine vs 5.32 rescaled. The image pipeline resizes every input to a fixed canvas,
so width/height and file size are **not** model inputs; resampling blur and black corners
remain visible in the pixels and are learnable.

## Splits (seed 42, unit = group)

| Partition | Images | Real | Fake (rotated / rescaled) | Groups | Brands |
|---|---|---|---|---|---|
| train | 579 | 193 | 386 (193 / 193) | 164 | 59 |
| validation | 123 | 41 | 82 (41 / 41) | 38 | 29 |
| test | 123 | 41 | 82 (41 / 41) | 33 | 26 |

Leakage checks (all 0): groups, derivation sources, exact hashes and genuine near-duplicate
pairs spanning partitions. 24 of 26 test brands also appear in training, so the main test
measures **seen-brand** generalisation; unseen brands are measured with 5 brand-disjoint
folds (156–174 images, 12–13 brands each).

## Known biases and limitations

* Synthetic fakes: models learn "rotated with black corners" and "resampled from lower
  resolution", not counterfeit design changes.
* Genuine logos on black backgrounds (e.g. several Apple, Adidas, Netflix, Nike images) share
  the dark-corner cue with rotated fakes.
* Global consumer brands only; tiny images (70 px) limit fine detail; ~4 genuine images per
  brand with frequent near-duplicates.
* Small test set (123 images, 33 groups): metrics carry wide confidence intervals.

## Intended use

Teaching and research on leakage-aware evaluation, shortcut analysis and calibrated
abstention for image screening. **Not** for authenticating products, sellers or trademarks.

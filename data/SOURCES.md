# Data sources and provenance

Nothing in `data/external/`, `data/raw/` or `data/references/` is committed: logos are
trademarks of their owners and datasets keep their own licences. Only manifests, split
files and checksums (`data/processed/`) are versioned.

## A. Primary dataset — Kaggle "Fake/Real Logo Detection Dataset" (USED)

| Field | Verified value |
|---|---|
| URL | https://www.kaggle.com/datasets/prosperchuks/fakereal-logo-detection-dataset |
| Owner / version | prosper chuks · version 5 (last updated 2023-05-18) |
| Licence (listing) | CC0: Public Domain — the logos depicted remain trademarks of their owners |
| Access | Public download endpoint worked **without credentials** on 2026-12-29 |
| Archive | 2,221,474 bytes, 827 members, SHA-256 recorded in `data/processed/download_record.json` |
| Contents | `output/<brand>/*.jpg` (Genuine), `genLogoOutput/<brand>/*.jpg` (Fake), `file_mapping.csv`, `Logos.txt` |
| Measured counts | 825 images: 275 Genuine, 550 Fake (275 rotated + 275 rescaled), 63 brands |

**Label semantics (verified from the generator code, not assumed).** The dataset
description points to <https://github.com/ProsperChuks/logo-data-scraping-processing>.
Its `fake_logo_gen.py` reads every Genuine image in `output/` and writes two Fake
images: a 30° `cv2.warpAffine` rotation at the same size (uncovered corners filled
black) and a 0.8× `cv2.resize` saved as `scal_<name>`. `file_mapping.csv` (shipped in
the archive) labels rows `Genuine` / `Fake`; every row matched exactly one file and its
folder. So **"fake" means "synthetically rotated or rescaled copy of a scraped logo"**,
not a real counterfeit. The upstream repository has no licence file.

Reproduce: `python scripts/download_datasets.py` (or `--from-zip <archive>` for a copy
downloaded manually from the Kaggle page). If Kaggle ever requires login, set
`KAGGLE_USERNAME` / `KAGGLE_KEY` (from kaggle.com → Settings → API) in the environment.

## B. Roboflow "fake-logo-detection" (NOT USED — access blocked)

URL: https://universe.roboflow.com/computer-vision-workspace-uyzeq/fake-logo-detection-ot8gl

Advertises brand-specific classes such as `adidas_fake` / `adidas_real`. Downloading
requires a Roboflow account and API key, which this environment does not have, so its
version, annotation format, class definitions and licence could not be verified. It is
**not** used; no code pretends otherwise. To evaluate it later: create an account,
read the project licence, export a classification/detection version, keep `brand` and
`authenticity_label` as separate columns, and run the same manifest + near-duplicate
audit against the Kaggle images before any training.

## C. Logo recognition datasets (NOT USED — no fake/real labels)

* **FlickrLogos-32** — https://www.uni-augsburg.de/en/fakultaet/fai/informatik/prof/mmc/research/datensatze/
  (Romberg et al., ICMR 2011). Brand recognition only; access is by request to the
  maintainers. Not requested; no third-party copy was substituted.
* **LogoDet-3K** — https://github.com/Wangjing1551/LogoDet-3K-Dataset (Wang et al., ACM
  TOMM 2022). Detection/brand annotations only, several GB; impractical for this CPU
  prototype (8 GB free disk). Not downloaded.

Neither is a source of genuine-vs-counterfeit supervision. A trained logo-presence
detector built on them is listed as future work; the current input gate is heuristic
(quality checks + feature-space distance).

## D. Other assets used

* scikit-learn's bundled sample photos (`load_sample_images`: `china.jpg`,
  `flower.jpg`) — used only as **no-logo distractors** in the synthetic robustness
  evaluation.
* torchvision `MobileNet_V3_Small_Weights.IMAGENET1K_V1` — ImageNet-pretrained weights
  (BSD-3-Clause torchvision; ImageNet terms apply to the training data), downloaded
  by torchvision into the user cache.

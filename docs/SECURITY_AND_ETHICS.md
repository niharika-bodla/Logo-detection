# Security, privacy and ethics

## What the system must never claim

A logo image that looks like an official design does not prove that a product, seller,
website or company is genuine, and an unusual-looking logo does not prove counterfeiting.
LogoGuard AI distinguishes three things and only implements the first two:

| Concept | Implemented? | What it means here |
|---|---|---|
| (a) Real-like / fake-like image classification | Yes | Resemblance to the Kaggle dataset's genuine images vs. its synthetic rotations/rescalings |
| (b) Reference visual similarity | Yes, optional | SSIM / ORB / colour similarity to a registered image with documented origin |
| (c) Brand or product authenticity | **No** | Requires supply-chain, seller, registry and legal evidence — impossible from pixels |

Every response, report and page carries this disclaimer. Uncertain, unsupported or
out-of-distribution inputs return **INCONCLUSIVE — manual verification required**.

## Privacy

* Uploads are processed **in memory** and never written by the application; the response's
  `analysis_id` is random and not stored. A test (`test_uploads_are_not_written_to_disk`)
  checks that no files appear in `data/`, `backend/` or the temp spool after a request.
  Bodies are size-limited while streaming, so Starlette never spools large uploads to disk.
* No accounts, cookies, analytics or third-party calls. The UI loads no external fonts or
  scripts (works offline).
* History is **opt-in**, stored only in the user's browser (`localStorage`), contains result
  summaries without images, is capped at 50 entries and is deleted when the option is
  turned off or "Delete all" is pressed.
* Server-side report storage (`/analysis/{id}/report`) is intentionally not implemented.

## Application security

| Threat | Control (file) |
|---|---|
| Oversized / slowloris-style bodies | Streaming per-route body limit (`BodyLimitMiddleware`), 5 MB per file, 8 files per batch |
| Decompression bombs | Declared pixel count checked before decoding; 16 MP cap (`ml/preprocessing.py`) |
| Polyglot / disguised files | Magic-byte detection; Pillow restricted to PNG/JPEG/WebP; format must match signature |
| Path traversal | Filenames sanitised and only echoed; files addressed by validated ids via the manifest |
| Cross-origin abuse | CORS allow-list from `LOGOGUARD_CORS_ORIGINS`, GET/POST only, no credentials |
| Information leakage | Uniform error envelope; catch-all handler returns a generic 500 |
| Resource exhaustion | 30 s analysis timeout; CPU work runs in a worker thread |
| Tampered model files | SHA-256 of each artifact recorded at training and verified before loading; CNN weights loaded with `torch.load(weights_only=True)` |
| Secrets | Kaggle credentials only via environment variables; `.env`, `kaggle.json` git-ignored; `.env.example` holds no values |
| Shell injection | No shell calls with user input anywhere; scripts pass argument lists to `subprocess` |

Residual risks: joblib/pickle artifacts are code-equivalent — only load artifacts you
trained yourself (the checksum protects against modification, not against a malicious
report+artifact pair). The demo server has no authentication or rate limiting and should
not be exposed to the internet as is.

## Trademarks and data licensing

* Logos are trademarks of their owners. The Kaggle listing is CC0, which cannot waive
  third-party trademark rights; use is non-commercial academic research.
* Dataset images and reference images are **not** committed to Git (`.gitignore`); users
  download the dataset themselves. Thumbnails containing logos are generated locally only.
* Reference images must have a documented origin and right to use; `verified_official`
  stays `false` unless there is documentary evidence. The demo script registers dataset
  images explicitly as unverified.

## Fairness, bias and misuse

* **Brand coverage bias:** 63 mostly global consumer brands; logos from other regions,
  scripts (e.g. Telugu or Devanagari wordmarks) or small businesses are out of scope and may
  be flagged out-of-distribution or misclassified.
* **Style bias:** genuine logos on dark backgrounds resemble rotated fakes (black corners);
  low-resolution genuine logos resemble rescaled fakes. Both are reported as warnings.
* **Misuse:** a "real-like" result must not be used to vouch for a seller or product; a
  "fake-like" result must not be used to accuse anyone. Results are triage signals for a
  human analyst.
* **Automation bias:** the UI shows probabilities with calibration notes, the abstention
  band, reasons, and explanations framed as "model attention, not proof".

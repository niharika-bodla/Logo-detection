# User manual

Screenshots use a fictional "NOVA TEA" logo drawn for this manual
(`docs/images/fictional_logo_*.png`), so no third-party trademark appears in the
repository.

## 1. Start the application

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. The sidebar status reads **● Serving <model>** when a
trained model is loaded, or **Demo-only** when it is not (then train with
`python scripts/run_all.py`). On small screens the navigation becomes a scrollable bar at
the top.

![Overview](images/manual_overview.png)

## 2. Overview

Project purpose, the yellow box explaining what "fake" means in the training data, live
metrics of the served model (test macro-F1 with its 95% confidence interval, accuracy,
number of fakes missed), the inference flow, the four-layer architecture, the dataset
summary and the main limitations. **Analyze Logo** opens the core workflow.

## 3. Analyze a logo

1. **Choose an image**: drag a PNG, JPEG or WebP (≤ 5 MB) onto the drop zone, click it to
   pick a file, or open "Or try a held-out test sample". The preview shows filename, pixel
   size, file size and notes (non-square images are padded; very small images may look
   like rescaled fakes). Sample images show their dataset label so you can compare.
2. **Options**: the served model is the default; you can pick another trained model.
   "Generate explanation" adds Grad-CAM (CNN models) or a feature-importance summary
   (classical models). "Expected brand" appears only when reference images are registered.
3. Click **Analyze logo**.

![Analyze result](images/manual_analyze_result.png)

**Reading the result**

| Element | Meaning |
|---|---|
| Verdict | **Real-like** / **Fake-like** — resemblance to the dataset's genuine images or to its synthetic manipulations. **Inconclusive** — manual verification required. |
| Calibrated P(fake) bar | The marker is the probability of "fake"; the amber band is the abstention zone (confidence below τ). |
| Research label | The model's argmax label, shown even when the verdict is inconclusive. |
| Why this is inconclusive | Reason codes: `LOW_CONFIDENCE`, `OUT_OF_DISTRIBUTION`, `BLANK_IMAGE`, `TOO_SMALL`, `EXTREME_ASPECT_RATIO`, `TOO_BLURRY`. |
| Input notes | Transparency flattened, padding, EXIF rotation, low resolution, or much sharper than the 70 px training logos (resolution shift). |
| Processing phases | Server-measured time of decode, normalise + gate, inference, interpretation. |
| Explanation | Grad-CAM heatmap (model attention, not proof) or global feature-family importance. |
| Measured image diagnostics | This image's edge density, sharpness, colourfulness, shape and corner values next to the training distribution. Dark corners trigger a warning because rotated fakes have black corners. |

**Reports.** "Download report (HTML)" saves a self-contained report (input image, verdict,
probabilities, calibration, reasons, model version, diagnostics, explanation,
limitations). "Print / save as PDF" prints only the result.

## 4. Processing Lab

Upload any image to see every preprocessing stage computed live: decoded original,
letterboxed 128 px model input, denoised image and what denoising removed, CLAHE preview,
grayscale, Canny edges, Sobel magnitude, Otsu foreground mask, contours and convex hull,
HOG orientation glyphs and LBP codes — plus the hue/saturation/value and LBP histograms,
normalisation statistics and the named feature values. Works without a trained model.

![Processing lab](images/manual_lab.png)

## 5. Model Comparison

The comparison table (validation and test metrics, confidence intervals, false-real /
false-fake counts, τ and coverage, latency) including rows marked **NOT TRAINED** for
models that were not run; a test macro-F1 chart with CI whiskers; the transfer-learning
hypothesis test; and, per model, the confusion matrix, ROC, precision–recall, reliability
and risk–coverage curves, accuracy by image type, CNN training curves and feature
importance. Below: shortcut probes, unseen-brand folds, unseen-manipulation tests,
feature and denoising ablations, and the synthetic robustness set.

![Model comparison](images/manual_models.png)

## 6. Dataset Intelligence

Provenance (source, licence, how fakes were generated, archive checksum), counts, the
size shortcut warning, duplicate and near-duplicate statistics, split table with leakage
checks, EDA figures and a sample gallery.

![Dataset intelligence](images/manual_dataset.png)

## 7. Reference Comparison (optional)

Lists registered reference images with origin and right-to-use, marked "not verified
official" unless documented. Choose a reference, upload an image and click **Compare** to
see SSIM (unaligned / aligned), ORB matches and RANSAC inliers, colour-histogram
correlation, the aligned upload and a structural difference map. Register references with
`python scripts/add_reference.py` or `python scripts/prepare_demo.py`.

## 8. Reports & History

Turn on "Keep summaries of my analyses in this browser" to store result summaries (no
images) locally; re-download reports or delete entries; turning the option off deletes
everything. The server never stores uploads or results.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| Red "Cannot reach the API" banner | Start `uvicorn` on port 8000, then click Retry. |
| Amber "DEMO-ONLY mode" banner | Train: `python scripts/run_all.py` (or `--skip-cnn`). |
| `415 UNSUPPORTED_TYPE` | The file is not really PNG/JPEG/WebP (the server checks the bytes, not the extension). |
| `413` errors | File over 5 MB or over 16 megapixels; resize it. |
| Many INCONCLUSIVE results | Inputs unlike 70×70 cropped logos (photos, screenshots, banners) are out of distribution by design. Crop to the logo. |

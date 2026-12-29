# Problem statement

## Context

Counterfeit goods and phishing sites reuse brand logos. Brand-protection teams triage
large volumes of product photos, marketplace listings and screenshots, and manual review
does not scale. A tool that flags suspicious logo images can help prioritise review —
provided it is honest about what an image can and cannot prove.

## Approved abstract (Batch 04)

*"Fake or Real Logo Detection Using Machine Learning"*: the system accepts a company logo
image and classifies it as real or fake using machine learning and image processing. A
labelled dataset of real and fake logos is used for training and evaluation. Images are
preprocessed (resizing, normalisation, noise handling); shape, colour, edges, patterns and
design structure are extracted and studied; Python, OpenCV, NumPy, Pandas and
scikit-learn are used; classification algorithms are trained and compared; users upload
logos and inspect results; accuracy, precision, recall and F1-score are measured.

The original abstract PDF is not in the repository; the requirements above are taken from
the project brief and mapped to code in `docs/ABSTRACT_TRACEABILITY.md`.

## Existing approaches

| Approach | Strength | Limitation |
|---|---|---|
| Manual inspection by analysts | Uses context (seller, price, packaging) | Slow, inconsistent, does not scale |
| Logo recognition / detection (FlickrLogos-32, LogoDet-3K) | Mature, large datasets | Says *which* brand, not whether it is genuine |
| Reference matching (template / keypoint / Siamese comparison) | Interpretable, brand-specific | Needs curated official references for every variant |
| Supervised real-vs-fake classifiers | Learns visual cues automatically | Needs real counterfeit data, which is scarce; prone to dataset shortcuts |

## Proposed system

1. **Input suitability gate** — reject or abstain on blank, tiny, extreme-aspect,
   over-blurred or out-of-distribution images.
2. **Binary real-like / fake-like classification** — handcrafted OpenCV features with
   scikit-learn classifiers, a scratch CNN and MobileNetV3 transfer learning, compared on a
   leakage-safe held-out split.
3. **Optional reference comparison** — SSIM / ORB / colour similarity to registered
   reference images with documented origin.
4. **Uncertainty and abstention** — calibrated probabilities and a validation-chosen
   confidence threshold; uncertain cases become INCONCLUSIVE.

## Goals

* Satisfy every requirement of the approved abstract with traceable code and tests.
* Produce genuine, reproducible metrics (no hard-coded numbers) with confidence intervals.
* Test the hypothesis: *does a transfer-learning CNN outperform an engineered-feature
  scikit-learn classifier on an independently held-out, leakage-checked real/fake logo
  dataset?*
* Deliver a usable, accessible web application backed by the real trained model.

## Scope and non-goals

In scope: image-level screening against the dataset's definition of genuine vs fake,
explainability, robustness analysis, documentation for a viva.

Out of scope (see `docs/FUTURE_SCOPE.md`): proving product or seller authenticity,
trademark-registry lookups, live webpage scanning, logo localisation in cluttered scenes,
deployment as a public service.

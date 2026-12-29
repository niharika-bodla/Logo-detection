# Viva preparation — questions and answers

Numbers quoted here come from `docs/RESULTS.md` / `ml/reports/` (generated). If you retrain,
re-read RESULTS.md before the viva.

## A. Problem and data

**1. What exactly does your system predict?**
Whether an uploaded logo image resembles the *genuine* images or the *synthetic
manipulations* in the Kaggle Fake/Real Logo dataset — reported as Real-like, Fake-like or
Inconclusive, with a calibrated probability. It does not decide whether a product or brand
use is authentic.

**2. What does "fake" mean in your dataset?**
We read the dataset author's generator (`fake_logo_gen.py`): each fake is a genuine image
rotated by 30° with `cv2.warpAffine` (black corners) or downscaled by 0.8 with
`cv2.resize` (saved as `scal_*`). So 275 genuine images produce 550 fakes (275 + 275).
No real counterfeit is included.

**3. Why didn't you just trust the folder names?**
Labels were taken from `file_mapping.csv` shipped in the archive, and every row was checked
against its folder (0 disagreements). Folder names alone could be mislabelled; the CSV plus
the generator code gives the verified meaning.

**4. How big is the dataset and how was it split?**
825 images, 63 brands, 1 real : 2 fake. We split by *group* 70/15/15 (seed 42): 579 /
123 / 123 images, 164 / 38 / 33 groups. Every partition keeps the 1 : 2 ratio because each
group contains one genuine image and its two fakes.

**5. What is data leakage and how did you prevent it?**
Leakage is when information about test items reaches training, inflating scores. Here a
rescaled fake is pixel-for-pixel its genuine source at a smaller size; if the source were in
training and the fake in test, the model could memorise the logo. We grouped each genuine
image with its derived fakes, merged groups whose genuine images are perceptual
near-duplicates (46 pairs, all within the same brand), and checked that no group, exact
hash or near-duplicate pair spans partitions (all 0).

**6. Why not use FlickrLogos-32 or LogoDet-3K?**
They label *which brand* a logo belongs to, not whether it is genuine. Using them as
real/fake data would be scientifically wrong. They are only relevant for a future logo
detector.

**7. What is a shortcut, and did you find any?**
A shortcut is a feature that predicts the label in this dataset but not in the real world.
All rescaled fakes are 56×56 while genuine images are 70×70, and rotated fakes have black
corners and roughly double the JPEG file size. A logistic regression on width, height and
file bytes alone reaches 0.958 balanced accuracy under group CV. That is why we resize every
input to a fixed canvas and never feed raw size to the model — and why we report the
shortcut openly.

**8. How did you handle class imbalance?**
Grouped splits keep the ratio fixed; classical models use `class_weight="balanced"`; CNNs use
inverse-frequency loss weights (1.5 for real, 0.75 for fake); we report balanced accuracy,
macro-F1 and per-class metrics instead of accuracy alone. A majority-class dummy gets 66.7 %
accuracy but 0.40 macro-F1, which shows why accuracy alone misleads.

## B. Image processing and features

**9. What preprocessing do you apply?**
Magic-byte format check, pixel-count limit, EXIF rotation, transparency composited onto
white, aspect-preserving resize to 128 px (224 px for MobileNet) with median-border padding,
scaling to [0,1] and standardisation, and optional non-local-means denoising.

**10. Why pad with the border colour instead of black?**
Rotated fakes have black corners. Black padding would add exactly that artifact to every
non-square upload and push it towards "fake".

**11. What is HOG?**
Histogram of Oriented Gradients: the image is divided into cells; each cell histograms the
gradient orientations weighted by magnitude (9 bins over 0–180°); blocks of 2×2 cells are
normalised. It captures local shape and outline. We use 324 HOG values from a 64×64 image.

**12. What do Hu moments capture?**
Seven combinations of normalised central moments of the foreground mask that are invariant
to translation, scale and rotation — a compact global shape description.

**13. What do Canny and Sobel measure here?**
Sobel gives gradient magnitude (edge strength); Canny gives thin, connected edges after
non-maximum suppression and hysteresis (thresholds 50/150). We use edge density and Sobel
statistics, plus the Laplacian variance as a sharpness measure.

**14. What is LBP?**
Local Binary Patterns compare each pixel with its 8 neighbours to form a binary code; the
rotation-invariant uniform variant counts patterns with at most two 0/1 transitions. The
10-bin histogram describes micro-texture.

**15. Which features mattered most, and what does that tell you?**
For the best classical model (HistGradientBoosting) the validation ROC-AUC drop when
shuffling each family was HOG 0.21, edges 0.15, colour 0.03, texture 0.03, shape ≈ 0. The
single most important feature was sharpness (log Laplacian variance, 0.17): rescaled fakes
are blurrier after upscaling. The model mostly detects geometry and resampling, which
matches how the fakes were generated.

**16. Did denoising help?**
We treated it as a hyperparameter selected on validation. It helped the tree ensembles on
validation (HGB 0.897 → 0.927 macro-F1) but hurt logistic regression and SVM, and for HGB the
training-CV score moved the other way (0.911 → 0.886). With 123 validation images the effect
is within noise; we report both.

## C. Models

**17. Why compare against dummy classifiers?**
They give the floor: majority class reaches 0.667 accuracy and 0.40 macro-F1. Any useful
model must clearly beat them.

**18. How does an SVM work, and why RBF?**
An SVM finds the maximum-margin separating hyperplane; the RBF kernel
\(k(x,x') = \exp(-\gamma\lVert x-x'\rVert^2)\) lets it separate classes non-linearly in the
standardised feature space. C trades margin width against training errors.

**19. Why Random Forest and Gradient Boosting?**
Tree ensembles handle heterogeneous features without scaling and capture interactions. A
forest averages many decorrelated deep trees (variance reduction); boosting adds shallow
trees that correct previous errors (bias reduction).

**20. What is a CNN and what does your scratch CNN look like?**
A convolutional neural network learns filters from pixels. Ours has four blocks of two
3×3 convolutions with batch normalisation and ReLU plus max pooling (32 → 128 channels),
global average pooling, dropout and a 2-way output — 583,138 parameters at 128×128 input.

**21. What is transfer learning and how did you do it?**
Reusing a network trained on a large dataset (ImageNet) as a feature extractor. We replaced
MobileNetV3-Small's 1000-way layer with a 2-way layer, trained only that head with the
backbone frozen, then fine-tuned the last three feature blocks at a lower learning rate,
keeping frozen BatchNorm layers in eval mode.

**22. Why MobileNetV3-Small?**
It is accurate for its size (1.5 M parameters with our head), fast on a laptop CPU and
available with ImageNet weights in torchvision. Training a larger backbone on 579 images
would mostly add overfitting risk and compute.

**23. Why no rotation or flip augmentation?**
Because rotation and rescaling *are* the fake class here. Rotating genuine training images
would create images that look exactly like fakes but are labelled real. We only used mild
brightness/contrast jitter.

**24. How did you choose the deployed model?**
By a rule declared before looking at test results: highest validation macro-F1, ties broken
by lower validation false-real rate, then lower latency. Dummy models are excluded.

## D. Evaluation, calibration and uncertainty

**25. Precision, recall, F1 — for which class?**
Fake is the positive class. Precision = of images flagged fake, how many are fake; recall =
of fakes, how many were caught; F1 is their harmonic mean. We also report the same for the
real class and macro-F1 (unweighted average of both).

**26. What are false-real and false-fake errors, and which is worse?**
False real: a fake predicted real (a missed counterfeit). False fake: a genuine logo flagged
fake (a false alarm). For a screening tool, false reals are worse because nobody reviews
what the tool lets through, so we report them explicitly and use them as the tie-breaker.

**27. What is calibration and how did you measure it?**
A model is calibrated if, among images it gives 80 % "fake", about 80 % are fake. We calibrate
classical models with Platt (sigmoid) scaling on group CV folds and CNNs with temperature
scaling on validation logits, and measure Brier score, reliability curves and expected
calibration error.

**28. What does INCONCLUSIVE mean technically?**
One of: the input failed a quality check (blank, tiny, extreme aspect, too blurry); it is
out of distribution (the kNN distance to training logos in handcrafted-feature space or in
frozen ImageNet-feature space is above its 99th-percentile unseen-brand threshold); or the
calibrated confidence is below τ, chosen on validation as the smallest threshold giving
≥ 95 % selective accuracy. We report coverage and selective accuracy on test.

**29. Why bootstrap by groups?**
Images in a group are correlated (a genuine image and its fakes). Resampling individual
images would pretend we have more independent evidence than we do and give too-narrow CIs.

**30. How did you test the transfer-learning hypothesis?**
Paired comparison on the same test images: exact McNemar test on the discordant predictions
and a group-bootstrap CI of the macro-F1 difference between the best transfer model and the
best classical model (both chosen on validation). See RESULTS.md §3 for the outcome.

**31. Does the model generalise to unseen brands?**
We trained on four brand-disjoint folds and tested on the fifth, five times (classical
model). See RESULTS.md §4 for mean ± std; the main test split mostly contains seen brands
(24 of 26).

**32. What happens with a genuine logo on a black background?**
It shares the dark-corner cue with rotated fakes, so it can be pushed towards fake. The UI
warns when corners are dark, and the failure analysis in RESULTS.md counts how many false
alarms have dark corners.

## E. Explainability, security and ethics

**33. What is Grad-CAM and how should we read it?**
Grad-CAM weights the last convolutional feature maps by the average gradient of the class
score and keeps the positive part, giving a coarse heatmap of evidence. It shows where the
model looked, not proof of forgery — for rotated fakes it typically highlights corners and
tilted edges, i.e. the generation artifact.

**34. Can pixels alone prove that a product is genuine?**
No. Authenticity depends on who made and sold the product, licences, supply chain and legal
registration — none of which is visible in a logo image. A perfect copy of a logo on a
counterfeit product looks genuine; a genuine logo photographed badly can look odd. Our tool
is a triage signal for human analysts.

**35. How do you protect the server?**
Streaming body-size limits, 5 MB files, 16 MP pixel cap checked before decoding, magic-byte
format detection, sanitised filenames never used as paths, restricted CORS, 30 s timeouts,
generic error messages, SHA-256-verified model artifacts, no stored uploads.

**36. What would you need to detect real counterfeits?**
Licensed images of real counterfeit and genuine products, labelled by experts, with brand
and authenticity as separate fields, captured in realistic conditions — plus a logo detector
to crop logos from photos, and evaluation on unseen brands and sources.

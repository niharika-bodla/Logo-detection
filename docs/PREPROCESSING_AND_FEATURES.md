# Preprocessing and features

All code is in `ml/preprocessing.py` and `ml/features.py`; the processing lab
(`ml/lab.py`, Processing Lab page) visualises every step for an uploaded image.

## 1. Secure decoding

1. Reject empty files and files over 5 MB.
2. Identify the format from **magic bytes** (`\x89PNG…`, `\xFF\xD8\xFF`, `RIFF….WEBP`);
   extensions and MIME headers are not trusted. Pillow is restricted to the PNG, JPEG and
   WebP decoders and the detected format must match the signature.
3. Read the header and reject images whose *declared* width × height exceeds 16 MP before
   any pixel is decoded (decompression-bomb guard).
4. Apply the EXIF orientation tag (`ImageOps.exif_transpose`).
5. Composite transparency onto white (logos are normally displayed on white), convert to
   8-bit RGB. All later code uses RGB order explicitly (OpenCV calls use `COLOR_RGB2*`).

## 2. Geometry and normalisation

**Letterbox.** For an image of size \(w \times h\) and canvas \(S\) (128 px for handcrafted
features and the scratch CNN, 224 px for MobileNetV3):

$$ s = \frac{S}{\max(w,h)}, \qquad (w', h') = (\mathrm{round}(s\,w), \mathrm{round}(s\,h)) $$

Area interpolation when shrinking, bicubic when enlarging; remaining space is padded with
the **median border colour**. Black padding is deliberately avoided: the dataset's rotated
fakes have black corners, so black padding would inject a fake-looking artifact.

**Normalisation.** Pixels are scaled to \([0,1]\). Handcrafted features are then
standardised inside a scikit-learn `Pipeline` (`StandardScaler`, fitted on training
folds only). CNN inputs use ImageNet statistics:
\(x' = (x - \mu_c)/\sigma_c\) with \(\mu = (0.485, 0.456, 0.406)\), \(\sigma = (0.229, 0.224, 0.225)\).

**Noise handling.** Optional non-local-means denoising (Buades et al., 2005) with a mild
filter strength \(h = 3\). Each pixel is replaced by a weighted mean of pixels whose
surrounding patches look similar:

$$ \hat{I}(p) = \frac{1}{Z(p)} \sum_{q} \exp\!\left(-\frac{\lVert P(p) - P(q)\rVert_2^2}{h^2}\right) I(q) $$

Whether to denoise is chosen per model on **validation** macro-F1 (kept only if it adds
≥ 0.01; see `ml/reports/denoise_ablation.json`). CLAHE contrast enhancement is shown in
the lab but not used by the models (it would change colour statistics).

## 3. Input-suitability checks (not a logo detector)

Blocking: shortest side < 24 px, aspect ratio > 4, grey-level standard deviation < 3
(blank), Laplacian variance below half of the blurriest training image. Warnings:
transparency flattened, non-square letterboxing, EXIF rotation, side < 56 px.

**Out-of-distribution score.** \(d(x) = \frac{1}{5}\sum_{i=1}^{5}\lVert z(x) - z(x_{(i)})\rVert_2\),
the mean Euclidean distance between the standardised feature vector \(z(x)\) and its 5
nearest training images. The threshold is the 99th percentile of the same distance for
train/validation images measured against training images **of other brands**, so logos of
unseen brands are still accepted (`ml/reports/input_gate.json`).

**Second OOD score (pretrained features).** Handcrafted HOG/colour statistics of natural-photo
crops resemble logos, so a second score uses the same 5-NN rule on L2-normalised 576-d embeddings
of a *frozen* ImageNet MobileNetV3-Small (global-average-pooled last feature map, 224 px input;
deep nearest neighbours, Sun et al., 2022), with the same unseen-brand 99th-percentile threshold.
An input is OUT_OF_DISTRIBUTION if either distance exceeds its threshold. The backbone weights
are saved as `ml/models/gate_embedder.pt` (SHA-256 verified) so serving works offline.

## 4. Handcrafted features (387 values)

| Family | Values | Definition |
|---|---|---|
| Colour | 35 | HSV histograms (12 hue, 8 saturation, 8 value bins, as pixel shares); Lab mean and std per channel; Hasler–Süsstrunk colourfulness \(\sqrt{\sigma_{rg}^2+\sigma_{yb}^2} + 0.3\sqrt{\mu_{rg}^2+\mu_{yb}^2}\), \(rg = R-G\), \(yb = \tfrac12(R+G)-B\) |
| Edges | 5 | Canny edge density (thresholds 50/150); Sobel magnitude \(\lVert\nabla I\rVert = \sqrt{G_x^2+G_y^2}\) mean, std, 90th percentile; \(\log(1+\mathrm{Var}(\nabla^2 I))\) (sharpness) |
| HOG | 324 | Histogram of Oriented Gradients (Dalal & Triggs, 2005) on the 64×64 grey image: 16×16 cells, 32×32 blocks, stride 16, 9 unsigned orientation bins → 3×3 blocks × 4 cells × 9 bins |
| Shape / design structure | 13 | Otsu foreground mask (polarity from the border); 7 Hu moment invariants (log-scaled \(-\mathrm{sign}(\eta)\log_{10}\lvert\eta\rvert\)); number of external contours; foreground ratio; for the largest contour: solidity (area / convex-hull area), extent (area / bounding-box area), circularity \(4\pi A/P^2\), bounding-box aspect |
| Texture / patterns | 10 | Rotation-invariant uniform LBP (Ojala et al., 2002), P = 8, R = 1: codes 0–8 for uniform patterns (number of neighbours ≥ centre), 9 for non-uniform, as a normalised histogram |

**HOG in one line.** For each pixel, gradient magnitude \(m\) and unsigned orientation
\(\theta \in [0°, 180°)\) are computed; each cell accumulates \(m\) into 9 orientation bins;
each block of 2×2 cells is L2-Hys normalised, which makes the descriptor robust to
illumination changes while keeping local shape.

**Hu moments.** From normalised central moments \(\eta_{pq} = \mu_{pq}/\mu_{00}^{1+(p+q)/2}\),
Hu (1962) derived seven combinations invariant to translation, scale and rotation, e.g.
\(\phi_1 = \eta_{20}+\eta_{02}\).

## 5. CNN representations

* **Scratch CNN** (583,138 parameters): four blocks of [3×3 conv → BN → ReLU] × 2 + 2×2 max
  pooling (32, 64, 128, 128 channels), global average pooling, dropout 0.3, linear layer
  to 2 classes; input 128×128.
* **MobileNetV3-Small** (Howard et al., 2019; 1,519,906 parameters with the new head):
  inverted-residual blocks with depthwise convolutions, squeeze-and-excitation and
  hard-swish, pretrained on ImageNet; the final 1000-way layer is replaced by a 2-way
  layer. Stage 1 trains only the classifier with the backbone frozen; stage 2 fine-tunes
  the last three feature blocks at a lower learning rate.
* **Calibration.** Temperature scaling (Guo et al., 2017): \(p = \mathrm{softmax}(z/T)\) with
  \(T\) chosen on validation logits by minimising cross-entropy (bounded search over
  \(\log T\) with \(T \in [0.05, 20]\); an optimum on the boundary is flagged in the report).
* **Grad-CAM** (Selvaraju et al., 2017): with feature maps \(A^k\) of the last convolutional
  block and class score \(y^c\), weights \(\alpha_k^c = \frac{1}{Z}\sum_{i,j}\partial y^c/\partial A^k_{ij}\)
  and map \(L^c = \mathrm{ReLU}(\sum_k \alpha_k^c A^k)\), upsampled to the input size.

## 6. Why no geometric augmentation

In this dataset the fake class **is** a 30° rotation or a 0.8× rescale of a genuine image.
Rotating, rescaling or flipping genuine training images would create images that look
exactly like the fake class but carry the label "real". CNN training therefore uses only
photometric augmentation (brightness/contrast ±15 %), and no hue shifts.

## 7. Perceptual hashes (audit)

* pHash: 32×32 grey image → 2-D DCT → top-left 8×8 coefficients → bit = coefficient >
  median (DC excluded from the median).
* dHash: 9×8 grey image → bit = pixel brighter than its left neighbour.

Two genuine images are near-duplicates if both Hamming distances are ≤ 10 of 64 bits; their
derivation groups are then merged before splitting.

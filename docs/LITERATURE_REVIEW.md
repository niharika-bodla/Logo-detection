# Literature review

This review covers the methods the project actually uses and the closest related work.
Every entry is a real, traceable publication or resource; where a detail could not be
confirmed it is stated.

## 1. Logo recognition and detection datasets

* **Romberg, S., Pueyo, L. G., Lienhart, R., & van Zwol, R. (2011).** Scalable logo
  recognition in real-world images. *Proc. 1st ACM International Conference on Multimedia
  Retrieval (ICMR '11)*. DOI 10.1145/1991996.1992021. Introduces **FlickrLogos-32**
  (32 brands; 10 train / 30 validation / 30 test images per class, plus non-logo
  images). Brand *recognition*, no counterfeit labels.
* **Wang, J., Min, W., Hou, S., et al. (2022).** LogoDet-3K: A large-scale image dataset
  for logo detection. *ACM Transactions on Multimedia Computing, Communications, and
  Applications*, DOI 10.1145/3466780; preprint arXiv:2008.05359 (the preprint carries an
  IEEE Transactions on Multimedia header — venue as listed by the publisher). 3,000
  categories, 158,652 images, ~194k annotated objects; proposes Logo-Yolo. Detection, no
  counterfeit labels.
* **Bianco, S., Buzzelli, M., Mazzini, D., & Schettini, R. (2017).** Deep learning for
  logo recognition. *Neurocomputing*, 245; arXiv:1701.02620. CNN-based recognition with
  region proposals, evaluated on FlickrLogos-32.
* **Deep Learning for Logo Detection: A Survey** (2022), arXiv:2210.04399 — survey of
  logo-detection datasets and architectures.

**Implication for this project:** these resources answer "which brand is this?", not
"is this logo genuine?". The project keeps that distinction explicit (docs/DATASET_CARD.md).

## 2. Counterfeit and fake-logo detection

* **prosper chuks (2023).** Fake/Real Logo Detection Dataset. Kaggle,
  https://www.kaggle.com/datasets/prosperchuks/fakereal-logo-detection-dataset; generation
  code https://github.com/ProsperChuks/logo-data-scraping-processing. The primary dataset:
  fakes are synthetic rotations/rescalings of scraped logos (verified, see
  data/SOURCES.md).
* **Deep neural network-based detection of counterfeit products from smartphone images**
  (2024), arXiv:2410.05969. Transfer-trains a CNN on ≈20,000 genuine and counterfeit
  product marks (Lacoste emblems photographed with smartphones); data available on
  request. Shows that real counterfeit detection needs real counterfeit samples.
* **Source verification of printed logos for anti-counterfeiting applications**
  (University of Siena; PDF at usiena-air.unisi.it). Uses Siamese networks to compare a
  query print with a reference produced by an authorised printer — a reference-based
  approach, related to this project's optional reference comparison.
* Roboflow Universe project "fake-logo-detection"
  (https://universe.roboflow.com/computer-vision-workspace-uyzeq/fake-logo-detection-ot8gl)
  advertises brand-specific real/fake classes; access requires an account and was not
  verified here.

## 3. Handcrafted image features

* **Canny, J. (1986).** A computational approach to edge detection. *IEEE TPAMI*, 8(6),
  679–698.
* **Dalal, N., & Triggs, B. (2005).** Histograms of oriented gradients for human
  detection. *CVPR 2005*.
* **Hu, M.-K. (1962).** Visual pattern recognition by moment invariants. *IRE Trans.
  Information Theory*, 8(2), 179–187.
* **Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002).** Multiresolution gray-scale and
  rotation invariant texture classification with local binary patterns. *IEEE TPAMI*,
  24(7), 971–987.
* **Otsu, N. (1979).** A threshold selection method from gray-level histograms. *IEEE
  Trans. Systems, Man, and Cybernetics*, 9(1), 62–66.
* **Hasler, D., & Süsstrunk, S. (2003).** Measuring colourfulness in natural images.
  *Proc. SPIE 5007, Human Vision and Electronic Imaging VIII*.
* **Buades, A., Coll, B., & Morel, J.-M. (2005).** A non-local algorithm for image
  denoising. *CVPR 2005*.
* **Zauner, C. (2010).** Implementation and benchmarking of perceptual image hash
  functions. Master's thesis, Upper Austria University of Applied Sciences (pHash).

## 4. Classifiers, calibration and evaluation

* **Cortes, C., & Vapnik, V. (1995).** Support-vector networks. *Machine Learning*, 20,
  273–297.
* **Breiman, L. (2001).** Random forests. *Machine Learning*, 45, 5–32.
* **Friedman, J. H. (2001).** Greedy function approximation: a gradient boosting machine.
  *Annals of Statistics*, 29(5), 1189–1232.
* **Platt, J. (1999).** Probabilistic outputs for support vector machines and comparisons
  to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press.
* **Niculescu-Mizil, A., & Caruana, R. (2005).** Predicting good probabilities with
  supervised learning. *ICML 2005*.
* **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** On calibration of modern
  neural networks. *ICML 2017* (temperature scaling).
* **Brier, G. W. (1950).** Verification of forecasts expressed in terms of probability.
  *Monthly Weather Review*, 78(1), 1–3.
* **McNemar, Q. (1947).** Note on the sampling error of the difference between correlated
  proportions or percentages. *Psychometrika*, 12(2), 153–157; and **Dietterich, T. G.
  (1998).** Approximate statistical tests for comparing supervised classification learning
  algorithms. *Neural Computation*, 10(7), 1895–1923.
* **Efron, B., & Tibshirani, R. J. (1993).** *An Introduction to the Bootstrap*. Chapman &
  Hall.
* **Geifman, Y., & El-Yaniv, R. (2017).** Selective classification for deep neural
  networks. *NeurIPS 2017* (abstention / risk–coverage).
* **Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022).** Out-of-distribution detection with deep
  nearest neighbors. *ICML 2022* (kNN distance as an OOD score).

## 5. Deep learning and explainability

* **Deng, J., et al. (2009).** ImageNet: a large-scale hierarchical image database.
  *CVPR 2009*.
* **Howard, A., et al. (2019).** Searching for MobileNetV3. *ICCV 2019*; arXiv:1905.02244.
* **Selvaraju, R. R., et al. (2017).** Grad-CAM: visual explanations from deep networks
  via gradient-based localization. *ICCV 2017*.

## 6. Data leakage and shortcut learning

* **Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012).** Leakage in data
  mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
* **Geirhos, R., et al. (2020).** Shortcut learning in deep neural networks. *Nature
  Machine Intelligence*, 2, 665–673. Directly relevant: this dataset's fake class is
  separable by image size and rotation corners (measured in docs/DATASET_CARD.md).

## 7. Similarity and alignment

* **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004).** Image quality
  assessment: from error visibility to structural similarity. *IEEE TIP*, 13(4), 600–612.
* **Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011).** ORB: an efficient
  alternative to SIFT or SURF. *ICCV 2011*.
* **Fischler, M. A., & Bolles, R. C. (1981).** Random sample consensus. *Communications
  of the ACM*, 24(6), 381–395.

## 8. Software

* **Bradski, G. (2000).** The OpenCV library. *Dr. Dobb's Journal of Software Tools*.
* **Pedregosa, F., et al. (2011).** Scikit-learn: machine learning in Python. *JMLR*, 12,
  2825–2830.
* **Paszke, A., et al. (2019).** PyTorch: an imperative style, high-performance deep
  learning library. *NeurIPS 2019*.

## Gap this project addresses

Public genuine-vs-counterfeit logo data is scarce, small, or access-restricted, and the
most accessible Kaggle set defines "fake" synthetically. Rather than overclaim, this
project (1) quantifies how much of that benchmark is solvable through shortcuts, (2) uses
leakage-safe grouped splits, unseen-brand and unseen-manipulation tests, (3) calibrates
and abstains, and (4) separates image screening from authenticity claims.

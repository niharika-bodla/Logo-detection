import { Card } from "../components/ui";

const DOCS = [
  ["ABSTRACT_TRACEABILITY.md", "Every abstract requirement mapped to code, demo action and test"],
  ["ARCHITECTURE.md", "Components, data flow, model and API lifecycle"],
  ["DATASET_CARD.md", "Source, licence, schema, counts, label meaning, biases"],
  ["PREPROCESSING_AND_FEATURES.md", "Equations for colour, edges, HOG, shape, LBP, CNN inputs"],
  ["EXPERIMENTS.md", "Splits, CV, calibration, ablations, generalisation experiments"],
  ["RESULTS.md", "Generated result tables and failure analysis"],
  ["MODEL_CARD.md", "What the classifier does and does not predict"],
  ["API.md", "Endpoints, schemas and errors"],
  ["SECURITY_AND_ETHICS.md", "Privacy, trademarks, misuse and limitations"],
  ["VIVA_QA.md", "Viva preparation: questions and answers"],
  ["DEMO_SCRIPT.md", "5- and 10-minute faculty demonstrations"],
];

export default function About() {
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Research Methodology</h1>
        <p className="mt-1 max-w-3xl text-sm text-ink-2">How LogoGuard AI was built, what it can claim, and what it cannot.</p>
      </header>
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Business problem">
          <p className="text-sm text-ink-2">
            Counterfeiters imitate brand logos on products, packaging and websites. Brand-protection analysts need fast triage of suspicious images. An automated screener can prioritise images for human review — provided it reports its uncertainty honestly and never claims legal authenticity from pixels alone.
          </p>
        </Card>
        <Card title="Alignment with the approved abstract">
          <ul className="list-disc space-y-1 pl-5 text-sm text-ink-2">
            <li>Input: a company-logo image; output: real-like / fake-like (or inconclusive).</li>
            <li>Labelled real and fake logo dataset for training and evaluation (Kaggle, CC0 listing).</li>
            <li>Preprocessing: resizing, normalization, noise handling (denoising ablation).</li>
            <li>Features: shape (Hu moments, contours, HOG), colour (HSV, Lab), edges (Canny, Sobel), patterns (LBP), design structure.</li>
            <li>Python, OpenCV, NumPy, Pandas, scikit-learn; plus CNN and transfer learning (PyTorch).</li>
            <li>Accuracy, precision, recall, F1 and stronger metrics (ROC-AUC, calibration, CIs).</li>
          </ul>
        </Card>
        <Card title="Preprocessing">
          <p className="text-sm text-ink-2">
            Secure decoding (magic-byte check, pixel limit), EXIF orientation, alpha compositing onto white, aspect-preserving resize with median-border padding (black padding would mimic rotated fakes), [0,1] normalization (ImageNet mean/std for CNNs), optional mild non-local-means denoising chosen by validation ablation.
          </p>
        </Card>
        <Card title="Handcrafted ML vs CNN vs transfer learning">
          <p className="text-sm text-ink-2">
            Classical models learn from 387 engineered features (fast, interpretable via permutation importance). A compact CNN learns features from pixels at 128 px. MobileNetV3-Small reuses ImageNet features: head training with a frozen backbone, then fine-tuning of the last blocks. Probabilities are calibrated (Platt / temperature scaling) and an abstention threshold is chosen on validation.
          </p>
        </Card>
        <Card title="Scientific safeguards">
          <ul className="list-disc space-y-1 pl-5 text-sm text-ink-2">
            <li>Grouped splits: each genuine image and its derived fakes (plus near-duplicate sources) stay in one partition.</li>
            <li>All fitting, tuning, calibration and thresholds use training/validation data only; test is scored once.</li>
            <li>Shortcut probes, unseen-brand folds and unseen-manipulation tests expose what the models really learn.</li>
            <li>Geometric augmentation is excluded: rotation and rescaling define the fake class here.</li>
          </ul>
        </Card>
        <Card title="Limitations, risks and future work">
          <ul className="list-disc space-y-1 pl-5 text-sm text-ink-2">
            <li>Synthetic fakes only; real counterfeits need curated, licensed data (e.g. the Roboflow brand real/fake set, access pending).</li>
            <li>No trained logo detector: the input gate is heuristic + distribution distance.</li>
            <li>Not implemented: live webpage scanning, trademark-registry checks, brand-specific verification, cloud deployment.</li>
            <li>Misuse risk: a “real-like” verdict must never be presented as proof that a product is genuine.</li>
          </ul>
        </Card>
      </div>
      <Card title="Project documentation (in the repository’s docs/ folder)">
        <ul className="grid gap-2 sm:grid-cols-2">
          {DOCS.map(([f, d]) => (
            <li key={f} className="rounded border border-line px-3 py-2 text-sm">
              <code className="font-semibold text-ink">docs/{f}</code>
              <span className="block text-xs text-ink-2">{d}</span>
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}

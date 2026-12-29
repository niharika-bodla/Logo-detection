import { Card, ErrorNotice, Notice, Pill, Spinner, Stat } from "../components/ui";
import { num, pct, useApi, type Json, type MetricsResponse } from "../lib/api";
import { useAppStatus } from "../lib/status";

const FLOW = [
  ["Upload", "PNG / JPEG / WebP, ≤ 5 MB"],
  ["Secure decode", "magic bytes, pixel limit, EXIF, alpha → white"],
  ["Normalize", "aspect-preserving resize + padding"],
  ["Input gate", "quality checks + out-of-distribution score"],
  ["Model", "calibrated P(fake)"],
  ["Abstain?", "confidence < τ → INCONCLUSIVE"],
  ["Explain", "Grad-CAM or feature summary"],
];

const LAYERS = [
  ["1 · Input suitability", "Heuristic quality checks plus kNN distances to the training logos in handcrafted and frozen ImageNet-feature space. Blocks blank, tiny, extreme-aspect, over-blurred and unlike-the-data inputs such as natural photos. Not a trained logo detector."],
  ["2 · Real-like vs fake-like", "Supervised classifiers trained on the dataset’s own Genuine/Fake labels: handcrafted OpenCV features + scikit-learn, a scratch CNN and MobileNetV3 transfer learning."],
  ["3 · Reference comparison (optional)", "SSIM, ORB + RANSAC alignment and colour-histogram similarity against registered reference images with documented origin."],
  ["4 · Uncertainty & abstention", "Validation-calibrated probabilities with a validation-chosen confidence threshold; uncertain or unsupported inputs become INCONCLUSIVE."],
];

export default function Overview() {
  const { health } = useAppStatus();
  const metrics = useApi<MetricsResponse>("/api/v1/models/metrics");
  const ds = useApi<Json>("/api/v1/datasets/summary");
  const cmp = metrics.data?.comparison;
  const served = cmp?.table.find((r) => r.model_id === cmp.selected_model);
  const audit = ds.data?.audit;
  const splits = ds.data?.splits?.main;

  return (
    <div className="space-y-6">
      <section className="rounded-2xl bg-navy-900 px-6 py-8 text-white sm:px-8">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-300">Data Science major project · research prototype</p>
        <h1 className="mt-2 text-3xl font-semibold">LogoGuard AI — Fake or Real Logo Detection</h1>
        <p className="mt-3 max-w-3xl text-slate-200">
          Classifies a company-logo image as resembling genuine or manipulated logos using OpenCV image processing, machine learning and transfer learning — with calibrated confidence, honest abstention and explanations.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <a href="#/analyze" className="rounded-lg bg-cyan-400 px-5 py-2.5 font-semibold text-navy-950 hover:bg-cyan-300">
            Analyze Logo
          </a>
          <a href="#/about" className="rounded-lg border border-slate-500 px-5 py-2.5 font-semibold text-white hover:border-white">
            Methodology
          </a>
        </div>
      </section>

      <Notice tone="warn" title="What “fake” means in this project">
        In the Kaggle dataset used for training, every “Fake” image was generated from a “Genuine” one by rotating it 30° (leaving black corners) or downscaling it to 0.8×. The model therefore detects resemblance to those manipulations. It has never seen real counterfeit logos and cannot verify brand authorization, trademarks or products.
      </Notice>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {metrics.loading || ds.loading ? (
          <Spinner />
        ) : (
          <>
            <Stat label="Served model" value={served ? served.display_name : "None"} hint={health?.default_model?.version ?? "DEMO-ONLY mode"} />
            <Stat label="Test macro-F1" value={served ? num(served.test_macro_f1, 3) : "—"} hint={served?.test_macro_f1_ci95 ? `95% CI ${num(served.test_macro_f1_ci95[0], 3)}–${num(served.test_macro_f1_ci95[1], 3)} (group bootstrap)` : undefined} />
            <Stat label="Test accuracy" value={served ? pct(served.test_accuracy) : "—"} hint={served ? `ROC-AUC ${num(served.test_roc_auc, 3)} · n=${splits?.test?.images ?? "?"}` : undefined} />
            <Stat label="Fakes missed (false real)" value={served ? `${served.test_false_real.count}` : "—"} hint={served ? `rate ${pct(served.test_false_real.rate)} of test fakes` : undefined} />
          </>
        )}
      </div>
      {metrics.error && <ErrorNotice error={metrics.error} what="model metrics" />}

      <Card title="Inference flow" subtitle="Every request follows these real steps; timings are reported per request.">
        <ol className="grid gap-2 sm:grid-cols-2 lg:grid-cols-7">
          {FLOW.map(([t, d], i) => (
            <li key={t} className="relative rounded-lg border border-line bg-slate-50 p-3">
              <div className="text-xs font-semibold text-accent">Step {i + 1}</div>
              <div className="font-semibold text-ink">{t}</div>
              <div className="mt-1 text-xs text-ink-2">{d}</div>
            </li>
          ))}
        </ol>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Four-layer architecture">
          <ul className="space-y-3">
            {LAYERS.map(([t, d]) => (
              <li key={t}>
                <div className="font-semibold text-ink">{t}</div>
                <p className="text-sm text-ink-2">{d}</p>
              </li>
            ))}
          </ul>
        </Card>
        <Card title="Dataset used" subtitle="Kaggle · prosperchuks/fakereal-logo-detection-dataset (v5, CC0 listing)">
          {ds.error && <ErrorNotice error={ds.error} what="the dataset summary" />}
          {audit && (
            <div className="space-y-3 text-sm">
              <div className="grid grid-cols-3 gap-3">
                <Stat label="Genuine" value={audit.class_counts.real} />
                <Stat label="Fake" value={audit.class_counts.fake} hint={`${audit.fake_type_counts.rotate_30} rotated · ${audit.fake_type_counts["scale_0.8"]} rescaled`} />
                <Stat label="Brands" value={audit.n_brands} />
              </div>
              <p className="text-ink-2">
                {audit.duplicates.n_final_groups} leakage-safe groups (each genuine image with its derived fakes, merged with near-duplicate sources) split {splits?.train?.images}/{splits?.val?.images}/{splits?.test?.images} into train/validation/test. Leakage checks:{" "}
                {ds.data?.splits?.main_leakage_checks?.passed ? <Pill tone="accent">passed</Pill> : <Pill tone="warn">see dataset page</Pill>}
              </p>
              <a href="#/dataset" className="text-sm font-medium text-accent underline">
                Dataset intelligence →
              </a>
            </div>
          )}
        </Card>
      </div>

      <Card title="Limitations to keep in mind">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-ink-2">
          <li>Synthetic fakes: performance on real counterfeit logos is unknown and likely much lower.</li>
          <li>Shortcut-prone benchmark: image size and file size alone separate the classes well; the pipeline removes size by resizing, but resampling and corner artifacts remain learnable.</li>
          <li>Small data (825 images, 63 brands); confidence intervals are wide and reported throughout.</li>
          <li>Genuine logos on black backgrounds, rotated or low-resolution uploads can be misread; such cases are surfaced as warnings or INCONCLUSIVE.</li>
          <li>Similarity to a reference image is never proof of authorization.</li>
        </ul>
      </Card>
    </div>
  );
}

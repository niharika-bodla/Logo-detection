import { useState } from "react";
import ImagePicker, { sampleLabel, type Picked } from "../components/ImagePicker";
import { Card, ErrorNotice, KeyValues, Notice, Pill, ProbabilityBar, Spinner, Table, VerdictBadge } from "../components/ui";
import { ColumnBars } from "../components/charts";
import { num, pct, png, postForm, type Analysis, type ApiError } from "../lib/api";
import { historyOptedIn, saveToHistory } from "../lib/history";
import { downloadReport } from "../lib/report";
import { useAppStatus } from "../lib/status";

const PHASES: [string, string][] = [
  ["decode", "Decode & validate (signature, size, EXIF, alpha)"],
  ["normalize_and_gate", "Resize/normalize + input-suitability gate"],
  ["inference", "Model inference (calibrated)"],
  ["interpretation", "Interpretation (explanation)"],
];
const DIAG_LABEL: Record<string, string> = {
  edge_density: "Canny edge density",
  sharpness_log_laplacian_var: "Sharpness (log Laplacian variance)",
  colorfulness: "Colourfulness",
  dominant_hue_degrees: "Dominant hue (degrees)",
  foreground_ratio: "Foreground area ratio",
  n_contours: "External contours",
  solidity: "Largest-shape solidity",
  circularity: "Largest-shape circularity",
  corner_darkness: "Corner grey level (0 = black)",
};

export default function Analyze() {
  const { metadata, health } = useAppStatus();
  const [picked, setPicked] = useState<Picked | null>(null);
  const [modelId, setModelId] = useState("");
  const [explain, setExplain] = useState(true);
  const [brand, setBrand] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const disabled = !health?.ready;

  function pick(p: Picked) {
    if (picked) URL.revokeObjectURL(picked.url);
    setPicked(p);
    setResult(null);
    setError(null);
  }

  async function run() {
    if (!picked) return;
    const form = new FormData();
    form.append("file", picked.file);
    if (modelId) form.append("model_id", modelId);
    if (brand) form.append("expected_brand", brand);
    form.append("explain", String(explain));
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const r = await postForm<Analysis>("/api/v1/analyze-logo", form);
      setResult(r);
      saveToHistory(r);
    } catch (e) {
      setError(e as ApiError);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Analyze Logo</h1>
        <p className="mt-1 max-w-3xl text-sm text-ink-2">
          Upload a logo image. The served model reports whether it resembles the dataset’s <b>genuine</b> images or its <b>synthetic manipulations</b> — or abstains. This is image screening, not brand or product verification.
        </p>
      </header>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,4fr)]">
        <Card title="1 · Choose an image">
          <ImagePicker picked={picked} onPick={pick} maxBytes={metadata?.limits.max_file_bytes} />
        </Card>
        <Card title="2 · Options and run">
          <div className="space-y-4 text-sm">
            <label className="block">
              <span className="font-medium text-ink">Model</span>
              <select value={modelId} onChange={(e) => setModelId(e.target.value)} className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-2" disabled={disabled}>
                <option value="">Served default — {metadata?.available_models.find((m) => m.id === metadata.default_model)?.name ?? "none"}</option>
                {metadata?.available_models
                  .filter((m) => m.id !== metadata.default_model && !m.id.startsWith("dummy"))
                  .map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} (val macro-F1 {m.validation_macro_f1.toFixed(3)})
                    </option>
                  ))}
              </select>
            </label>
            <label className="flex items-start gap-2">
              <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} className="mt-1" />
              <span>
                <span className="font-medium text-ink">Generate explanation</span>
                <span className="block text-xs text-ink-2">Grad-CAM for CNN models; feature importance summary for classical models.</span>
              </span>
            </label>
            {metadata && metadata.reference_brands.length > 0 ? (
              <label className="block">
                <span className="font-medium text-ink">Expected brand (optional reference comparison)</span>
                <select value={brand} onChange={(e) => setBrand(e.target.value)} className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-2">
                  <option value="">No reference comparison</option>
                  {metadata.reference_brands.map((b) => (
                    <option key={b}>{b}</option>
                  ))}
                </select>
                <span className="mt-1 block text-xs text-ink-2">Compares against registered reference images only. Similarity is not verification.</span>
              </label>
            ) : (
              <p className="text-xs text-ink-2">Reference comparison is unavailable: no reference images are registered (see Reference Comparison).</p>
            )}
            <button
              type="button"
              onClick={() => void run()}
              disabled={!picked || busy || disabled}
              className="w-full rounded-lg bg-navy-900 px-4 py-2.5 font-semibold text-white hover:bg-navy-700 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {busy ? "Analyzing…" : "Analyze logo"}
            </button>
            {disabled && <p className="text-xs text-amber-800">Prediction is disabled: no verified trained model is loaded (DEMO-ONLY mode).</p>}
            {busy && <Spinner label="Uploading and running decode → normalize → gate → model → interpretation…" />}
          </div>
        </Card>
      </div>
      {error && <ErrorNotice error={error} what="an analysis" />}
      {result && picked && <Result result={result} picked={picked} />}
    </div>
  );
}

function Result({ result: r, picked }: { result: Analysis; picked: Picked }) {
  const p = r.probabilities;
  const ref = r.reference_comparison;
  const gi = r.explanation.global_feature_group_importance?.groups;
  return (
    <section aria-live="polite" className="print-area space-y-6">
      <Card
        title="Result"
        subtitle={`${r.model.name} · version ${r.model.version}`}
        actions={
          <div className="no-print flex flex-wrap gap-2">
            <button type="button" onClick={() => void downloadReport(r, picked.file)} className="rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium hover:border-accent">
              Download report (HTML)
            </button>
            <button type="button" onClick={() => window.print()} className="rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium hover:border-accent">
              Print / save as PDF
            </button>
          </div>
        }
      >
        <div className="grid gap-6 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div className="space-y-4">
            <VerdictBadge verdict={r.verdict} large />
            {p ? (
              <div>
                <div className="mb-1 flex justify-between text-sm">
                  <span className="text-ink-2">Calibrated P(fake)</span>
                  <span className="tabular font-semibold">{pct(p.fake)}</span>
                </div>
                <ProbabilityBar pFake={p.fake} tau={r.abstention_threshold} muted={!r.probabilities_reliable} />
              </div>
            ) : (
              <Notice tone="warn">The model was not run for this input (see reasons).</Notice>
            )}
            <KeyValues
              rows={[
                ["Research label (argmax)", r.label_for_research ? <Pill tone="neutral">{r.label_for_research}</Pill> : "—"],
                ["P(real) / P(fake)", p ? `${num(p.real, 4)} / ${num(p.fake, 4)}` : "—"],
                ["Confidence vs threshold τ", `${num(r.confidence, 3)} vs ${r.abstention_threshold}`],
                ["Calibration", r.confidence_is_calibrated ? r.calibration_method : `${r.calibration_method} — not calibrated`],
                [
                  "Out-of-distribution check",
                  r.ood.score === null
                    ? "not computed"
                    : `${r.ood.in_distribution ? "in distribution" : "OUT of distribution"} — handcrafted ${r.ood.score} / ${r.ood.threshold}${r.ood.deep_score != null ? `; pretrained-feature ${r.ood.deep_score} / ${r.ood.deep_threshold}` : ""}`,
                ],
                ["Input", `${r.input.format.toUpperCase()} ${r.input.width}×${r.input.height}, ${(r.input.bytes / 1024).toFixed(1)} KB`],
              ]}
            />
            {picked.sample && (
              <Notice tone="neutral" title="Sample ground truth (dataset label)">
                {picked.sample.label} — {sampleLabel(picked.sample)} · {picked.sample.brand}
              </Notice>
            )}
          </div>
          <div className="space-y-3">
            {r.inconclusive_reasons.length > 0 && (
              <Notice tone="warn" title="Why this is inconclusive">
                <ul className="list-disc pl-5">
                  {r.inconclusive_reasons.map((x) => (
                    <li key={x.code}>
                      <b>{x.code}</b>: {x.message}
                    </li>
                  ))}
                </ul>
              </Notice>
            )}
            {r.quality_warnings.length > 0 && (
              <Notice tone="info" title="Input notes">
                <ul className="list-disc pl-5">
                  {r.quality_warnings.map((x) => (
                    <li key={x.code}>{x.message}</li>
                  ))}
                </ul>
              </Notice>
            )}
            <div>
              <h3 className="mb-2 text-sm font-semibold text-ink">Processing phases (measured on the server)</h3>
              <ol className="space-y-1 text-sm">
                {PHASES.map(([k, label]) => (
                  <li key={k} className="flex justify-between gap-3 rounded border border-line px-3 py-1.5">
                    <span className={r.timings_ms[k] === undefined ? "text-muted" : "text-ink"}>{label}</span>
                    <span className="tabular text-ink-2">{r.timings_ms[k] === undefined ? "skipped" : `${r.timings_ms[k].toFixed(1)} ms`}</span>
                  </li>
                ))}
              </ol>
            </div>
            <Notice tone="neutral">{r.disclaimer}</Notice>
          </div>
        </div>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Explanation" subtitle={r.explanation.note}>
          {r.explanation.method === "gradcam" && r.explanation.heatmap_png_base64 ? (
            <div className="flex flex-wrap gap-4">
              <figure>
                <img src={picked.url} alt="Analyzed input" className="h-48 w-48 rounded border border-line object-contain" />
                <figcaption className="mt-1 text-xs text-ink-2">Input</figcaption>
              </figure>
              <figure>
                <img src={png(r.explanation.heatmap_png_base64)} alt={`Grad-CAM heatmap for class ${r.explanation.target_class}`} className="h-48 w-48 rounded border border-line" />
                <figcaption className="mt-1 text-xs text-ink-2">
                  Grad-CAM for “{r.explanation.target_class}” · {r.explanation.layer}
                </figcaption>
              </figure>
            </div>
          ) : gi ? (
            <div>
              <p className="mb-2 text-xs text-ink-2">Validation ROC-AUC drop when each feature family is shuffled (global, not specific to this image):</p>
              <ColumnBars data={Object.entries(gi).map(([k, v]) => ({ name: k, value: v.mean_auc_drop }))} label="ROC-AUC drop" />
            </div>
          ) : (
            <p className="text-sm text-ink-2">No explanation was generated.</p>
          )}
        </Card>
        <Card title="Measured image diagnostics" subtitle="Values for this image vs. the training distribution (5th–95th percentile, median). Observations, not proof of tampering.">
          <Table
            head={["Measurement", "This image", "Training real", "Training fake"]}
            rows={Object.entries(r.diagnostics).map(([k, v]) => {
              const rr = r.diagnostics_reference.real?.[k];
              const fr = r.diagnostics_reference.fake?.[k];
              const fmt = (x?: { p5: number; p50: number; p95: number }) => (x ? `${x.p5.toFixed(2)}–${x.p95.toFixed(2)} (${x.p50.toFixed(2)})` : "—");
              return [DIAG_LABEL[k] ?? k, v === null ? "—" : String(v), fmt(rr), fmt(fr)];
            })}
          />
          {r.diagnostics.corner_darkness !== null && (r.diagnostics.corner_darkness ?? 255) < 30 && (
            <p className="mt-2 text-xs text-amber-800">Dark corners: the dataset’s rotated fakes have black corners, so genuine logos on dark backgrounds can look “fake-like” to the model.</p>
          )}
        </Card>
      </div>

      {ref && (
        <Card title="Reference comparison" subtitle="Measured visual similarity to a registered reference — never official verification.">
          {!ref.available ? (
            <p className="text-sm text-ink-2">{ref.reason}</p>
          ) : (
            <div className="grid gap-4 md:grid-cols-2">
              <KeyValues
                rows={[
                  ["Reference", `${ref.reference.brand} · ${ref.reference.id}`],
                  ["Origin", ref.reference.origin],
                  ["Right to use", ref.reference.right_to_use],
                  ["Verified official artwork", ref.reference.verified_official ? "yes (documented)" : "NO"],
                  ["SSIM unaligned / aligned", `${ref.ssim_unaligned} / ${ref.ssim_aligned ?? "no valid alignment"}`],
                  ["ORB matches / RANSAC inliers", `${ref.orb_matches} / ${ref.orb_ransac_inliers} (${pct(ref.inlier_ratio)})`],
                  ["Colour-histogram correlation", String(ref.color_histogram_correlation)],
                ]}
              />
              <div className="flex flex-wrap gap-3">
                <figure>
                  <img src={`/api/v1/references/${ref.reference.id}/image`} alt="Reference image" className="h-32 w-32 rounded border border-line object-contain" />
                  <figcaption className="text-xs text-ink-2">Reference</figcaption>
                </figure>
                {ref.aligned_query_png_base64 && (
                  <figure>
                    <img src={png(ref.aligned_query_png_base64)} alt="Upload aligned to the reference" className="h-32 w-32 rounded border border-line" />
                    <figcaption className="text-xs text-ink-2">Upload, aligned</figcaption>
                  </figure>
                )}
                {ref.difference_map_png_base64 && (
                  <figure>
                    <img src={png(ref.difference_map_png_base64)} alt="Structural difference map" className="h-32 w-32 rounded border border-line" />
                    <figcaption className="text-xs text-ink-2">1 − SSIM map</figcaption>
                  </figure>
                )}
              </div>
              <ul className="list-disc pl-5 text-xs text-ink-2 md:col-span-2">
                {ref.caveats.map((c) => (
                  <li key={c}>{c}</li>
                ))}
              </ul>
            </div>
          )}
        </Card>
      )}
      <p className="no-print text-xs text-muted">
        {historyOptedIn() ? "A summary of this result was saved to your local history (Reports & History)." : "Nothing was stored. Enable local history on the Reports & History page if you want to keep summaries in this browser."}
      </p>
    </section>
  );
}

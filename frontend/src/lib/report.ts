import type { Analysis } from "./api";

const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c] as string);
const VERDICT = { REAL_LIKE: "Real-like", FAKE_LIKE: "Fake-like", INCONCLUSIVE: "Inconclusive - manual verification required" };

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  });
}

/** A self-contained HTML research report built from the real API result. */
export function reportHtml(r: Analysis, inputDataUrl?: string): string {
  const rows = (pairs: [string, unknown][]) => pairs.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("");
  const reasons = (list: { code: string; message: string }[]) => (list.length ? `<ul>${list.map((x) => `<li><b>${esc(x.code)}</b> - ${esc(x.message)}</li>`).join("")}</ul>` : "<p>None</p>");
  const p = r.probabilities;
  const ref = r.reference_comparison;
  const heat = r.explanation.heatmap_png_base64 ? `<figure><img src="data:image/png;base64,${r.explanation.heatmap_png_base64}" alt="Grad-CAM overlay"/><figcaption>Grad-CAM (${esc(r.explanation.target_class)}): model attention, not proof of forgery.</figcaption></figure>` : "";
  const img = inputDataUrl ? `<figure><img src="${inputDataUrl}" alt="Analyzed image"/><figcaption>Analyzed image</figcaption></figure>` : "";
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>LogoGuard AI analysis report ${esc(r.analysis_id.slice(0, 8))}</title>
<style>body{font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#0f172a;max-width:820px;margin:24px auto;padding:0 16px}
h1{font-size:20px;margin:0}h2{font-size:15px;margin:24px 0 8px;border-bottom:1px solid #e2e8f0;padding-bottom:4px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid #f1f5f9;vertical-align:top}th{width:38%;color:#475569;font-weight:600}
.v{display:inline-block;padding:6px 12px;border-radius:8px;border:1px solid #94a3b8;font-weight:700;font-size:16px;margin-top:8px}
figure{display:inline-block;margin:8px 16px 8px 0}img{max-width:224px;image-rendering:pixelated;border:1px solid #e2e8f0}figcaption{font-size:12px;color:#475569;max-width:224px}
.disc{background:#fffbeb;border:1px solid #fcd34d;padding:10px 12px;border-radius:8px}</style></head><body>
<h1>LogoGuard AI - Fake or Real Logo Detection: analysis report</h1>
<p>Generated ${esc(new Date().toISOString())} from API result <code>${esc(r.analysis_id)}</code> (analysed ${esc(r.timestamp_utc)}).</p>
<div class="v">${esc(VERDICT[r.verdict])}</div>
<h2>Result</h2><table>${rows([
    ["Status", r.status],
    ["Research label (argmax)", r.label_for_research ?? "model not run"],
    ["P(real) / P(fake)", p ? `${p.real.toFixed(4)} / ${p.fake.toFixed(4)}` : "n/a"],
    ["Probabilities reliable", r.probabilities_reliable ? "yes" : "no (see reasons)"],
    ["Confidence / abstention threshold", `${r.confidence ?? "n/a"} / ${r.abstention_threshold}`],
    ["Calibration", `${r.calibration_method}${r.confidence_is_calibrated ? "" : " (NOT calibrated)"}`],
    ["Out-of-distribution (handcrafted / pretrained-feature distance vs threshold)", `${r.ood.score ?? "n/a"} / ${r.ood.threshold}; ${r.ood.deep_score ?? "n/a"} / ${r.ood.deep_threshold ?? "n/a"}`],
  ])}</table>
<h2>Inconclusive reasons</h2>${reasons(r.inconclusive_reasons)}
<h2>Quality warnings</h2>${reasons(r.quality_warnings)}
<h2>Input</h2><table>${rows([
    ["Filename", r.input.filename ?? ""],
    ["Format / size", `${r.input.format} ${r.input.width}x${r.input.height}, ${r.input.bytes} bytes`],
    ["Transparency flattened / EXIF rotated", `${r.input.had_alpha} / ${r.input.exif_rotated}`],
  ])}</table>
<h2>Model</h2><table>${rows([
    ["Model", r.model.name],
    ["Version", r.model.version],
    ["Training dataset", r.model.dataset],
    ["Explanation method", r.explanation.method ?? "none"],
  ])}</table>
<h2>Evidence</h2>${img}${heat}
<table>${rows(Object.entries(r.diagnostics).map(([k, v]) => [k.replace(/_/g, " "), v ?? "n/a"]))}</table>
${ref && ref.available ? `<h2>Reference comparison</h2><table>${rows([["Reference", `${ref.reference.brand} (${ref.reference.id}); origin: ${ref.reference.origin}; verified official: ${ref.reference.verified_official}`], ["SSIM unaligned / aligned", `${ref.ssim_unaligned} / ${ref.ssim_aligned ?? "no valid alignment"}`], ["ORB matches / RANSAC inliers", `${ref.orb_matches} / ${ref.orb_ransac_inliers}`], ["Colour-histogram correlation", ref.color_histogram_correlation]])}</table><p>${ref.caveats.map(esc).join(" ")}</p>` : ""}
<h2>Timings (server, ms)</h2><table>${rows(Object.entries(r.timings_ms))}</table>
<h2>Limitations</h2><p class="disc">${esc(r.disclaimer)} Labels come from a dataset whose "fake" images were generated by rotating or rescaling scraped logos; real counterfeits were not part of training or evaluation. High or low scores are screening signals for manual review, never legal or commercial verification.</p>
</body></html>`;
}

export async function downloadReport(r: Analysis, file?: File | null) {
  const dataUrl = file ? await fileToDataUrl(file).catch(() => undefined) : undefined;
  const url = URL.createObjectURL(new Blob([reportHtml(r, dataUrl)], { type: "text/html" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `logoguard-report-${r.analysis_id.slice(0, 8)}.html`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

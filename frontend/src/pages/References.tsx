import { useState } from "react";
import ImagePicker, { type Picked } from "../components/ImagePicker";
import { Card, ErrorNotice, KeyValues, Notice, Pill, Spinner } from "../components/ui";
import { pct, png, postForm, useApi, type Analysis, type ApiError, type ReferenceMeta } from "../lib/api";
import { useAppStatus } from "../lib/status";

export default function References() {
  const { health } = useAppStatus();
  const refs = useApi<{ references: ReferenceMeta[]; caveats: string[] }>("/api/v1/references");
  const [refId, setRefId] = useState("");
  const [picked, setPicked] = useState<Picked | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const list = refs.data?.references ?? [];

  async function compare() {
    if (!picked || !refId) return;
    const form = new FormData();
    form.append("file", picked.file);
    form.append("reference_id", refId);
    form.append("explain", "false");
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await postForm<Analysis>("/api/v1/analyze-logo", form));
    } catch (e) {
      setError(e as ApiError);
    } finally {
      setBusy(false);
    }
  }

  const c = result?.reference_comparison;
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Brand Reference Comparison</h1>
        <p className="mt-1 max-w-3xl text-sm text-ink-2">
          Optional, secondary module. Measures visual similarity (SSIM, ORB keypoints with RANSAC homography, colour histograms) between an upload and a registered reference image. High similarity is <b>not</b> official verification.
        </p>
      </header>
      {refs.loading && <Spinner />}
      {refs.error && <ErrorNotice error={refs.error} what="references" />}
      {refs.data && list.length === 0 && (
        <Notice tone="info" title="No reference images are registered">
          Reference artwork must have a documented origin and right to use. Register one with{" "}
          <code>python scripts/add_reference.py logo.png --id acme-2024 --brand Acme --origin "…" --right-to-use "…"</code>, or run <code>python scripts/prepare_demo.py</code> to register a few dataset “Genuine” images, clearly labelled as unverified.
        </Notice>
      )}
      {list.length > 0 && (
        <Card title={`Registered references (${list.length})`}>
          <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {list.map((r) => (
              <li key={r.id}>
                <button type="button" onClick={() => setRefId(r.id)} aria-pressed={refId === r.id} className={`flex w-full gap-3 rounded-lg border p-3 text-left ${refId === r.id ? "border-accent bg-accent-soft" : "border-line hover:border-accent"}`}>
                  <img src={`/api/v1/references/${r.id}/image`} alt={`Reference ${r.brand}`} className="pixelated h-16 w-16 rounded border border-line bg-white object-contain" />
                  <span className="min-w-0 text-sm">
                    <span className="block font-semibold">{r.brand}</span>
                    <span className="block truncate text-xs text-ink-2">{r.origin}</span>
                    <span className="mt-1 block">{r.verified_official ? <Pill tone="accent">documented official</Pill> : <Pill tone="warn">not verified official</Pill>}</span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
          <ul className="mt-4 list-disc pl-5 text-xs text-ink-2">
            {refs.data?.caveats.map((x) => (
              <li key={x}>{x}</li>
            ))}
          </ul>
        </Card>
      )}
      {list.length > 0 && (
        <Card title="Compare an image">
          <div className="grid gap-6 lg:grid-cols-2">
            <ImagePicker picked={picked} onPick={(p) => { if (picked) URL.revokeObjectURL(picked.url); setPicked(p); setResult(null); }} />
            <div className="space-y-3 text-sm">
              <p>Selected reference: {refId ? <b>{list.find((r) => r.id === refId)?.brand} ({refId})</b> : <span className="text-ink-2">choose one above</span>}</p>
              <button type="button" onClick={() => void compare()} disabled={!picked || !refId || busy || !health?.ready} className="w-full rounded-lg bg-navy-900 px-4 py-2.5 font-semibold text-white hover:bg-navy-700 disabled:bg-slate-300">
                {busy ? "Comparing…" : "Compare"}
              </button>
              {!health?.ready && <p className="text-xs text-amber-800">Comparison runs through the analysis endpoint, which needs a trained model (DEMO-ONLY mode now).</p>}
              {error && <ErrorNotice error={error} what="the comparison" />}
              {c && c.available && (
                <div className="space-y-3">
                  <KeyValues
                    rows={[
                      ["SSIM (unaligned)", String(c.ssim_unaligned)],
                      ["SSIM (after alignment)", c.ssim_aligned === null ? "no valid homography" : String(c.ssim_aligned)],
                      ["ORB matches / RANSAC inliers", `${c.orb_matches} / ${c.orb_ransac_inliers} (${pct(c.inlier_ratio)})`],
                      ["Colour-histogram correlation", String(c.color_histogram_correlation)],
                      ["Model verdict for the upload", result?.verdict ?? "—"],
                    ]}
                  />
                  <div className="flex flex-wrap gap-3">
                    {c.aligned_query_png_base64 && <img src={png(c.aligned_query_png_base64)} alt="Upload aligned to reference" className="h-32 w-32 rounded border border-line" />}
                    {c.difference_map_png_base64 && <img src={png(c.difference_map_png_base64)} alt="Structural difference map" className="h-32 w-32 rounded border border-line" />}
                  </div>
                </div>
              )}
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}

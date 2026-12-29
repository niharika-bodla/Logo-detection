import { useState } from "react";
import ImagePicker, { type Picked } from "../components/ImagePicker";
import { ColumnBars } from "../components/charts";
import { Card, ErrorNotice, KeyValues, Spinner, Table } from "../components/ui";
import { png, postForm, type ApiError } from "../lib/api";

type LabResult = {
  canvas_size: number;
  stages: { id: string; caption: string; png_base64: string }[];
  normalization: { range: number[]; channel_mean: number[]; channel_std: number[] };
  color_histograms: { hue: number[]; saturation: number[]; value: number[] };
  lbp_histogram: number[];
  diagnostics: Record<string, number | null>;
  feature_vector: { length: number; groups: Record<string, number>; named_values: Record<string, number> };
  input: { filename: string; format: string; width: number; height: number; had_alpha: boolean };
};

const hueColor = (i: number, n: number) => `hsl(${((i + 0.5) * 360) / n} 70% 50%)`;

export default function Lab() {
  const [picked, setPicked] = useState<Picked | null>(null);
  const [busy, setBusy] = useState(false);
  const [data, setData] = useState<LabResult | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  async function pick(p: Picked) {
    if (picked) URL.revokeObjectURL(picked.url);
    setPicked(p);
    const form = new FormData();
    form.append("file", p.file);
    setBusy(true);
    setError(null);
    setData(null);
    try {
      setData(await postForm<LabResult>("/api/v1/processing-lab", form));
    } catch (e) {
      setError(e as ApiError);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Image Processing Laboratory</h1>
        <p className="mt-1 max-w-3xl text-sm text-ink-2">
          Every panel below is computed from <b>your</b> image by the same OpenCV functions the classical model uses (no stored screenshots). Works even without a trained model.
        </p>
      </header>
      <Card title="Choose an image">
        <ImagePicker picked={picked} onPick={(p) => void pick(p)} />
      </Card>
      {busy && <Spinner label="Running the preprocessing and feature pipeline…" />}
      {error && <ErrorNotice error={error} what="the processing lab" />}
      {data && (
        <>
          <Card title="Pipeline stages" subtitle={`Canvas ${data.canvas_size}×${data.canvas_size}px · input ${data.input.format.toUpperCase()} ${data.input.width}×${data.input.height}${data.input.had_alpha ? " · transparency flattened" : ""}`}>
            <ul className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
              {data.stages.map((s, i) => (
                <li key={s.id}>
                  <figure>
                    <img src={png(s.png_base64)} alt={s.caption} className="pixelated aspect-square w-full rounded border border-line bg-slate-50 object-contain" />
                    <figcaption className="mt-1 text-xs text-ink-2">
                      <span className="font-semibold text-ink">
                        {i + 1}. {s.id.replace(/_/g, " ")}
                      </span>{" "}
                      — {s.caption}
                    </figcaption>
                  </figure>
                </li>
              ))}
            </ul>
          </Card>
          <div className="grid gap-6 lg:grid-cols-3">
            <Card title="Hue histogram" subtitle="12 bins of 30°, as used by the model (bar colour = bin hue). White, grey and black pixels have hue 0, so they land in the first bin.">
              <ColumnBars data={data.color_histograms.hue.map((v, i) => ({ name: `${i * 30}°`, value: v, color: hueColor(i, 12) }))} label="share of pixels" />
            </Card>
            <Card title="Saturation & value" subtitle="8 bins each">
              <ColumnBars data={data.color_histograms.saturation.map((v, i) => ({ name: `S${i}`, value: v }))} label="saturation share" height={120} />
              <ColumnBars data={data.color_histograms.value.map((v, i) => ({ name: `V${i}`, value: v, color: "#64748b" }))} label="value share" height={120} />
            </Card>
            <Card title="Texture (LBP) histogram" subtitle="0–8 = uniform patterns, 9 = non-uniform">
              <ColumnBars data={data.lbp_histogram.map((v, i) => ({ name: String(i), value: v }))} label="share of pixels" />
            </Card>
          </div>
          <div className="grid gap-6 lg:grid-cols-2">
            <Card title="Normalization & shape descriptors">
              <KeyValues
                rows={[
                  ["Pixel range after /255", data.normalization.range.join(" – ")],
                  ["Channel mean (R, G, B)", data.normalization.channel_mean.join(", ")],
                  ["Channel std (R, G, B)", data.normalization.channel_std.join(", ")],
                  ...Object.entries(data.diagnostics).map(([k, v]) => [k.replace(/_/g, " "), v === null ? "—" : String(v)] as [string, string]),
                ]}
              />
            </Card>
            <Card title="Feature vector" subtitle={`${data.feature_vector.length} features · ${Object.entries(data.feature_vector.groups).map(([k, v]) => `${k} ${v}`).join(" · ")}`}>
              <details>
                <summary className="cursor-pointer text-sm font-medium">Show the {Object.keys(data.feature_vector.named_values).length} non-HOG values</summary>
                <div className="mt-3 max-h-96 overflow-y-auto">
                  <Table head={["Feature", "Value"]} rows={Object.entries(data.feature_vector.named_values).map(([k, v]) => [<code key={k}>{k}</code>, v])} />
                </div>
              </details>
              <p className="mt-3 text-xs text-ink-2">The 324 HOG values describe gradient orientations in 3×3 overlapping blocks of the 64×64 grayscale image (panel “hog cells”).</p>
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

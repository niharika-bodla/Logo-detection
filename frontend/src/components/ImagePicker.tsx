import { useState } from "react";
import { useApi, type Sample, type SamplesResponse } from "../lib/api";

export type Picked = { file: File; url: string; width: number; height: number; sample?: Sample };

const ACCEPT = ["image/png", "image/jpeg", "image/webp"];
const TYPE_LABEL: Record<string, string> = { none: "genuine", rotate_30: "fake · rotated", "scale_0.8": "fake · rescaled" };

export function sampleLabel(s: Sample) {
  return TYPE_LABEL[s.fake_type] ?? s.fake_type;
}

/** Drag-and-drop / file-picker with client-side validation, plus held-out test samples. */
export default function ImagePicker({ picked, onPick, maxBytes = 5 * 2 ** 20, showSamples = true }: { picked: Picked | null; onPick: (p: Picked) => void; maxBytes?: number; showSamples?: boolean }) {
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const samples = useApi<SamplesResponse>(showSamples ? "/api/v1/datasets/samples?split=test&per_type=4" : null);

  async function accept(file: File, sample?: Sample) {
    setError(null);
    if (!ACCEPT.includes(file.type) && !/\.(png|jpe?g|webp)$/i.test(file.name)) {
      setError("Only PNG, JPEG or WebP images are accepted.");
      return;
    }
    if (file.size > maxBytes) {
      setError(`This file is ${(file.size / 2 ** 20).toFixed(1)} MB; the limit is ${(maxBytes / 2 ** 20).toFixed(0)} MB.`);
      return;
    }
    const url = URL.createObjectURL(file);
    const dims = await new Promise<{ w: number; h: number } | null>((resolve) => {
      const img = new Image();
      img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight });
      img.onerror = () => resolve(null);
      img.src = url;
    });
    if (!dims) {
      URL.revokeObjectURL(url);
      setError("Your browser could not decode this file as an image.");
      return;
    }
    onPick({ file, url, width: dims.w, height: dims.h, sample });
  }

  async function pickSample(s: Sample) {
    try {
      const blob = await (await fetch(s.url)).blob();
      await accept(new File([blob], `${s.brand}-${s.fake_type}-${s.image_id}.jpg`, { type: "image/jpeg" }), s);
    } catch {
      setError("Could not load the sample image from the API.");
    }
  }

  return (
    <div className="space-y-4">
      <label
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void accept(f);
        }}
        className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors focus-within:ring-4 focus-within:ring-cyan-200 ${dragging ? "border-accent bg-accent-soft" : "border-slate-300 bg-slate-50 hover:border-accent"}`}
      >
        <input
          type="file"
          accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
          className="sr-only"
          aria-describedby="picker-help"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void accept(f);
            e.target.value = "";
          }}
        />
        <span className="text-sm font-semibold text-ink">Drop a logo image here, or click to choose a file</span>
        <span id="picker-help" className="text-xs text-ink-2">
          PNG, JPEG or WebP · up to {(maxBytes / 2 ** 20).toFixed(0)} MB · tightly cropped logos work best
        </span>
      </label>
      {error && (
        <p role="alert" className="text-sm text-red-700">
          {error}
        </p>
      )}
      {picked && (
        <div className="flex items-center gap-4 rounded-lg border border-line bg-white p-3">
          <img src={picked.url} alt="Selected image preview" className="h-20 w-20 rounded border border-line bg-[repeating-conic-gradient(#e2e8f0_0_25%,#fff_0_50%)] bg-[length:12px_12px] object-contain" />
          <div className="min-w-0 text-sm">
            <div className="truncate font-medium text-ink">{picked.file.name}</div>
            <div className="text-ink-2">
              {picked.width}×{picked.height}px · {(picked.file.size / 1024).toFixed(1)} KB · {picked.file.type || "unknown type"}
            </div>
            {picked.width !== picked.height && <div className="text-xs text-ink-2">Non-square: it will be padded to a square with its border colour.</div>}
            {Math.min(picked.width, picked.height) < 56 && <div className="text-xs text-amber-800">Very small image: upscaling blur can resemble the dataset’s rescaled fakes.</div>}
            {picked.sample && (
              <div className="text-xs text-ink-2">
                Sample data (test split, never used for training): {picked.sample.brand} · dataset label <b>{picked.sample.label}</b> ({sampleLabel(picked.sample)})
              </div>
            )}
          </div>
        </div>
      )}
      {showSamples && samples.data && samples.data.samples.length > 0 && (
        <details className="rounded-lg border border-line bg-white p-3">
          <summary className="cursor-pointer text-sm font-medium text-ink">Or try a held-out test sample ({samples.data.samples.length})</summary>
          <p className="mt-2 text-xs text-ink-2">{samples.data.note}</p>
          <ul className="mt-3 grid grid-cols-3 gap-2 sm:grid-cols-6">
            {samples.data.samples.map((s) => (
              <li key={s.image_id}>
                <button type="button" onClick={() => void pickSample(s)} className="w-full rounded-md border border-line p-1 text-left hover:border-accent" aria-label={`Use sample ${s.brand}, ${sampleLabel(s)}`}>
                  <img src={s.url} alt="" className="pixelated mx-auto h-14 w-14 object-contain" />
                  <span className="block truncate text-[11px] text-ink-2">{s.brand}</span>
                  <span className="block truncate text-[11px] font-medium text-ink">{sampleLabel(s)}</span>
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

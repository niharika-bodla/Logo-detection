import { sampleLabel } from "../components/ImagePicker";
import { Card, ErrorNotice, KeyValues, Notice, Pill, Spinner, Stat, Table } from "../components/ui";
import { useApi, type Json, type SamplesResponse } from "../lib/api";

const FIG_CAPTION: Record<string, string> = {
  "class_composition.png": "Images per class and generation type",
  "feature_distributions.png": "Corner darkness, sharpness, edge density and colourfulness by generation type",
  "phash_distances.png": "Perceptual-hash distances: rescaled fakes are near-copies of their source; rotation breaks the hash",
  "robustness.png": "Synthetic robustness set: how benign transforms move genuine test logos",
  "samples_derivation_groups.png": "Derivation groups: genuine image, its rotated and rescaled fakes (local only; contains trademark logos)",
};

export default function Dataset() {
  const ds = useApi<Json>("/api/v1/datasets/summary");
  const samples = useApi<SamplesResponse>("/api/v1/datasets/samples?split=all&per_type=6");
  if (ds.loading) return <Spinner />;
  if (ds.error) return <ErrorNotice error={ds.error} what="the dataset summary" />;
  const a = ds.data.audit;
  const s = ds.data.splits;
  const d = a.duplicates;
  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Dataset Intelligence</h1>
        <p className="mt-1 max-w-3xl text-sm text-ink-2">Measured from the downloaded files by the audit scripts (scripts/build_manifest.py, scripts/audit_datasets.py, ml/split.py).</p>
      </header>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <Stat label="Images (valid)" value={`${a.n_valid}/${a.n_files}`} />
        <Stat label="Genuine / fake" value={`${a.class_counts.real} / ${a.class_counts.fake}`} hint={`imbalance ${a.imbalance_ratio_fake_to_real} fake : 1 real`} />
        <Stat label="Brands" value={a.n_brands} hint={`${a.images_per_brand.min}–${a.images_per_brand.max} images each`} />
        <Stat label="Leakage-safe groups" value={d.n_final_groups} hint={`from ${d.n_derivation_groups} derivation groups`} />
        <Stat label="Exact duplicate sets" value={a.exact_duplicate_sets.length} hint={`${a.exact_duplicates_across_labels.length} across labels`} />
      </div>

      <Card title="Provenance and label meaning">
        <KeyValues
          rows={[
            ["Source", <a key="s" className="text-accent underline" href={ds.data.sources.primary} target="_blank" rel="noreferrer">{ds.data.sources.primary}</a>],
            ["Licence (per listing)", ds.data.sources.license_per_listing],
            ["Label source", "file_mapping.csv shipped in the dataset (Genuine / Fake); every row matched a file and its folder"],
            ["How fakes were made", <span key="g">Upstream <a className="text-accent underline" href={ds.data.sources.generator_code} target="_blank" rel="noreferrer">fake_logo_gen.py</a>: 30° cv2.warpAffine rotation (black corners) and 0.8× cv2.resize (prefix scal_)</span>],
            ["Archive SHA-256", <code key="h" className="break-all text-xs">{ds.data.download_record?.archive_sha256 ?? "not recorded"}</code>],
            ["Retrieved", ds.data.download_record?.retrieved_utc ?? "—"],
            ["Formats / modes", `${JSON.stringify(a.formats)} · ${JSON.stringify(a.modes)} · alpha ${a.with_alpha} · EXIF ${a.with_exif}`],
          ]}
        />
        <div className="mt-4">
          <Notice tone="warn" title="Shortcut warning">
            All genuine images are 70×70, rotated fakes 70×70 and rescaled fakes 56×56. A metadata-only classifier (width, height, file bytes) reaches{" "}
            <b>{a.shortcut_probes_group_cv["metadata_width_height_bytes/logistic_regression"].balanced_accuracy.mean}</b> balanced accuracy under group CV. The image pipeline resizes every input to a fixed canvas so raw size is not a feature, but resampling blur and black rotation corners remain learnable.
          </Notice>
        </div>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Image sizes by generation type">
          <Table head={["Type", "Width × height", "Images"]} rows={a.sizes_by_fake_type.map((r: Json) => [r.fake_type, `${r.width}×${r.height}`, r.count])} />
        </Card>
        <Card title="Duplicates and near-duplicates" subtitle={`pHash ≤ ${d.thresholds.phash_max} and dHash ≤ ${d.thresholds.dhash_max} of 64 bits`}>
          <KeyValues
            rows={[
              ["Genuine near-duplicate pairs", `${d.genuine_near_duplicate_pairs} (cross-brand: ${d.genuine_near_duplicate_pairs_cross_brand})`],
              ["Groups merged because of near-duplicates", d.groups_merged_by_near_duplicates],
              ["Rotated-fake hash matches excluded", `${d.rotated_fake_matches_excluded_as_corner_artifact} (similarity caused by black corners, not content)`],
              ["pHash genuine → own rescaled fake (median)", d.phash_distance_genuine_to_own_scaled_fake.median],
              ["pHash genuine → own rotated fake (median)", d.phash_distance_genuine_to_own_rotated_fake.median],
              ["Group sizes", Object.entries(d.group_size_distribution).map(([k, v]) => `${v}×${k}`).join(", ")],
            ]}
          />
        </Card>
      </div>

      {s && (
        <Card title="Splits" subtitle={`Unit of assignment: ${s.unit_of_assignment}; seed ${s.seed}`}>
          <Table
            head={["Partition", "Images", "Real", "Fake", "Rotated / rescaled", "Groups", "Brands"]}
            rows={["train", "val", "test"].map((p) => [p, s.main[p].images, s.main[p].real, s.main[p].fake, `${s.main[p].by_fake_type.rotate_30} / ${s.main[p].by_fake_type["scale_0.8"]}`, s.main[p].groups, s.main[p].brands])}
          />
          <div className="mt-3 flex flex-wrap gap-2 text-sm">
            {Object.entries(s.main_leakage_checks).filter(([k]) => k !== "passed").map(([k, v]) => (
              <Pill key={k} tone={v === 0 ? "accent" : "warn"}>
                {k.replace(/_/g, " ")}: {String(v)}
              </Pill>
            ))}
          </div>
          <p className="mt-3 text-sm text-ink-2">
            {s.test_brands_also_in_train} of {s.main.test.brands} test brands also occur in training (seen-brand evaluation). Generalisation to unseen brands is measured separately with 5 brand-disjoint folds (Model Comparison page).
          </p>
        </Card>
      )}

      <Card title="Exploratory figures">
        <ul className="grid gap-6 lg:grid-cols-2">
          {(ds.data.figures as string[]).map((f) => (
            <li key={f}>
              <figure>
                <img src={`/api/v1/reports/figures/${f}`} alt={FIG_CAPTION[f] ?? f} className="w-full rounded border border-line bg-white" loading="lazy" />
                <figcaption className="mt-1 text-xs text-ink-2">{FIG_CAPTION[f] ?? f}</figcaption>
              </figure>
            </li>
          ))}
        </ul>
      </Card>

      <Card title="Sample gallery" subtitle={samples.data?.note}>
        {samples.data && samples.data.samples.length > 0 ? (
          <ul className="grid grid-cols-3 gap-3 sm:grid-cols-6 lg:grid-cols-9">
            {samples.data.samples.map((x) => (
              <li key={x.image_id} className="rounded border border-line p-1 text-center">
                <img src={x.url} alt={`${x.brand}, ${sampleLabel(x)}`} className="pixelated mx-auto h-16 w-16 object-contain" loading="lazy" />
                <div className="truncate text-[11px] text-ink-2">{x.brand}</div>
                <div className="text-[11px] font-medium">{sampleLabel(x)}</div>
                <div className="text-[10px] text-muted">{x.split}</div>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-ink-2">Dataset images are not available locally.</p>
        )}
      </Card>

      <Card title="Data ethics and limitations">
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-ink-2">
          {(a.notes as string[]).map((n) => (
            <li key={n}>{n}</li>
          ))}
          <li>Logos are trademarks of their owners; the dataset is used for non-commercial academic research and is not redistributed in the repository.</li>
          <li>No independent verification of the “genuine” images’ provenance exists; some may be outdated or unofficial variants.</li>
        </ul>
      </Card>
    </div>
  );
}

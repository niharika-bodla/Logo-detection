import { useEffect, useState } from "react";

export type Reason = { code: string; message: string };
export type Range = { p5: number; p50: number; p95: number };

export type Analysis = {
  analysis_id: string;
  status: "ANALYZED" | "INCONCLUSIVE";
  verdict: "REAL_LIKE" | "FAKE_LIKE" | "INCONCLUSIVE";
  label_for_research: "real" | "fake" | null;
  probabilities: { real: number; fake: number } | null;
  probabilities_reliable: boolean;
  confidence: number | null;
  confidence_is_calibrated: boolean;
  calibration_method: string;
  abstention_threshold: number;
  inconclusive_reasons: Reason[];
  quality_warnings: Reason[];
  input: { filename?: string; format: string; width: number; height: number; had_alpha: boolean; exif_rotated: boolean; bytes: number };
  ood: { score: number | null; threshold: number; deep_score?: number | null; deep_threshold?: number | null; in_distribution: boolean };
  model: { id: string; name: string; version: string; family: string; dataset: string; is_default: boolean };
  diagnostics: Record<string, number | null>;
  diagnostics_reference: Record<"real" | "fake", Record<string, Range>>;
  explanation: {
    available: boolean;
    method: "gradcam" | "feature_summary" | null;
    note?: string;
    heatmap_png_base64?: string;
    target_class?: string;
    layer?: string;
    global_feature_group_importance?: { groups: Record<string, { mean_auc_drop: number; std: number; n_features: number }> } | null;
    top_features?: { feature: string; mean_auc_drop: number }[] | null;
  };
  reference_comparison: ReferenceComparison | null;
  timings_ms: Record<string, number>;
  disclaimer: string;
  timestamp_utc: string;
};

export type ReferenceMeta = {
  id: string; brand: string; origin: string; right_to_use: string; variant: string; captured_date: string;
  verified_official: boolean; width: number; height: number;
};

export type ReferenceComparison =
  | { available: false; reason: string }
  | {
      available: true; reference: ReferenceMeta; n_references_compared: number; ssim_unaligned: number; ssim_aligned: number | null;
      orb_matches: number; orb_ransac_inliers: number; inlier_ratio: number; homography_found: boolean; color_histogram_correlation: number;
      aligned_query_png_base64: string | null; difference_map_png_base64: string | null; caveats: string[];
    };

export type Health = {
  status: "ready" | "demo_only"; ready: boolean; demo_only: boolean; model_loaded: boolean; input_gate_ready: boolean; api_version: string;
  default_model: { id: string; name: string; version: string; family: string } | null;
  artifact_provenance: { artifact: string; sha256: string; trained_utc: string; dataset: string; selection_objective?: string } | null;
};

export type ModelInfo = {
  id: string; name: string; family: string; version: string; abstention_tau: number; validation_macro_f1: number;
  test_macro_f1: number; latency_ms_median: number; explanation: string;
};

export type Metadata = {
  title: string; supported_types: string[]; default_model: string | null; available_models: ModelInfo[]; reference_brands: string[];
  demo_only: boolean; disclaimer: string; classes: Record<string, string>; verdicts: Record<string, string>;
  limits: { max_file_bytes: number; max_pixels: number; min_side_px: number; max_aspect_ratio: number; max_batch_files: number };
  uncertainty_rules: Record<string, unknown>;
};

export class ApiError extends Error {
  status: number;
  code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function handle<T>(r: Response): Promise<T> {
  let body: unknown = null;
  try {
    body = await r.json();
  } catch {
    /* non-JSON body */
  }
  if (!r.ok) {
    const e = (body as { error?: { code?: string; message?: string } } | null)?.error;
    throw new ApiError(r.status, e?.code ?? `HTTP_${r.status}`, e?.message ?? `Request failed (${r.status}).`);
  }
  return body as T;
}

function asApiError(e: unknown): ApiError {
  return e instanceof ApiError ? e : new ApiError(0, "NETWORK_ERROR", "Cannot reach the LogoGuard API. Is the backend running on port 8000?");
}

export async function getJson<T>(path: string): Promise<T> {
  try {
    return await handle<T>(await fetch(path));
  } catch (e) {
    throw asApiError(e);
  }
}

export async function postForm<T>(path: string, form: FormData): Promise<T> {
  try {
    return await handle<T>(await fetch(path, { method: "POST", body: form }));
  } catch (e) {
    throw asApiError(e);
  }
}

/** Fetch JSON for `path`; state is keyed by path so no synchronous setState happens in the effect. */
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<{ key: string | null; data?: T; error?: ApiError }>({ key: null });
  const [nonce, setNonce] = useState(0);
  const key = path ? `${path}#${nonce}` : null;
  useEffect(() => {
    if (!path) return;
    let alive = true;
    const k = `${path}#${nonce}`;
    getJson<T>(path).then(
      (data) => {
        if (alive) setState({ key: k, data });
      },
      (error) => {
        if (alive) setState({ key: k, error: asApiError(error) });
      },
    );
    return () => {
      alive = false;
    };
  }, [path, nonce]);
  const fresh = state.key === key;
  return { data: fresh ? state.data : undefined, error: fresh ? state.error : undefined, loading: key !== null && !fresh, reload: () => setNonce((n) => n + 1) };
}

export const pct = (v: number | null | undefined, digits = 1) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(digits)}%`);
export const num = (v: number | null | undefined, digits = 3) => (v === null || v === undefined ? "—" : v.toFixed(digits));
export const png = (b64: string) => `data:image/png;base64,${b64}`;

// ---- report / metrics payloads (subset of the fields the UI renders)
export type Metrics = {
  n: number; accuracy: number; balanced_accuracy: number; macro_f1: number; weighted_f1: number; macro_precision: number; macro_recall: number;
  per_class: Record<"real" | "fake", { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix: { labels: string[]; rows_true_cols_pred: number[][] };
  false_real: { count: number; rate: number | null }; false_fake: { count: number; rate: number | null };
  brier: number; reliability: { bins: { mean_predicted_fake: number; fraction_fake: number; count: number }[]; ece: number };
  roc_auc?: number; pr_auc?: number; roc_curve?: { x: number; y: number }[]; pr_curve?: { x: number; y: number }[];
};
export type CI = { low: number; high: number };
export type ModelReport = {
  model_id: string; display_name: string; family: string; status: string; version: string; trained_utc: string; artifact: string; artifact_sha256: string;
  input?: string; architecture?: string; pretrained?: string | null; use_denoise?: boolean; best_params?: Record<string, unknown>;
  cv_train_only?: Record<string, { mean: number; std: number } | number | string>;
  calibration: string; temperature?: number; abstention: { tau: number; target_reached: boolean; rule: string };
  validation: Metrics; test: Metrics; test_bootstrap_ci: Record<string, CI | number | string>;
  test_selective: { tau: number; coverage: number; n_inconclusive: number; selective_accuracy: number | null; accuracy_without_abstention: number; false_real_after_abstention: number; risk_coverage_curve: { tau: number; coverage: number; selective_accuracy: number | null }[] };
  test_subgroups: { by_fake_type: Record<string, { n: number; accuracy: number; meaning: string }>; brands_with_errors: { brand: string; n: number; accuracy: number }[]; n_brands: number };
  latency_ms: { median: number; p95: number }; model_size_kb?: number; n_parameters?: number | null; train_time_s?: number; peak_rss_mb?: number | null;
  history?: { epoch: number; stage: string; train_loss: number; val_loss: number; train_acc: number; val_acc: number }[];
  training?: Record<string, unknown>;
  permutation_importance_groups?: { baseline_validation_roc_auc: number; groups: Record<string, { mean_auc_drop: number; std: number; n_features: number }> };
  permutation_importance_top_features?: { feature: string; mean_auc_drop: number; std: number }[];
  environment?: Record<string, unknown>;
};
export type ComparisonRow = {
  model_id: string; display_name: string; family: string; val_macro_f1: number; test_accuracy: number; test_balanced_accuracy: number; test_macro_f1: number;
  test_precision_fake: number; test_recall_fake: number; test_roc_auc: number | null; test_pr_auc: number | null; test_brier: number;
  test_false_real: { count: number; rate: number | null }; test_false_fake: { count: number; rate: number | null }; test_macro_f1_ci95: [number, number] | null;
  abstention_tau: number; test_coverage: number; test_selective_accuracy: number | null; latency_ms_median: number; model_size_kb: number | null; n_parameters: number | null;
};
export type Comparison = {
  generated_utc: string; selection_objective: string; selected_model: string; table: ComparisonRow[]; not_trained: string[];
  hypothesis_test: null | { question: string; h0: string; comparison: { model_a: string; model_b: string; n_test: number; a_correct_b_wrong: number; b_correct_a_wrong: number; mcnemar_exact_p_value: number; macro_f1_a: number; macro_f1_b: number; macro_f1_difference_ci95: [number, number] } };
};
export type MetricsResponse = { comparison: Comparison | null; models: ModelReport[]; untrained_status: { model_id: string; reason: string }[]; served_default: string | null };
export type Sample = { image_id: string; brand: string; label: "real" | "fake"; fake_type: string; split: string; url: string };
export type SamplesResponse = { samples: Sample[]; note?: string };
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Json = any;

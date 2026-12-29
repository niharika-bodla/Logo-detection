import { useState } from "react";
import { ConfusionMatrix, CurveChart, MetricBars, TrainingCurves, ColumnBars } from "../components/charts";
import { Card, ErrorNotice, KeyValues, Notice, Pill, Spinner, Table } from "../components/ui";
import { num, pct, useApi, type Json, type MetricsResponse, type ModelReport } from "../lib/api";

const ALL = ["dummy_majority", "dummy_stratified", "logistic_regression", "svm_rbf", "random_forest", "hist_gradient_boosting", "scratch_cnn", "mobilenet_v3_small_transfer"];
const TYPE = { none: "genuine (specificity)", rotate_30: "rotated fakes (detection)", "scale_0.8": "rescaled fakes (detection)" } as Record<string, string>;

export default function Models() {
  const m = useApi<MetricsResponse>("/api/v1/models/metrics");
  const ex = useApi<Json>("/api/v1/experiments");
  const [sel, setSel] = useState<string | null>(null);
  if (m.loading) return <Spinner />;
  if (m.error) return <ErrorNotice error={m.error} what="model metrics" />;
  const cmp = m.data?.comparison;
  const reports = m.data?.models ?? [];
  if (!cmp)
    return (
      <Notice tone="warn" title="No trained models yet">
        Run <code>python scripts/run_all.py</code> to train and evaluate the models; this page only shows generated reports.
      </Notice>
    );
  const chosen = reports.find((r) => r.model_id === (sel ?? cmp.selected_model)) ?? reports[0];
  const trainedIds = new Set(cmp.table.map((r) => r.model_id));
  const untrained = (m.data?.untrained_status ?? []).reduce<Record<string, string>>((a, s) => ({ ...a, [s.model_id]: s.reason }), {});

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-ink">Model Comparison Laboratory</h1>
        <p className="mt-1 max-w-3xl text-sm text-ink-2">
          All numbers are read from generated evaluation reports ({new Date(cmp.generated_utc).toLocaleString()}). Test split: grouped, untouched until final scoring. Selection rule: {cmp.selection_objective}
        </p>
      </header>

      <Card title="Comparison (test split unless stated)">
        <Table
          caption="Model comparison"
          head={["Model", "Val macro-F1", "Accuracy", "Balanced acc.", "Macro-F1 (95% CI)", "ROC-AUC", "False real", "False fake", "Brier", "τ / coverage", "Latency"]}
          rows={[
            ...cmp.table.map((r) => [
              <span key="n" className="font-medium">
                {r.display_name} {r.model_id === cmp.selected_model && <Pill tone="accent">served</Pill>}
              </span>,
              num(r.val_macro_f1, 3),
              pct(r.test_accuracy),
              num(r.test_balanced_accuracy, 3),
              `${num(r.test_macro_f1, 3)}${r.test_macro_f1_ci95 ? ` (${num(r.test_macro_f1_ci95[0], 2)}–${num(r.test_macro_f1_ci95[1], 2)})` : ""}`,
              num(r.test_roc_auc, 3),
              `${r.test_false_real.count} (${pct(r.test_false_real.rate, 0)})`,
              `${r.test_false_fake.count} (${pct(r.test_false_fake.rate, 0)})`,
              num(r.test_brier, 3),
              `${r.abstention_tau} / ${pct(r.test_coverage, 0)}`,
              `${r.latency_ms_median.toFixed(1)} ms`,
            ]),
            ...ALL.filter((id) => !trainedIds.has(id)).map((id) => [
              <span key="n" className="text-muted">
                {id} <Pill tone="muted">NOT TRAINED</Pill>
              </span>,
              <span key="r" className="text-xs text-muted">
                {untrained[id] ?? "not run in this pipeline execution"}
              </span>,
              "",
              "",
              "",
              "",
              "",
              "",
              "",
              "",
              "",
            ]),
          ]}
        />
        <p className="mt-2 text-xs text-ink-2">False real = fake image predicted real (the costly miss for screening). τ = abstention threshold chosen on validation; coverage = share of test images that received a verdict.</p>
      </Card>

      <Card title="Test macro-F1 with 95% group-bootstrap CI">
        <MetricBars rows={cmp.table.map((r) => ({ name: r.display_name, value: r.test_macro_f1, low: r.test_macro_f1_ci95?.[0], high: r.test_macro_f1_ci95?.[1], highlight: r.model_id === cmp.selected_model }))} label="macro-F1" />
      </Card>

      {cmp.hypothesis_test && (
        <Card title="Hypothesis test: transfer learning vs best handcrafted-feature model" subtitle={cmp.hypothesis_test.question}>
          <KeyValues
            rows={[
              ["Compared", `${cmp.hypothesis_test.comparison.model_a} (A) vs ${cmp.hypothesis_test.comparison.model_b} (B), n=${cmp.hypothesis_test.comparison.n_test}`],
              ["Macro-F1 A / B", `${cmp.hypothesis_test.comparison.macro_f1_a} / ${cmp.hypothesis_test.comparison.macro_f1_b}`],
              ["Difference A−B, 95% CI", cmp.hypothesis_test.comparison.macro_f1_difference_ci95.join(" to ")],
              ["Discordant pairs (A right/B wrong, B right/A wrong)", `${cmp.hypothesis_test.comparison.a_correct_b_wrong} / ${cmp.hypothesis_test.comparison.b_correct_a_wrong}`],
              ["Exact McNemar p-value", String(cmp.hypothesis_test.comparison.mcnemar_exact_p_value)],
              ["H0", cmp.hypothesis_test.h0],
            ]}
          />
        </Card>
      )}

      <Card
        title="Model detail"
        actions={
          <label className="text-sm">
            <span className="sr-only">Model</span>
            <select value={chosen.model_id} onChange={(e) => setSel(e.target.value)} className="rounded-md border border-slate-300 bg-white px-3 py-1.5">
              {reports.map((r) => (
                <option key={r.model_id} value={r.model_id}>
                  {r.display_name}
                </option>
              ))}
            </select>
          </label>
        }
      >
        <ModelDetail r={chosen} />
      </Card>

      {ex.data && <Experiments ex={ex.data} />}
    </div>
  );
}

function ModelDetail({ r }: { r: ModelReport }) {
  const t = r.test;
  const cv = r.cv_train_only as Record<string, { mean: number; std: number }> | undefined;
  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        <KeyValues
          rows={[
            ["Version", <code key="v">{r.version}</code>],
            ["Family / input", `${r.family} · ${r.input ?? ""}`],
            ["Calibration", `${r.calibration}${r.temperature ? ` (T = ${r.temperature})` : ""}`],
            ["Abstention", `τ = ${r.abstention.tau} — ${r.abstention.rule}${r.abstention.target_reached ? "" : " (target not reached)"}`],
            ["Training-only CV macro-F1", cv?.f1_macro ? `${cv.f1_macro.mean} ± ${cv.f1_macro.std}` : "— (CNN: early stopping on validation)"],
            ["Validation macro-F1 / test macro-F1", `${r.validation.macro_f1} / ${t.macro_f1}`],
            ["Test precision / recall (fake)", `${t.per_class.fake.precision} / ${t.per_class.fake.recall}`],
            ["Test ROC-AUC / PR-AUC / Brier / ECE", `${num(t.roc_auc)} / ${num(t.pr_auc)} / ${t.brier} / ${t.reliability.ece}`],
            ["Selective accuracy at τ (test)", `${num(r.test_selective.selective_accuracy)} on ${pct(r.test_selective.coverage)} coverage (${r.test_selective.n_inconclusive} inconclusive)`],
            ["Latency (median / p95)", `${r.latency_ms.median} / ${r.latency_ms.p95} ms per image, CPU`],
            ["Size / parameters / train time", `${r.model_size_kb ?? "—"} KB · ${r.n_parameters?.toLocaleString() ?? "n/a"} · ${r.train_time_s ?? "—"} s`],
            ["Hyper-parameters", r.best_params ? <code key="p">{JSON.stringify(r.best_params)}</code> : "see training config"],
          ]}
        />
        <div className="space-y-4">
          <div>
            <h3 className="mb-2 text-sm font-semibold">Test confusion matrix</h3>
            <ConfusionMatrix cm={t.confusion_matrix.rows_true_cols_pred} />
          </div>
          <div>
            <h3 className="mb-2 text-sm font-semibold">Test accuracy by image type</h3>
            <Table head={["Type", "n", "Accuracy"]} rows={Object.entries(r.test_subgroups.by_fake_type).map(([k, v]) => [TYPE[k] ?? k, v.n, pct(v.accuracy)])} />
          </div>
        </div>
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        {t.roc_curve && (
          <div>
            <h3 className="text-sm font-semibold">ROC curve (test) · AUC {num(t.roc_auc)}</h3>
            <CurveChart points={t.roc_curve} xLabel="false-positive rate" yLabel="true-positive rate" diagonal name="ROC" />
          </div>
        )}
        {t.pr_curve && (
          <div>
            <h3 className="text-sm font-semibold">Precision–recall (test, fake = positive) · AP {num(t.pr_auc)}</h3>
            <CurveChart points={t.pr_curve} xLabel="recall" yLabel="precision" name="PR" />
          </div>
        )}
        <div>
          <h3 className="text-sm font-semibold">Reliability (test) · ECE {t.reliability.ece}</h3>
          <CurveChart points={t.reliability.bins.map((b) => ({ x: b.mean_predicted_fake, y: b.fraction_fake }))} xLabel="mean predicted P(fake)" yLabel="observed fraction fake" diagonal name="observed" />
        </div>
        <div>
          <h3 className="text-sm font-semibold">Risk–coverage (test)</h3>
          <CurveChart points={r.test_selective.risk_coverage_curve.map((c) => ({ x: c.coverage, y: c.selective_accuracy }))} xLabel="coverage" yLabel="selective accuracy" name="selective accuracy" />
        </div>
      </div>
      {r.history && r.history.length > 0 && (
        <div>
          <h3 className="mb-2 text-sm font-semibold">Training vs validation curves</h3>
          <TrainingCurves history={r.history} />
        </div>
      )}
      {r.permutation_importance_groups && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div>
            <h3 className="mb-2 text-sm font-semibold">Feature-family permutation importance (validation ROC-AUC drop)</h3>
            <ColumnBars data={Object.entries(r.permutation_importance_groups.groups).map(([k, v]) => ({ name: k, value: v.mean_auc_drop }))} label="ROC-AUC drop" />
          </div>
          {r.permutation_importance_top_features && (
            <div>
              <h3 className="mb-2 text-sm font-semibold">Top individual features</h3>
              <div className="max-h-64 overflow-y-auto">
                <Table head={["Feature", "AUC drop"]} rows={r.permutation_importance_top_features.slice(0, 12).map((f) => [<code key={f.feature}>{f.feature}</code>, `${f.mean_auc_drop.toFixed(4)} ± ${f.std.toFixed(4)}`])} />
              </div>
            </div>
          )}
        </div>
      )}
      {r.test_subgroups.brands_with_errors.length > 0 && (
        <details>
          <summary className="cursor-pointer text-sm font-medium">Test brands with at least one error ({r.test_subgroups.brands_with_errors.length} of {r.test_subgroups.n_brands})</summary>
          <p className="mt-2 text-sm text-ink-2">{r.test_subgroups.brands_with_errors.map((b) => `${b.brand} (${b.n}: ${pct(b.accuracy, 0)})`).join(" · ")}</p>
        </details>
      )}
    </div>
  );
}

function Experiments({ ex }: { ex: Json }) {
  const e = ex.experiments;
  const rob = ex.robustness;
  return (
    <>
      <h2 className="pt-2 text-xl font-semibold text-ink">Generalisation, shortcuts and robustness</h2>
      {ex.shortcut_probes && (
        <Card title="Shortcut probes (group 5-fold CV, whole dataset)" subtitle="How well do trivial non-content cues separate the classes? High values mean the benchmark is partly solvable without seeing the logo.">
          <Table head={["Probe / classifier", "Balanced accuracy", "Macro-F1"]} rows={Object.entries(ex.shortcut_probes as Record<string, Json>).map(([k, v]) => [<code key={k}>{k}</code>, `${v.balanced_accuracy.mean} ± ${v.balanced_accuracy.std}`, `${v.f1_macro.mean} ± ${v.f1_macro.std}`])} />
        </Card>
      )}
      {e && (
        <div className="grid gap-6 2xl:grid-cols-2">
          <Card title="Unseen brands (5 brand-disjoint folds)" subtitle={`${e.model_family} · main seen-brand test macro-F1 ${e.main_split_reference.test_macro_f1}`}>
            <KeyValues rows={Object.entries(e.brand_heldout_5fold.summary as Record<string, { mean: number; std: number }>).map(([k, v]) => [k.replace(/_/g, " "), `${v.mean} ± ${v.std}`])} />
          </Card>
          <Card title="Unseen manipulation type" subtitle="Train with genuine + one fake type; test on genuine + the other type.">
            <Table head={["Setting", "Unseen-type detection", "Genuine specificity", "Macro-F1"]} rows={Object.entries(e.manipulation_heldout as Record<string, Json>).map(([k, v]) => [k.replace(/__/g, " → ").replace(/_/g, " "), pct(v.unseen_manipulation_detection_rate), pct(v.genuine_specificity), v.macro_f1])} />
          </Card>
          <Card title="Feature-family ablation (validation)">
            <MetricBars rows={Object.entries(e.feature_family_ablation_validation as Record<string, Json>).map(([k, v]) => ({ name: `${k} (${v.n_features})`, value: v.val_macro_f1, highlight: k === "all_features" }))} label="validation macro-F1" />
          </Card>
          {ex.denoise_ablation && (
            <Card title="Denoising ablation (validation macro-F1)" subtitle={ex.denoise_ablation.rule}>
              <Table head={["Model", "No denoise", "NLM denoise", "Selected"]} rows={Object.entries(ex.denoise_ablation.models as Record<string, Json>).map(([k, v]) => [k, v.no_denoise.val_macro_f1, v.denoise_nlm_h3.val_macro_f1, v.selected])} />
            </Card>
          )}
        </div>
      )}
      {rob && (
        <Card title="Synthetic robustness set (test split)" subtitle={rob.note}>
          {Object.entries(rob.models as Record<string, Json>).map(([mid, res]) => (
            <div key={mid} className="mb-6">
              <h3 className="mb-2 text-sm font-semibold">{rob.display_names[mid]}</h3>
              <Table
                head={["Transform", "Genuine → fake-like", "Genuine → inconclusive", "Fakes → fake-like"]}
                rows={Object.entries(res.transforms as Record<string, Json>).map(([t, v]) => [t.replace(/_/g, " "), pct(v.real.fake_like_rate, 0), pct(v.real.inconclusive_rate, 0), pct(v.fake.fake_like_rate, 0)])}
              />
              <h4 className="mb-1 mt-3 text-xs font-semibold uppercase tracking-wide text-ink-2">No-logo distractors</h4>
              <Table head={["Distractor", "n", "Inconclusive", "Fake-like", "Reasons"]} rows={Object.entries(res.distractors as Record<string, Json>).map(([k, v]) => [k.replace(/_/g, " "), v.n, pct(v.inconclusive_rate, 0), pct(v.fake_like_rate, 0), Object.entries(v.inconclusive_reasons).map(([c, n]) => `${c}×${n}`).join(", ")])} />
            </div>
          ))}
        </Card>
      )}
    </>
  );
}

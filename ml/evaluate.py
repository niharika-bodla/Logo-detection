"""Metrics, calibration diagnostics, group-bootstrap CIs and abstention thresholds,
plus the final comparison / model selection / hypothesis test / robustness run:

    python -m ml.evaluate

Positive class is "fake" (index 1). "False real" = a fake predicted real (the costly
miss for a screening tool); "false fake" = a real logo flagged fake.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from ml import config

MODEL_REPORTS = config.REPORTS_DIR / "models"
PREDICTIONS = config.REPORTS_DIR / "predictions"
ABSTAIN_TARGET_ACCURACY, ABSTAIN_MIN_CONF = 0.95, 0.60
ALL_MODELS = ("dummy_majority", "dummy_stratified", "logistic_regression", "svm_rbf", "random_forest",
              "hist_gradient_boosting", "scratch_cnn", "mobilenet_v3_small_transfer")
SELECTION_OBJECTIVE = (
    "Highest validation macro-F1 (non-dummy models); ties within 0.005 broken by lower validation "
    "false-real rate, then lower median latency."
)


def _counts(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _core(y, pred):
    tp, tn, fp, fn = _counts(y, pred)
    pf, rf, ff = _prf(tp, fp, fn)  # fake as positive
    pr, rr, fr = _prf(tn, fn, fp)  # real as positive
    return tp, tn, fp, fn, (pr, rr, fr), (pf, rf, ff)


def reliability(y, p, n_bins: int = 10) -> dict:
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    bins = []
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf, frac = float(p[m].mean()), float(y[m].mean())
            ece += m.mean() * abs(frac - conf)
            bins.append({"bin": b, "mean_predicted_fake": round(conf, 4), "fraction_fake": round(frac, 4), "count": int(m.sum())})
    return {"bins": bins, "ece": round(float(ece), 4), "n_bins": n_bins}


def _curve(xs, ys, thr, max_points: int = 60) -> list[dict]:
    keep = np.unique(np.linspace(0, len(xs) - 1, min(len(xs), max_points)).round().astype(int))
    return [{"x": round(float(xs[i]), 4), "y": round(float(ys[i]), 4), "threshold": None if i >= len(thr) else round(float(min(thr[i], 1.0)), 4)} for i in keep]


def classification_metrics(y_true, p_fake, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_fake, dtype=float)
    pred = (p >= threshold).astype(int)
    tp, tn, fp, fn, (pr, rr, fr), (pf, rf, ff) = _core(y, pred)
    n_real, n_fake = tn + fp, tp + fn
    out = {
        "n": int(len(y)),
        "decision_threshold_p_fake": threshold,
        "accuracy": round((tp + tn) / len(y), 4),
        "balanced_accuracy": round((rr + rf) / 2, 4),
        "per_class": {
            "real": {"precision": round(pr, 4), "recall": round(rr, 4), "f1": round(fr, 4), "support": n_real},
            "fake": {"precision": round(pf, 4), "recall": round(rf, 4), "f1": round(ff, 4), "support": n_fake},
        },
        "macro_precision": round((pr + pf) / 2, 4),
        "macro_recall": round((rr + rf) / 2, 4),
        "macro_f1": round((fr + ff) / 2, 4),
        "weighted_f1": round((fr * n_real + ff * n_fake) / len(y), 4),
        "confusion_matrix": {"labels": list(config.CLASSES), "rows_true_cols_pred": [[tn, fp], [fn, tp]]},
        "false_real": {"count": fn, "rate": round(fn / n_fake, 4) if n_fake else None},
        "false_fake": {"count": fp, "rate": round(fp / n_real, 4) if n_real else None},
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "reliability": reliability(y, p),
    }
    if 0 < y.sum() < len(y):
        fpr, tpr, roc_thr = roc_curve(y, p)
        prec, rec, pr_thr = precision_recall_curve(y, p)
        out.update(
            roc_auc=round(float(roc_auc_score(y, p)), 4),
            pr_auc=round(float(average_precision_score(y, p)), 4),
            roc_curve=_curve(fpr, tpr, roc_thr),
            pr_curve=_curve(rec[::-1], prec[::-1], pr_thr[::-1]),
        )
    return out


def group_bootstrap_ci(y_true, p_fake, groups, n_boot: int = 1000, seed: int = config.SEED, threshold: float = 0.5) -> dict:
    """95% percentile CIs, resampling whole groups (derivation groups are correlated)."""
    y, p, groups = np.asarray(y_true, int), np.asarray(p_fake, float), np.asarray(groups)
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(seed)
    stats = {"accuracy": [], "balanced_accuracy": [], "macro_f1": [], "false_real_rate": [], "roc_auc": []}
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        yy, pp = y[idx], p[idx]
        tp, tn, fp, fn, (_, rr, fr), (_, rf, ff) = _core(yy, (pp >= threshold).astype(int))
        stats["accuracy"].append((tp + tn) / len(yy))
        stats["balanced_accuracy"].append((rr + rf) / 2)
        stats["macro_f1"].append((fr + ff) / 2)
        stats["false_real_rate"].append(fn / (tp + fn) if tp + fn else np.nan)
        if 0 < yy.sum() < len(yy):
            stats["roc_auc"].append(roc_auc_score(yy, pp))
    return {
        k: {"low": round(float(np.nanpercentile(v, 2.5)), 4), "high": round(float(np.nanpercentile(v, 97.5)), 4)}
        for k, v in stats.items()
        if len(v)
    } | {"n_boot": n_boot, "n_groups": int(len(uniq)), "method": "percentile, group resampling"}


def choose_abstention_threshold(y_val, p_val) -> dict:
    """Smallest confidence tau in [0.60, 0.99] whose selective accuracy on VALIDATION
    reaches 0.95. Inputs with max(p_real, p_fake) < tau are reported INCONCLUSIVE."""
    y, p = np.asarray(y_val, int), np.asarray(p_val, float)
    conf, pred = np.maximum(p, 1 - p), (p >= 0.5).astype(int)
    for tau in np.round(np.arange(ABSTAIN_MIN_CONF, 0.995, 0.01), 2):
        covered = conf >= tau
        if covered.sum() >= 10 and (pred[covered] == y[covered]).mean() >= ABSTAIN_TARGET_ACCURACY:
            return {"tau": float(tau), "target_reached": True}
    return {"tau": 0.90, "target_reached": False}


def selective_metrics(y_true, p_fake, tau: float) -> dict:
    y, p = np.asarray(y_true, int), np.asarray(p_fake, float)
    conf, pred = np.maximum(p, 1 - p), (p >= 0.5).astype(int)
    covered = conf >= tau
    curve = []
    for t in np.round(np.arange(0.5, 1.0001, 0.025), 3):
        c = conf >= t
        curve.append({"tau": float(t), "coverage": round(float(c.mean()), 4), "selective_accuracy": None if not c.any() else round(float((pred[c] == y[c]).mean()), 4)})
    return {
        "tau": tau,
        "coverage": round(float(covered.mean()), 4),
        "n_inconclusive": int((~covered).sum()),
        "selective_accuracy": None if not covered.any() else round(float((pred[covered] == y[covered]).mean()), 4),
        "accuracy_without_abstention": round(float((pred == y).mean()), 4),
        "false_real_after_abstention": int(((pred == 0) & (y == 1) & covered).sum()),
        "risk_coverage_curve": curve,
    }


def subgroup_metrics(frame: pd.DataFrame) -> dict:
    """frame needs y, p_fake, fake_type, brand. Detection rate per manipulation type,
    specificity on genuine images, and per-brand error listing."""
    f = frame.assign(pred=(frame["p_fake"] >= 0.5).astype(int))
    f["correct"] = f["pred"] == f["y"]
    by_type = {
        t: {"n": int(len(g)), "accuracy": round(float(g["correct"].mean()), 4), "meaning": "specificity (real kept real)" if t == "none" else "detection rate (fake flagged fake)"}
        for t, g in f.groupby("fake_type")
    }
    brands = f.groupby("brand")["correct"].agg(["size", "mean"]).reset_index()
    return {
        "by_fake_type": by_type,
        "brands_with_errors": [
            {"brand": r.brand, "n": int(r.size), "accuracy": round(float(r.mean), 4)} for r in brands[brands["mean"] < 1].itertuples()
        ],
        "n_brands": int(len(brands)),
    }


def peak_rss_mb() -> float | None:
    try:
        if sys.platform == "win32":

            class PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                    (n, ctypes.c_size_t)
                    for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                              "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
                ]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return round(pmc.PeakWorkingSetSize / 2**20, 1)
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / (2**20 if sys.platform == "darwin" else 2**10), 1)
    except Exception:
        return None


def environment() -> dict:
    import sklearn

    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    try:
        import cv2

        env["opencv"] = cv2.__version__
    except ImportError:
        pass
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        env.update(torch=torch.__version__, cuda_available=bool(torch.cuda.is_available()), torch_threads=torch.get_num_threads())
    return env


def latency_ms(fn, inputs, repeats: int = 1) -> dict:
    times = []
    for x in inputs:
        for _ in range(repeats):
            t = time.perf_counter()
            fn(x)
            times.append((time.perf_counter() - t) * 1000)
    return {"median": round(float(np.median(times)), 3), "p95": round(float(np.percentile(times, 95)), 3), "n": len(times)}


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def save_model_report(report: dict, predictions: pd.DataFrame) -> None:
    MODEL_REPORTS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    (MODEL_REPORTS / f"{report['model_id']}.json").write_text(json.dumps(report, indent=2, default=float))
    predictions.to_csv(PREDICTIONS / f"{report['model_id']}.csv", index=False)


def standard_report(y_val, p_val, val_frame, y_test, p_test, test_frame) -> dict:
    """The evaluation block shared by every trained model."""
    tau = choose_abstention_threshold(y_val, p_val)
    return {
        "abstention": tau | {"rule": f"smallest tau in [{ABSTAIN_MIN_CONF}, 0.99] with validation selective accuracy >= {ABSTAIN_TARGET_ACCURACY}"},
        "validation": classification_metrics(y_val, p_val),
        "validation_selective": selective_metrics(y_val, p_val, tau["tau"]),
        "test": classification_metrics(y_test, p_test),
        "test_bootstrap_ci": group_bootstrap_ci(y_test, p_test, test_frame["group_id"]),
        "test_selective": selective_metrics(y_test, p_test, tau["tau"]),
        "test_subgroups": subgroup_metrics(test_frame.assign(y=y_test, p_fake=p_test)),
        "validation_subgroups": subgroup_metrics(val_frame.assign(y=y_val, p_fake=p_val)),
    }


# ---------------------------------------------------------------- comparison / selection


def load_model_reports() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(MODEL_REPORTS.glob("*.json"))}


def select_model(reports: dict[str, dict]) -> str:
    candidates = [r for r in reports.values() if not r["model_id"].startswith("dummy")]
    best_f1 = max(r["validation"]["macro_f1"] for r in candidates)
    tied = [r for r in candidates if r["validation"]["macro_f1"] >= best_f1 - 0.005]
    tied.sort(key=lambda r: (r["validation"]["false_real"]["rate"], r["latency_ms"]["median"]))
    return tied[0]["model_id"]


def mcnemar_and_paired_bootstrap(a: str, b: str, n_boot: int = 2000) -> dict:
    """Paired comparison of two models on the TEST split: exact McNemar test on
    discordant predictions + group-bootstrap CI of the macro-F1 difference (a - b)."""
    from scipy.stats import binomtest

    pa, pb = pd.read_csv(PREDICTIONS / f"{a}.csv"), pd.read_csv(PREDICTIONS / f"{b}.csv")
    m = pa[pa.split == "test"].merge(pb[pb.split == "test"], on=["image_id", "y_true", "group_id"], suffixes=("_a", "_b"))
    y = m["y_true"].to_numpy()
    ca = (m["p_fake_a"] >= 0.5).astype(int).to_numpy() == y
    cb = (m["p_fake_b"] >= 0.5).astype(int).to_numpy() == y
    only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p_value = 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b, 0.5).pvalue)
    groups = m["group_id"].to_numpy()
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(config.SEED)

    def f1(pred, yy):
        *_, (_, _, fr), (_, _, ff) = _core(yy, pred)
        return (fr + ff) / 2

    pred_a, pred_b = (m["p_fake_a"] >= 0.5).astype(int).to_numpy(), (m["p_fake_b"] >= 0.5).astype(int).to_numpy()
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        diffs.append(f1(pred_a[idx], y[idx]) - f1(pred_b[idx], y[idx]))
    return {
        "model_a": a,
        "model_b": b,
        "n_test": int(len(m)),
        "a_correct_b_wrong": only_a,
        "b_correct_a_wrong": only_b,
        "mcnemar_exact_p_value": round(p_value, 6),
        "macro_f1_a": round(f1(pred_a, y), 4),
        "macro_f1_b": round(f1(pred_b, y), 4),
        "macro_f1_difference_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
    }


def comparison_table(reports: dict[str, dict]) -> list[dict]:
    rows = []
    for r in reports.values():
        v, t = r["validation"], r["test"]
        rows.append(
            {
                "model_id": r["model_id"],
                "display_name": r["display_name"],
                "family": r["family"],
                "val_macro_f1": v["macro_f1"],
                "test_accuracy": t["accuracy"],
                "test_balanced_accuracy": t["balanced_accuracy"],
                "test_macro_f1": t["macro_f1"],
                "test_precision_fake": t["per_class"]["fake"]["precision"],
                "test_recall_fake": t["per_class"]["fake"]["recall"],
                "test_roc_auc": t.get("roc_auc"),
                "test_pr_auc": t.get("pr_auc"),
                "test_brier": t["brier"],
                "test_false_real": t["false_real"],
                "test_false_fake": t["false_fake"],
                "test_macro_f1_ci95": [r["test_bootstrap_ci"]["macro_f1"]["low"], r["test_bootstrap_ci"]["macro_f1"]["high"]] if "macro_f1" in r.get("test_bootstrap_ci", {}) else None,
                "abstention_tau": r["abstention"]["tau"],
                "test_coverage": r["test_selective"]["coverage"],
                "test_selective_accuracy": r["test_selective"]["selective_accuracy"],
                "latency_ms_median": r["latency_ms"]["median"],
                "model_size_kb": r.get("model_size_kb"),
                "n_parameters": r.get("n_parameters"),
            }
        )
    return sorted(rows, key=lambda x: -x["val_macro_f1"])


def results_figures(reports: dict[str, dict], comparison: dict) -> None:
    from ml import viz

    plt = viz.plt
    rows = comparison["table"][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 0.8))
    for i, r in enumerate(rows):
        ci = r["test_macro_f1_ci95"]
        color = viz.SERIES[0] if r["model_id"] == comparison["selected_model"] else "#b8c2cf"
        ax.barh(i, r["test_macro_f1"], height=0.55, color=color)
        if ci:
            ax.errorbar(r["test_macro_f1"], i, xerr=[[r["test_macro_f1"] - ci[0]], [ci[1] - r["test_macro_f1"]]], color="#334155", capsize=3, linewidth=1)
        ax.text(0.01, i, f"{r['test_macro_f1']:.3f}", va="center", color="white" if r["test_macro_f1"] > 0.15 else viz.INK2, fontsize=8)
    ax.set_yticks(range(len(rows)), [r["display_name"] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("test macro-F1 (95% group-bootstrap CI); served model highlighted")
    ax.set_title("Model comparison on the held-out test split")
    ax.grid(axis="y", visible=False)
    viz.save(fig, config.FIGURES_DIR / "results_macro_f1.png")

    best = {}
    for r in comparison["table"]:
        if not r["model_id"].startswith("dummy"):
            best.setdefault(r["family"], r["model_id"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=viz.AXIS, linewidth=1)
    for mid, c in zip(best.values(), viz.SERIES):
        t = reports[mid]["test"]
        ax.plot([p["x"] for p in t["roc_curve"]], [p["y"] for p in t["roc_curve"]], color=c, label=f"{reports[mid]['display_name']} (AUC {t['roc_auc']:.3f})")
    ax.set_xlabel("false-positive rate (real flagged fake)")
    ax.set_ylabel("true-positive rate (fakes caught)")
    ax.set_title("Test ROC, best model per family")
    ax.legend(loc="lower right", fontsize=7)
    viz.save(fig, config.FIGURES_DIR / "results_roc.png")

    sel = reports[comparison["selected_model"]]
    bins = sel["test"]["reliability"]["bins"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=viz.AXIS, linewidth=1)
    ax.plot([b["mean_predicted_fake"] for b in bins], [b["fraction_fake"] for b in bins], color=viz.SERIES[0], marker="o", markersize=5)
    for b in bins:
        ax.annotate(str(b["count"]), (b["mean_predicted_fake"], b["fraction_fake"]), textcoords="offset points", xytext=(4, -10), fontsize=7, color=viz.INK2)
    ax.set_xlabel("mean predicted P(fake) in bin")
    ax.set_ylabel("observed fraction fake")
    ax.set_title(f"Reliability (test), {sel['display_name']}\nECE {sel['test']['reliability']['ece']}, labels = images per bin", fontsize=9)
    viz.save(fig, config.FIGURES_DIR / "results_reliability.png")


def main() -> None:
    from ml import robustness

    reports = load_model_reports()
    if not reports:
        sys.exit("No model reports found. Train models first (python -m ml.train_classical / ml.train_cnn).")
    selected = select_model(reports)
    classical = [r for r in reports.values() if r["family"] == "classical" and not r["model_id"].startswith("dummy")]
    transfer = [r for r in reports.values() if r["family"] == "transfer"]
    hypothesis = None
    if classical and transfer:
        best_c = max(classical, key=lambda r: r["validation"]["macro_f1"])["model_id"]
        best_t = max(transfer, key=lambda r: r["validation"]["macro_f1"])["model_id"]
        hypothesis = {
            "question": "Does a transfer-learning CNN outperform the best engineered-feature scikit-learn classifier on the held-out, leakage-checked test split?",
            "h0": "Both models have the same test error rate (McNemar) / macro-F1 difference CI contains 0.",
            "comparison": mcnemar_and_paired_bootstrap(best_t, best_c),
        }
    comparison = {
        "generated_utc": now_utc(),
        "selection_objective": SELECTION_OBJECTIVE,
        "selected_model": selected,
        "table": comparison_table(reports),
        "hypothesis_test": hypothesis,
        "not_trained": [m for m in ALL_MODELS if m not in reports],
    }
    (config.REPORTS_DIR / "model_comparison.json").write_text(json.dumps(comparison, indent=2, default=float))
    serving = {"selected_model": selected, "selection_objective": SELECTION_OBJECTIVE, "artifact": reports[selected]["artifact"], "generated_utc": comparison["generated_utc"]}
    (config.MODELS_DIR / "serving.json").write_text(json.dumps(serving, indent=2))
    results_figures(reports, comparison)
    print(f"selected serving model: {selected}")
    for row in comparison["table"]:
        print(f"  {row['model_id']:30s} val_f1={row['val_macro_f1']:.4f} test_f1={row['test_macro_f1']:.4f} test_acc={row['test_accuracy']:.4f} false_real={row['test_false_real']['count']}")
    if hypothesis:
        print("hypothesis:", json.dumps(hypothesis["comparison"]))
    robustness.main()


if __name__ == "__main__":
    main()

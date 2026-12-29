"""Classical baselines on handcrafted OpenCV features.

Dummy / Logistic Regression / SVM (RBF) / Random Forest / Histogram Gradient Boosting.
Scaling lives inside sklearn Pipelines, so it is fitted on training folds only. Each
model is tuned by a bounded grid search under StratifiedGroupKFold on the TRAIN split,
then sigmoid-calibrated on the same group folds. Denoising is treated as a
preprocessing hyperparameter and kept only if it raises VALIDATION macro-F1 by >= 0.01.
The TEST split is only scored, never used for any choice.

Also fits the input-suitability gate (kNN out-of-distribution score + blur floor).

Run: python -m ml.train_classical
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml import config
from ml import evaluate as ev
from ml.features import FEATURE_NAMES, GROUPS, diagnostics, extract
from ml.preprocessing import CANVAS, laplacian_variance, prepare, to_gray

SCORING = {"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy", "roc_auc": "roc_auc"}
OOD_K = 5


def _scaled(clf):
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


SPECS = {
    "dummy_majority": ("Dummy (majority class)", DummyClassifier(strategy="most_frequent"), {}),
    "dummy_stratified": ("Dummy (stratified random)", DummyClassifier(strategy="stratified", random_state=config.SEED), {}),
    "logistic_regression": (
        "Logistic Regression",
        _scaled(LogisticRegression(class_weight="balanced", max_iter=5000)),
        {"clf__C": [0.001, 0.01, 0.1, 1.0]},
    ),
    "svm_rbf": (
        "SVM (RBF kernel)",
        _scaled(SVC(kernel="rbf", class_weight="balanced")),
        {"clf__C": [0.3, 1, 3, 10], "clf__gamma": ["scale", 0.0005]},
    ),
    "random_forest": (
        "Random Forest",
        RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=config.SEED, n_jobs=1),
        {"max_depth": [None, 12], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.2]},
    ),
    "hist_gradient_boosting": (
        "Histogram Gradient Boosting",
        HistGradientBoostingClassifier(random_state=config.SEED, class_weight="balanced"),
        {"learning_rate": [0.05, 0.1], "max_depth": [3, None]},
    ),
}


def load_split() -> pd.DataFrame:
    return pd.read_csv(config.SPLIT_CSV)


def featurize(frame: pd.DataFrame, use_denoise: bool = False) -> np.ndarray:
    return np.stack([extract(prepare((config.DATASET_DIR / p).read_bytes(), use_denoise=use_denoise)[1]) for p in frame["rel_path"]])


def fit_and_calibrate(model_id: str, X: np.ndarray, y: np.ndarray, cv: list) -> tuple[object, dict, dict]:
    _, est, grid = SPECS[model_id]
    if grid:
        # Parallel worker processes; joblib limits each worker to one OpenMP/BLAS thread.
        gs = GridSearchCV(est, grid, scoring=SCORING, refit="f1_macro", cv=cv, n_jobs=-1).fit(X, y)
        i, best = gs.best_index_, gs.best_params_
        cv_scores = {m: {"mean": round(float(gs.cv_results_[f"mean_test_{m}"][i]), 4), "std": round(float(gs.cv_results_[f"std_test_{m}"][i]), 4)} for m in SCORING}
        base = clone(est).set_params(**best)
    else:
        s = cross_validate(est, X, y, cv=cv, scoring=SCORING)
        cv_scores = {m: {"mean": round(float(s[f"test_{m}"].mean()), 4), "std": round(float(s[f"test_{m}"].std()), 4)} for m in SCORING}
        best, base = {}, clone(est)
    if model_id.startswith("dummy"):
        return base.fit(X, y), best, cv_scores
    return CalibratedClassifierCV(base, method="sigmoid", cv=cv, n_jobs=-1).fit(X, y), best, cv_scores


def group_permutation_importance(model, X, y, n_repeats: int = 10) -> dict:
    """Permute each feature FAMILY jointly on validation data; report ROC-AUC drop."""
    rng = np.random.default_rng(config.SEED)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for g, cols in GROUPS.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out[g] = {"mean_auc_drop": round(float(np.mean(drops)), 4), "std": round(float(np.std(drops)), 4), "n_features": len(cols)}
    return {"baseline_validation_roc_auc": round(float(base), 4), "groups": out, "n_repeats": n_repeats, "data": "validation split"}


def _other_brand_knn(ref: np.ndarray, ref_brands: np.ndarray, q: np.ndarray, q_brands: np.ndarray) -> np.ndarray:
    """Mean distance from each query to its 5 nearest reference images of OTHER brands."""
    d = euclidean_distances(q, ref)
    d[q_brands[:, None] == ref_brands[None, :]] = np.inf
    return np.sort(d, axis=1)[:, :OOD_K].mean(1)


def _knn(ref: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.sort(euclidean_distances(q, ref), axis=1)[:, :OOD_K].mean(1)


def _summary(scores: np.ndarray) -> dict:
    return {k: round(float(v), 3) for k, v in zip(("p50", "p95", "p99", "max"), np.percentile(scores, [50, 95, 99, 100]))}


def fit_ood(train: pd.DataFrame, Xtr: np.ndarray, others: pd.DataFrame, Xo: np.ndarray, canvases_train: list) -> dict:
    """kNN distance in standardized feature space. Threshold = 99th percentile of the
    distance from each train/val image to its 5 nearest TRAINING images of OTHER brands,
    i.e. calibrated so logos of unseen brands are still accepted as in-distribution."""
    scaler = StandardScaler().fit(Xtr)
    ref = scaler.transform(Xtr).astype(np.float32)
    q = np.vstack([ref, scaler.transform(Xo).astype(np.float32)])
    q_brand = np.concatenate([train["brand"].to_numpy(), others["brand"].to_numpy()])
    scores = _other_brand_knn(ref, train["brand"].to_numpy(), q, q_brand)
    lap = np.array([laplacian_variance(to_gray(c)) for c in canvases_train])
    labels = train["label"].to_numpy()
    diag = pd.DataFrame([diagnostics(c) for c in canvases_train])
    stats = {
        lab: {c: {k: round(float(v), 4) for k, v in zip(("p5", "p50", "p95"), np.nanpercentile(diag.loc[labels == lab, c].astype(float), [5, 50, 95]))} for c in diag.columns if diag[c].notna().any()}
        for lab in config.CLASSES
    }
    return {
        "scaler": scaler,
        "reference": ref,
        "k": OOD_K,
        "threshold": float(np.percentile(scores, 99)),
        "calibration_scores_summary": _summary(scores),
        "blur_floor": float(0.5 * lap.min()),
        "reference_stats": stats,
        "method": "mean Euclidean distance to 5 nearest training images (standardized handcrafted features)",
    }


def fit_deep_gate(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame) -> dict:
    """Second OOD score: kNN on L2-normalised frozen ImageNet MobileNetV3-Small embeddings
    (deep nearest neighbours, Sun et al. 2022), calibrated exactly like the handcrafted one.
    Handcrafted HOG/colour statistics cannot separate natural photos from logos; ImageNet
    features can. The backbone is saved locally so serving needs no network."""
    import torch

    from ml.train_cnn import Embedder

    emb = Embedder()
    E = {k: emb([prepare((config.DATASET_DIR / p).read_bytes(), size=224)[1] for p in f.rel_path]) for k, f in (("train", tr), ("val", va), ("test", te))}
    q = np.vstack([E["train"], E["val"]])
    q_brand = np.concatenate([tr["brand"].to_numpy(), va["brand"].to_numpy()])
    scores = _other_brand_knn(E["train"], tr["brand"].to_numpy(), q, q_brand)
    threshold = float(np.percentile(scores, 99))
    artifact = config.MODELS_DIR / "gate_embedder.pt"
    torch.save(emb.net.state_dict(), artifact)
    test_scores = _knn(E["train"], E["test"])
    return {
        "reference": E["train"].astype(np.float32),
        "k": OOD_K,
        "threshold": threshold,
        "calibration_scores_summary": _summary(scores),
        "test_flagged": {"flagged_out_of_distribution": int((test_scores > threshold).sum()), "n": int(len(test_scores))},
        "artifact": artifact.name,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "method": "mean Euclidean distance to 5 nearest training images (L2-normalised frozen ImageNet MobileNetV3-Small embeddings, 224 px)",
    }


def fit_gate(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, X: dict) -> None:
    canvases = [prepare((config.DATASET_DIR / p).read_bytes())[1] for p in tr.rel_path]
    ood = fit_ood(tr, X["train"], va, X["val"], canvases)
    hand_test = _knn(ood["reference"], ood["scaler"].transform(X["test"]).astype(np.float32))
    try:
        deep = fit_deep_gate(tr, va, te)
    except Exception as exc:  # no torch / weights unavailable: keep the handcrafted gate only
        print(f"deep gate unavailable ({type(exc).__name__}); handcrafted gate only")
        deep = None
    if deep:
        ood["deep"] = {k: deep[k] for k in ("reference", "k", "threshold")}
    joblib.dump(ood, config.MODELS_DIR / "ood_knn.joblib")
    summary = {k: v for k, v in ood.items() if k not in ("scaler", "reference", "deep")} | {
        "in_distribution_check": {"test": {"flagged_out_of_distribution": int((hand_test > ood["threshold"]).sum()), "n": int(len(hand_test))}},
        "artifact": "ood_knn.joblib",
        "artifact_sha256": hashlib.sha256((config.MODELS_DIR / "ood_knn.joblib").read_bytes()).hexdigest(),
    }
    if deep:
        summary["deep"] = {k: v for k, v in deep.items() if k != "reference"}
    (config.REPORTS_DIR / "input_gate.json").write_text(json.dumps(summary, indent=2))
    print(f"handcrafted OOD threshold {ood['threshold']:.3f}, test flagged {summary['in_distribution_check']['test']}; blur floor {ood['blur_floor']:.2f}")
    if deep:
        print(f"deep OOD threshold {deep['threshold']:.4f}, test flagged {deep['test_flagged']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(SPECS))
    ap.add_argument("--gate-only", action="store_true", help="refit only the input gate (no classifier training)")
    args = ap.parse_args()
    split = load_split()
    tr, va, te = (split[split.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    if args.gate_only:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        fit_gate(tr, va, te, {name: featurize(f) for name, f in (("train", tr), ("val", va), ("test", te))})
        return
    ytr, yva, yte = ((f.label == "fake").astype(int).to_numpy() for f in (tr, va, te))
    t0 = time.perf_counter()
    feats = {dn: {name: featurize(f, dn) for name, f in (("train", tr), ("val", va), ("test", te))} for dn in (False, True)}
    feat_s = time.perf_counter() - t0
    print(f"features: {feats[False]['train'].shape[1]} dims; extraction (both variants) {feat_s:.1f}s")
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED).split(feats[False]["train"], ytr, tr.group_id))
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ablation_path = config.REPORTS_DIR / "denoise_ablation.json"
    ablation = json.loads(ablation_path.read_text())["models"] if ablation_path.exists() else {}
    for model_id in args.models:
        display, *_ = SPECS[model_id]
        variants = {}
        for dn in (False, True) if not model_id.startswith("dummy") else (False,):
            t = time.perf_counter()
            model, best, cv_scores = fit_and_calibrate(model_id, feats[dn]["train"], ytr, cv)
            p_val = model.predict_proba(feats[dn]["val"])[:, 1]
            variants[dn] = dict(model=model, best=best, cv=cv_scores, fit_s=time.perf_counter() - t, val_f1=ev.classification_metrics(yva, p_val)["macro_f1"])
        use_dn = True in variants and variants[True]["val_f1"] >= variants[False]["val_f1"] + 0.01
        if True in variants:
            ablation[model_id] = {
                "no_denoise": {"val_macro_f1": variants[False]["val_f1"], "cv_macro_f1": variants[False]["cv"]["f1_macro"]},
                "denoise_nlm_h3": {"val_macro_f1": variants[True]["val_f1"], "cv_macro_f1": variants[True]["cv"]["f1_macro"]},
                "selected": "denoise_nlm_h3" if use_dn else "no_denoise",
            }
            ablation_path.write_text(json.dumps({"rule": "use NLM denoising (h=3) only if validation macro-F1 improves by >= 0.01", "models": ablation}, indent=2))
        chosen = variants[use_dn]
        model = chosen["model"]
        assert list(model.classes_) == [0, 1], "class order must be [real, fake]"
        F = feats[use_dn]
        p_val, p_test = model.predict_proba(F["val"])[:, 1], model.predict_proba(F["test"])[:, 1]
        artifact = config.MODELS_DIR / f"classical_{model_id}.joblib"
        joblib.dump({"model": model, "model_id": model_id, "use_denoise": use_dn, "feature_names": FEATURE_NAMES}, artifact)
        sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
        sample_bytes = [(config.DATASET_DIR / p).read_bytes() for p in va.rel_path[:30]]
        lat = ev.latency_ms(lambda b: model.predict_proba(extract(prepare(b, use_denoise=use_dn)[1])[None])[:, 1], sample_bytes)
        report = {
            "model_id": model_id,
            "display_name": display,
            "family": "classical",
            "status": "trained",
            "trained_utc": ev.now_utc(),
            "version": f"{model_id}-{time.strftime('%Y%m%d')}-{sha[:8]}",
            "artifact": artifact.name,
            "artifact_sha256": sha,
            "dataset_id": config.DATASET_ID,
            "input": f"letterboxed {CANVAS}px RGB canvas -> {len(FEATURE_NAMES)} handcrafted features",
            "feature_groups": {g: len(c) for g, c in GROUPS.items()},
            "use_denoise": use_dn,
            "best_params": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in chosen["best"].items()},
            "cv_train_only": chosen["cv"] | {"folds": 5, "splitter": "StratifiedGroupKFold(group_id)"},
            "calibration": "none (baseline)" if model_id.startswith("dummy") else "sigmoid (Platt), fitted on the 5 group-aware CV folds of the train split",
            "confidence_is_calibrated": not model_id.startswith("dummy"),
            "train_time_s": round(chosen["fit_s"], 2),
            "latency_ms": lat,
            "model_size_kb": round(artifact.stat().st_size / 1024, 1),
            "n_parameters": None,
            "peak_rss_mb": ev.peak_rss_mb(),
            "environment": ev.environment(),
        } | ev.standard_report(yva, p_val, va, yte, p_test, te)
        if not model_id.startswith("dummy"):
            report["permutation_importance_groups"] = group_permutation_importance(model, F["val"], yva)
        preds = pd.concat(
            [f[["image_id", "group_id"]].assign(split=s, y_true=y, p_fake=p) for f, s, y, p in ((va, "val", yva, p_val), (te, "test", yte, p_test))]
        )
        ev.save_model_report(report, preds)
        print(f"{model_id:24s} denoise={use_dn!s:5s} cv_f1={chosen['cv']['f1_macro']['mean']:.4f}±{chosen['cv']['f1_macro']['std']:.4f} "
              f"val_f1={report['validation']['macro_f1']:.4f} test_f1={report['test']['macro_f1']:.4f} tau={report['abstention']['tau']} ({chosen['fit_s']:.1f}s)")

    # Individual-feature permutation importance for the best classical model (validation).
    reports = {m: json.loads((ev.MODEL_REPORTS / f"{m}.json").read_text()) for m in SPECS if not m.startswith("dummy") and (ev.MODEL_REPORTS / f"{m}.json").exists()}
    if reports:
        best_id = max(reports, key=lambda m: reports[m]["validation"]["macro_f1"])
        bundle = joblib.load(config.MODELS_DIR / reports[best_id]["artifact"])
        Xv = feats[bundle["use_denoise"]]["val"]
        pi = permutation_importance(bundle["model"], Xv, yva, scoring="roc_auc", n_repeats=5, random_state=config.SEED, n_jobs=-1)
        top = np.argsort(-pi.importances_mean)[:20]
        reports[best_id]["permutation_importance_top_features"] = [
            {"feature": FEATURE_NAMES[i], "mean_auc_drop": round(float(pi.importances_mean[i]), 5), "std": round(float(pi.importances_std[i]), 5)} for i in top
        ]
        (ev.MODEL_REPORTS / f"{best_id}.json").write_text(json.dumps(reports[best_id], indent=2, default=float))

    fit_gate(tr, va, te, feats[False])

if __name__ == "__main__":
    main()

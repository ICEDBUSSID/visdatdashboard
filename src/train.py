"""Skrip pelatihan model ML end-to-end untuk proyek StrokeSight.

Melatih 3 algoritma (K-Nearest Neighbors, Random Forest, XGBoost) dengan:
- Stratified 5-Fold Cross-Validation & tuning hyperparameter
- Perbandingan 2 strategi penanganan data imbalanced (SMOTE vs pembobotan kelas)
- Kalibrasi probabilitas (CalibratedClassifierCV sigmoid/isotonic)
- Evaluasi lengkap (ROC-AUC, PR-AUC, F1, Recall, Precision, Accuracy, Brier, CM)
- Feature Importance (RF & XGBoost) serta SHAP Values (XGBoost TreeExplainer)
- Penyimpanan artefak model terkompres (< 100 MB) ke folder /models

Jalankan dari root proyek:
    python src/train.py
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from xgboost import XGBClassifier

# Pastikan root proyek ada di sys.path saat dijalankan sebagai skrip langsung
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    build_preprocessor,
    get_data_quality_report,
    load_raw_data,
    split_data,
)

MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42

MODEL_LABELS = {
    "knn": "K-Nearest Neighbors (KNN)",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}


def _find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mencari threshold probabilitas terbaik untuk memaksimalkan F1 kelas positif."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    # Batasi threshold agar tidak terlalu ekstrem (< 0.05 atau > 0.85)
    valid_mask = (thresholds >= 0.05) & (thresholds <= 0.85)
    if np.any(valid_mask):
        masked_f1 = np.where(valid_mask, f1_scores, -1.0)
        best_idx = int(np.argmax(masked_f1))
    else:
        best_idx = int(np.argmax(f1_scores))
    return float(np.round(thresholds[best_idx], 4))


def _evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, Any]:
    """Menghitung metrik lengkap evaluasi klasifikasi biner."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _build_search_configs(neg_pos_ratio: float) -> Dict[str, Dict[str, Any]]:
    """Menyusun konfigurasi dua strategi imbalance untuk KNN, RF, dan XGBoost."""
    return {
        "knn": {
            "smote": {
                "label": "SMOTE + KNN",
                "pipeline": ImbPipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        ("smote", SMOTE(random_state=RANDOM_STATE)),
                        ("clf", KNeighborsClassifier()),
                    ]
                ),
                "params": {
                    "smote__k_neighbors": [3, 5, 7],
                    "clf__n_neighbors": [5, 9, 15, 21, 31],
                    "clf__weights": ["uniform", "distance"],
                    "clf__metric": ["euclidean", "manhattan"],
                },
                "n_iter": 16,
            },
            "weighted": {
                "label": "Tanpa SMOTE (Distance Weighting)",
                "pipeline": SkPipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        ("clf", KNeighborsClassifier()),
                    ]
                ),
                "params": {
                    "clf__n_neighbors": [5, 9, 15, 21, 31, 41],
                    "clf__weights": ["uniform", "distance"],
                    "clf__metric": ["euclidean", "manhattan"],
                },
                "n_iter": 16,
            },
        },
        "rf": {
            "smote": {
                "label": "SMOTE + Random Forest",
                "pipeline": ImbPipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        ("smote", SMOTE(random_state=RANDOM_STATE)),
                        (
                            "clf",
                            RandomForestClassifier(
                                random_state=RANDOM_STATE, n_jobs=-1
                            ),
                        ),
                    ]
                ),
                "params": {
                    "clf__n_estimators": [120, 180],
                    "clf__max_depth": [6, 10, 14],
                    "clf__min_samples_leaf": [2, 5, 10],
                    "clf__class_weight": [None, "balanced_subsample"],
                },
                "n_iter": 14,
            },
            "class_weight": {
                "label": "Class Weight Balanced (Tanpa SMOTE)",
                "pipeline": SkPipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "clf",
                            RandomForestClassifier(
                                random_state=RANDOM_STATE, n_jobs=-1
                            ),
                        ),
                    ]
                ),
                "params": {
                    "clf__n_estimators": [120, 180],
                    "clf__max_depth": [5, 8, 12],
                    "clf__min_samples_leaf": [3, 6, 12],
                    "clf__class_weight": ["balanced", "balanced_subsample"],
                },
                "n_iter": 14,
            },
        },
        "xgb": {
            "smote": {
                "label": "SMOTE + XGBoost",
                "pipeline": ImbPipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        ("smote", SMOTE(random_state=RANDOM_STATE)),
                        (
                            "clf",
                            XGBClassifier(
                                random_state=RANDOM_STATE,
                                eval_metric="logloss",
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
                "params": {
                    "clf__n_estimators": [120, 200, 280],
                    "clf__learning_rate": [0.02, 0.05, 0.1],
                    "clf__max_depth": [3, 4, 5],
                    "clf__subsample": [0.8, 0.9, 1.0],
                    "clf__colsample_bytree": [0.8, 1.0],
                    "clf__scale_pos_weight": [1.0],
                },
                "n_iter": 16,
            },
            "scale_pos_weight": {
                "label": "Scale Pos Weight (Tanpa SMOTE)",
                "pipeline": SkPipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "clf",
                            XGBClassifier(
                                random_state=RANDOM_STATE,
                                eval_metric="logloss",
                                n_jobs=-1,
                            ),
                        ),
                    ]
                ),
                "params": {
                    "clf__n_estimators": [120, 200, 280],
                    "clf__learning_rate": [0.02, 0.05, 0.1],
                    "clf__max_depth": [2, 3, 4],
                    "clf__subsample": [0.8, 0.9, 1.0],
                    "clf__colsample_bytree": [0.8, 1.0],
                    "clf__scale_pos_weight": [
                        round(neg_pos_ratio * 0.5, 2),
                        round(neg_pos_ratio, 2),
                        round(neg_pos_ratio * 1.2, 2),
                    ],
                },
                "n_iter": 16,
            },
        },
    }


def _select_calibration_method(
    base_estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> Tuple[CalibratedClassifierCV, str, float, float]:
    """Membandingkan kalibrasi sigmoid vs isotonic pada train set berdasarkan Brier score CV."""
    best_method = "sigmoid"
    best_brier = float("inf")
    uncal_brier = float("inf")

    # Brier score sebelum kalibrasi via OOF train
    oof_raw = cross_val_predict(
        clone(base_estimator), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    uncal_brier = float(brier_score_loss(y_train, oof_raw))

    best_calibrated = None
    for method in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(
            estimator=clone(base_estimator),
            method=method,
            cv=cv,
        )
        oof_cal = cross_val_predict(
            cal, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        brier = float(brier_score_loss(y_train, oof_cal))
        if brier < best_brier:
            best_brier = brier
            best_method = method

    best_calibrated = CalibratedClassifierCV(
        estimator=clone(base_estimator),
        method=best_method,
        cv=cv,
    )
    best_calibrated.fit(X_train, y_train)
    return best_calibrated, best_method, round(uncal_brier, 4), round(best_brier, 4)


def _extract_feature_importance_and_shap(
    rf_estimator: Any,
    xgb_estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Mengekstrak feature importance RF & XGBoost serta nilai SHAP untuk XGBoost."""
    # Fit ulang base pipeline RF & XGB pada seluruh train set untuk inspeksi fitur
    rf_fitted = clone(rf_estimator)
    rf_fitted.fit(X_train, y_train)
    rf_pre = rf_fitted.named_steps["preprocessor"]
    rf_clf = rf_fitted.named_steps["clf"]
    rf_names = list(rf_pre.get_feature_names_out())
    rf_imp = [
        {"feature": str(name), "importance": round(float(val), 6)}
        for name, val in sorted(
            zip(rf_names, rf_clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    xgb_fitted = clone(xgb_estimator)
    xgb_fitted.fit(X_train, y_train)
    xgb_pre = xgb_fitted.named_steps["preprocessor"]
    xgb_clf = xgb_fitted.named_steps["clf"]
    xgb_names = list(xgb_pre.get_feature_names_out())
    xgb_imp = [
        {"feature": str(name), "importance": round(float(val), 6)}
        for name, val in sorted(
            zip(xgb_names, xgb_clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    # Hitung SHAP values pada X_test yang sudah ditransformasi oleh preprocessor XGB
    X_test_transformed = xgb_pre.transform(X_test)
    explainer = shap.TreeExplainer(xgb_clf)
    shap_values_raw = explainer.shap_values(X_test_transformed)
    if isinstance(shap_values_raw, list):
        shap_matrix = np.asarray(shap_values_raw[-1], dtype=float)
    elif shap_values_raw.ndim == 3:
        shap_matrix = np.asarray(shap_values_raw[:, :, -1], dtype=float)
    else:
        shap_matrix = np.asarray(shap_values_raw, dtype=float)

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    shap_global = [
        {"feature": str(name), "mean_abs_shap": round(float(val), 6)}
        for name, val in sorted(
            zip(xgb_names, mean_abs_shap),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    # Ambil hingga 350 sampel test untuk plot ringkasan SHAP di dashboard
    sample_n = min(350, len(X_test_transformed))
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_test_transformed), size=sample_n, replace=False)

    top_10_features = [item["feature"] for item in shap_global[:10]]
    feat_to_idx = {name: i for i, name in enumerate(xgb_names)}

    shap_beeswarm: List[Dict[str, Any]] = []
    for feat_name in top_10_features:
        j = feat_to_idx[feat_name]
        vals = X_test_transformed[sample_idx, j]
        svals = shap_matrix[sample_idx, j]
        # Normalisasi min-max nilai fitur untuk pewarnaan plot
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        denom = (vmax - vmin) if (vmax - vmin) > 1e-9 else 1.0
        norm_vals = (vals - vmin) / denom
        shap_beeswarm.append(
            {
                "feature": feat_name,
                "shap_values": [round(float(x), 4) for x in svals],
                "norm_feature_values": [round(float(x), 3) for x in norm_vals],
            }
        )

    shap_bundle = {
        "preprocessor": xgb_pre,
        "xgb_model": xgb_clf,
        "feature_names": xgb_names,
    }

    feature_importance_data = {
        "rf": rf_imp,
        "xgb": xgb_imp,
    }
    shap_summary_data = {
        "global_importance": shap_global,
        "beeswarm_top10": shap_beeswarm,
    }
    return feature_importance_data, shap_summary_data, shap_bundle


def run_training(
    progress_callback: Callable[[str, float], None] | None = None,
) -> Dict[str, Any]:
    """Menjalankan seluruh pipeline pelatihan dan menyimpan artefak ke /models."""
    warnings.filterwarnings("ignore", category=UserWarning)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def _notify(msg: str, pct: float) -> None:
        print(f"[{int(pct * 100):3d}%] {msg}")
        if progress_callback is not None:
            progress_callback(msg, pct)

    _notify("Memuat dan membersihkan dataset...", 0.05)
    df = load_raw_data()
    quality_report = get_data_quality_report(df)

    _notify("Membagi data train/test 80/20 secara stratified...", 0.10)
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=0.2, random_state=RANDOM_STATE
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    neg_pos_ratio = neg_count / max(pos_count, 1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search_configs = _build_search_configs(neg_pos_ratio)

    metrics_output: Dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": quality_report,
        "split_info": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive": pos_count,
            "train_negative": neg_count,
            "test_positive": int((y_test == 1).sum()),
            "test_negative": int((y_test == 0).sum()),
            "imbalance_ratio_neg_per_pos": round(float(neg_pos_ratio), 2),
        },
        "models": {},
        "strategy_comparisons": {},
    }

    chart_data: Dict[str, Any] = {
        "roc_curves": {},
        "pr_curves": {},
        "calibration_curves": {},
        "feature_importance": {},
        "shap_summary": {},
    }

    best_uncalibrated_estimators: Dict[str, Any] = {}

    model_keys = ["knn", "rf", "xgb"]
    for idx, model_key in enumerate(model_keys):
        base_pct = 0.15 + idx * 0.24
        _notify(
            f"Melatih & membandingkan strategi imbalance untuk {MODEL_LABELS[model_key]}...",
            base_pct,
        )

        strategies = search_configs[model_key]
        strategy_results: Dict[str, Any] = {}
        winning_strategy_key = ""
        winning_score = -1.0
        winning_estimator = None

        for strat_key, cfg in strategies.items():
            search = RandomizedSearchCV(
                estimator=cfg["pipeline"],
                param_distributions=cfg["params"],
                n_iter=cfg["n_iter"],
                scoring={"roc_auc": "roc_auc", "f1": "f1", "recall": "recall"},
                refit="roc_auc",
                cv=cv,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=0,
            )
            search.fit(X_train, y_train)
            best_idx = int(search.best_index_)
            cv_roc_auc = float(search.cv_results_["mean_test_roc_auc"][best_idx])
            cv_f1 = float(search.cv_results_["mean_test_f1"][best_idx])
            cv_recall = float(search.cv_results_["mean_test_recall"][best_idx])

            # Evaluasi singkat strategi pada test set sebelum kalibrasi untuk catatan perbandingan
            raw_test_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
            raw_oof_prob = cross_val_predict(
                clone(search.best_estimator_),
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=-1,
            )[:, 1]
            raw_opt_thr = _find_optimal_f1_threshold(y_train.to_numpy(), raw_oof_prob)
            raw_test_eval = _evaluate_predictions(
                y_test.to_numpy(), raw_test_prob, raw_opt_thr
            )

            strategy_results[strat_key] = {
                "label": cfg["label"],
                "best_params": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in search.best_params_.items()},
                "cv_roc_auc": round(cv_roc_auc, 4),
                "cv_f1": round(cv_f1, 4),
                "cv_recall": round(cv_recall, 4),
                "test_roc_auc_uncalibrated": raw_test_eval["roc_auc"],
                "test_pr_auc_uncalibrated": raw_test_eval["pr_auc"],
                "test_f1_uncalibrated": raw_test_eval["f1"],
                "test_recall_uncalibrated": raw_test_eval["recall"],
                "test_brier_uncalibrated": raw_test_eval["brier_score"],
            }

            # Skor gabungan CV untuk memilih strategi terbaik tiap model
            combined_cv = 0.75 * cv_roc_auc + 0.25 * cv_f1
            if combined_cv > winning_score:
                winning_score = combined_cv
                winning_strategy_key = strat_key
                winning_estimator = search.best_estimator_

        metrics_output["strategy_comparisons"][model_key] = {
            "winning_strategy": winning_strategy_key,
            "strategies": strategy_results,
        }
        best_uncalibrated_estimators[model_key] = winning_estimator

        _notify(
            f"Mengkalibrasi probabilitas {MODEL_LABELS[model_key]} ({winning_strategy_key})...",
            base_pct + 0.14,
        )
        calibrated_model, cal_method, uncal_brier_cv, cal_brier_cv = (
            _select_calibration_method(winning_estimator, X_train, y_train, cv)
        )

        # Cari threshold optimal dari OOF train set model terkalibrasi (tanpa menyentuh test set)
        cal_oof_prob = cross_val_predict(
            clone(calibrated_model),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        opt_threshold = _find_optimal_f1_threshold(y_train.to_numpy(), cal_oof_prob)

        # Evaluasi akhir pada test set yang belum pernah disentuh
        test_prob = calibrated_model.predict_proba(X_test)[:, 1]
        eval_opt = _evaluate_predictions(y_test.to_numpy(), test_prob, opt_threshold)
        eval_default = _evaluate_predictions(y_test.to_numpy(), test_prob, 0.5)

        # Kurva ROC, PR, dan Calibration
        fpr, tpr, _ = roc_curve(y_test, test_prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_prob)
        prob_true, prob_pred = calibration_curve(
            y_test, test_prob, n_bins=8, strategy="quantile"
        )
        # Kurva kalibrasi sebelum kalibrasi (untuk perbandingan visual)
        raw_fitted = clone(winning_estimator).fit(X_train, y_train)
        raw_prob_test = raw_fitted.predict_proba(X_test)[:, 1]
        raw_prob_true, raw_prob_pred = calibration_curve(
            y_test, raw_prob_test, n_bins=8, strategy="quantile"
        )

        chart_data["roc_curves"][model_key] = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
            "auc": eval_opt["roc_auc"],
        }
        chart_data["pr_curves"][model_key] = {
            "precision": [round(float(x), 4) for x in prec_curve],
            "recall": [round(float(x), 4) for x in rec_curve],
            "pr_auc": eval_opt["pr_auc"],
        }
        chart_data["calibration_curves"][model_key] = {
            "calibrated": {
                "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
                "fraction_of_positives": [round(float(x), 4) for x in prob_true],
            },
            "uncalibrated": {
                "mean_predicted_prob": [round(float(x), 4) for x in raw_prob_pred],
                "fraction_of_positives": [round(float(x), 4) for x in raw_prob_true],
            },
        }

        metrics_output["models"][model_key] = {
            "name": MODEL_LABELS[model_key],
            "winning_strategy": winning_strategy_key,
            "winning_strategy_label": strategies[winning_strategy_key]["label"],
            "calibration_method": cal_method,
            "cv_brier_before_calibration": uncal_brier_cv,
            "cv_brier_after_calibration": cal_brier_cv,
            "best_params": strategy_results[winning_strategy_key]["best_params"],
            "metrics_optimal_threshold": eval_opt,
            "metrics_threshold_050": eval_default,
            # Alias datar untuk kemudahan pembacaan di tabel dashboard & chatbot
            "roc_auc": eval_opt["roc_auc"],
            "pr_auc": eval_opt["pr_auc"],
            "f1": eval_opt["f1"],
            "recall": eval_opt["recall"],
            "precision": eval_opt["precision"],
            "accuracy": eval_opt["accuracy"],
            "brier_score": eval_opt["brier_score"],
            "optimal_threshold": eval_opt["threshold"],
            "confusion_matrix": eval_opt["confusion_matrix"],
        }

        model_path = MODELS_DIR / f"{model_key}_model.joblib"
        joblib.dump(calibrated_model, model_path, compress=3)

    _notify("Menghitung Feature Importance & SHAP values...", 0.88)
    feat_imp_data, shap_summary_data, shap_bundle = (
        _extract_feature_importance_and_shap(
            best_uncalibrated_estimators["rf"],
            best_uncalibrated_estimators["xgb"],
            X_train,
            y_train,
            X_test,
        )
    )
    chart_data["feature_importance"] = feat_imp_data
    chart_data["shap_summary"] = shap_summary_data
    joblib.dump(shap_bundle, MODELS_DIR / "shap_bundle.joblib", compress=3)

    # Tentukan best model otomatis (prioritas ROC-AUC & F1 positif)
    ranked = sorted(
        metrics_output["models"].items(),
        key=lambda item: (
            0.70 * item[1]["roc_auc"] + 0.30 * item[1]["f1"],
            item[1]["roc_auc"],
            item[1]["pr_auc"],
        ),
        reverse=True,
    )
    best_model_key = ranked[0][0]
    metrics_output["best_model"] = {
        "key": best_model_key,
        "name": metrics_output["models"][best_model_key]["name"],
        "selection_criterion": "Skor gabungan ROC-AUC (70%) dan F1 kelas positif (30%)",
        "roc_auc": metrics_output["models"][best_model_key]["roc_auc"],
        "pr_auc": metrics_output["models"][best_model_key]["pr_auc"],
        "f1": metrics_output["models"][best_model_key]["f1"],
        "recall": metrics_output["models"][best_model_key]["recall"],
    }

    _notify("Menyimpan metrics.json dan chart_data.json...", 0.95)
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, indent=2, ensure_ascii=False)

    with open(MODELS_DIR / "chart_data.json", "w", encoding="utf-8") as f:
        json.dump(chart_data, f, indent=2, ensure_ascii=False)

    # Verifikasi ukuran file < 100 MB (batas GitHub)
    file_sizes_mb = {}
    for artifact in MODELS_DIR.iterdir():
        if artifact.is_file():
            size_mb = artifact.stat().st_size / (1024 * 1024)
            file_sizes_mb[artifact.name] = round(size_mb, 3)
            if size_mb >= 100.0:
                raise RuntimeError(
                    f"File model {artifact.name} melebihi batas 100 MB ({size_mb:.2f} MB)!"
                )

    metrics_output["artifact_sizes_mb"] = file_sizes_mb
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, indent=2, ensure_ascii=False)

    _notify("Pelatihan selesai!", 1.0)
    return metrics_output


if __name__ == "__main__":
    results = run_training()
    print("\n=== RINGKASAN HASIL PELATIHAN ===")
    print(
        f"Model Terbaik: {results['best_model']['name']} "
        f"(ROC-AUC={results['best_model']['roc_auc']}, "
        f"PR-AUC={results['best_model']['pr_auc']}, "
        f"F1={results['best_model']['f1']}, "
        f"Recall={results['best_model']['recall']})"
    )
    for k, m in results["models"].items():
        print(
            f"- {m['name']} [{m['winning_strategy_label']} | cal={m['calibration_method']}]: "
            f"ROC-AUC={m['roc_auc']}, PR-AUC={m['pr_auc']}, F1={m['f1']}, "
            f"Recall={m['recall']}, Precision={m['precision']}, Acc={m['accuracy']}, "
            f"Brier={m['brier_score']} (thr={m['optimal_threshold']})"
        )
    print("Ukuran artefak (MB):", results["artifact_sizes_mb"])

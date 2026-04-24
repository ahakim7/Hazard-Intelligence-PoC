from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MASTER_PATH = DATA_DIR / "master_timeline_aligned.csv"
SUMMARY_PATH = DATA_DIR / "multiwindow_model_benchmark.csv"
THRESHOLD_PATH = DATA_DIR / "multiwindow_threshold_diagnostics.csv"
PREDICTIONS_PATH = DATA_DIR / "multiwindow_best_model_predictions.csv"
FEATURE_MANIFEST_PATH = DATA_DIR / "multiwindow_feature_manifest.json"
ROBUST_SUMMARY_PATH = DATA_DIR / "multiwindow_robust_strategy_benchmark.csv"
EVENT_SUMMARY_PATH = DATA_DIR / "multiwindow_event_level_benchmark.csv"

TARGETS = ["is_within_30s_of_button", "is_within_60s_of_button"]
SPLIT_RATIOS = (0.6, 0.2, 0.2)
RANDOM_STATE = 42

LEAKY_COLUMNS = {
    "ts_second",
    "button_press_count",
    "button_rssi_mean",
    "is_button_second",
    "seconds_to_nearest_button",
    "event_window_id_30s",
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object
    uses_scaling: bool


def load_master_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["ts_second"] = pd.to_datetime(df["ts_second"], errors="coerce", format="mixed")
    df = df.dropna(subset=["ts_second"]).sort_values("ts_second").reset_index(drop=True)
    return df


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_rows = len(df)
    train_end = int(n_rows * SPLIT_RATIOS[0])
    val_end = train_end + int(n_rows * SPLIT_RATIOS[1])
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    return train_df, val_df, test_df


def build_feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    allowed_numeric = []
    for col in numeric_cols:
        if col in LEAKY_COLUMNS:
            continue
        if col.startswith("is_within_"):
            continue
        if "nearest_button" in col:
            continue
        if "event_window_id" in col:
            continue
        if col == "gap_seconds_from_prev":
            allowed_numeric.append(col)
            continue
        allowed_numeric.append(col)

    base_cols = [
        c
        for c in [
            "g_rssi_mean",
            "g_temperature_mean",
            "g_accx_mean",
            "g_accy_mean",
            "g_accz_mean",
            "g_battvoltage_mean",
            "g_txpower_mean",
            "g_movcounter_mean",
            "g_calibrated_accx_mean",
            "g_calibrated_accy_mean",
            "g_calibrated_accz_mean",
            "md30_air_temperature_mean",
            "md30_relative_humidity_mean",
            "md30_surface_temperature_mean",
            "md30_grip_mean",
            "md30_water_layer_thickness_mean",
            "md30_ice_layer_thickness_mean",
            "md30_snow_layer_thickness_mean",
            "g_acc_magnitude",
            "g_calibrated_acc_magnitude",
            "g_acc_magnitude_delta",
            "g_risk_proxy_base",
            "gap_seconds_from_prev",
            "route_cluster_id",
            "has_gps",
            "has_route",
            "has_g_data",
            "has_md30",
        ]
        if c in allowed_numeric
    ]
    rolling_cols = [c for c in allowed_numeric if "roll" in c]
    all_numeric = [c for c in allowed_numeric if c != "is_button_second"]

    feature_sets = {
        "base": base_cols,
        "base_plus_roll": sorted(set(base_cols + rolling_cols)),
        "all_numeric": all_numeric,
    }
    return {name: cols for name, cols in feature_sets.items() if cols}


def make_model_specs() -> list[ModelSpec]:
    specs = [
        ModelSpec(
            name="dummy_prior",
            estimator=DummyClassifier(strategy="prior"),
            uses_scaling=False,
        ),
        ModelSpec(
            name="logistic_l2",
            estimator=LogisticRegression(
                C=0.05,
                class_weight=None,
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            uses_scaling=True,
        ),
        ModelSpec(
            name="logistic_balanced",
            estimator=LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            uses_scaling=True,
        ),
        ModelSpec(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                class_weight="balanced_subsample",
            ),
            uses_scaling=False,
        ),
        ModelSpec(
            name="hist_gb",
            estimator=HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=50,
                random_state=RANDOM_STATE,
            ),
            uses_scaling=False,
        ),
    ]
    if XGBClassifier is not None:
        specs.append(
            ModelSpec(
                name="xgboost",
                estimator=XGBClassifier(
                    n_estimators=250,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                ),
                uses_scaling=False,
            )
        )
    return specs


def build_pipeline(model_spec: ModelSpec, feature_columns: list[str]) -> Pipeline:
    numeric_transformer_steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_spec.uses_scaling:
        numeric_transformer_steps.append(("scaler", StandardScaler()))

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=numeric_transformer_steps),
                feature_columns,
            )
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model_spec.estimator),
        ]
    )


def threshold_grid() -> np.ndarray:
    return np.round(np.arange(0.05, 0.96, 0.05), 2)


def pick_best_threshold(y_true: pd.Series, proba: np.ndarray) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_metrics = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "alert_rate": 0.0}
    best_f1 = -1.0

    for threshold in threshold_grid():
        pred = (proba >= threshold).astype(int)
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        alert_rate = float(pred.mean())
        if f1 > best_f1 or (f1 == best_f1 and precision > best_metrics["precision"]):
            best_f1 = f1
            best_threshold = float(threshold)
            best_metrics = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "alert_rate": alert_rate,
            }
    return best_threshold, best_metrics


def compute_classification_metrics(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    precision = precision_score(y_true, pred, zero_division=0)
    recall = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, proba) if y_true.nunique() > 1 else np.nan
    pr_auc = average_precision_score(y_true, proba) if y_true.nunique() > 1 else np.nan
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "alert_rate": float(pred.mean()),
        "positive_rate": float(y_true.mean()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def threshold_for_alert_rate(proba: np.ndarray, alert_rate: float) -> float:
    alert_rate = float(np.clip(alert_rate, 0.0, 1.0))
    if alert_rate <= 0:
        return 1.0
    if alert_rate >= 1:
        return 0.0
    return float(np.quantile(proba, max(0.0, 1.0 - alert_rate)))


def fit_isotonic_calibrator(val_proba: np.ndarray, y_val: pd.Series) -> IsotonicRegression:
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(val_proba, y_val.to_numpy())
    return calibrator


def event_level_metrics(
    timestamps: pd.Series,
    button_counts: pd.Series,
    y_true: pd.Series,
    proba: np.ndarray,
    threshold: float,
    lookback_seconds: int,
) -> dict[str, float]:
    eval_df = pd.DataFrame(
        {
            "ts_second": pd.to_datetime(timestamps, errors="coerce", format="mixed"),
            "button_press_count": pd.to_numeric(button_counts, errors="coerce").fillna(0).astype(int),
            "y_true": pd.to_numeric(y_true, errors="coerce").fillna(0).astype(int),
            "proba": proba,
        }
    ).dropna(subset=["ts_second"])
    eval_df["pred_alert"] = (eval_df["proba"] >= threshold).astype(int)

    event_ts = eval_df.loc[eval_df["button_press_count"] > 0, "ts_second"].drop_duplicates().sort_values()
    if event_ts.empty:
        false_alert_hours = max((len(eval_df) / 3600.0), 1e-9)
        false_alerts = int(((eval_df["pred_alert"] == 1) & (eval_df["y_true"] == 0)).sum())
        return {
            "events_total": 0,
            "events_warned": 0,
            "event_recall": 0.0,
            "mean_lead_seconds": np.nan,
            "median_lead_seconds": np.nan,
            "false_alerts_per_hour": false_alerts / false_alert_hours,
        }

    leads: list[float] = []
    warned = 0
    for ts in event_ts:
        window = eval_df[(eval_df["ts_second"] >= ts - pd.Timedelta(seconds=lookback_seconds)) & (eval_df["ts_second"] < ts)]
        crossings = window.loc[window["pred_alert"] == 1, "ts_second"]
        if crossings.empty:
            continue
        first_cross = crossings.min()
        warned += 1
        leads.append(float((ts - first_cross).total_seconds()))

    negative_seconds = eval_df.loc[eval_df["y_true"] == 0]
    hours = max((len(negative_seconds) / 3600.0), 1e-9)
    false_alerts = int(((negative_seconds["pred_alert"] == 1)).sum())
    return {
        "events_total": int(len(event_ts)),
        "events_warned": int(warned),
        "event_recall": float(warned / len(event_ts)),
        "mean_lead_seconds": float(np.mean(leads)) if leads else np.nan,
        "median_lead_seconds": float(np.median(leads)) if leads else np.nan,
        "false_alerts_per_hour": float(false_alerts / hours),
    }


def run_benchmark(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]], pd.DataFrame, pd.DataFrame]:
    feature_sets = build_feature_sets(df)
    model_specs = make_model_specs()
    train_df, val_df, test_df = chronological_split(df)

    summary_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    robust_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []

    best_test_pr_auc = -np.inf
    best_prediction_frame: pd.DataFrame | None = None

    for target in TARGETS:
        for feature_set_name, feature_columns in feature_sets.items():
            X_train = train_df[feature_columns]
            X_val = val_df[feature_columns]
            X_test = test_df[feature_columns]
            y_train = train_df[target].fillna(0).astype(int)
            y_val = val_df[target].fillna(0).astype(int)
            y_test = test_df[target].fillna(0).astype(int)

            for model_spec in model_specs:
                pipeline = build_pipeline(model_spec, feature_columns)
                pipeline.fit(X_train, y_train)

                val_proba = pipeline.predict_proba(X_val)[:, 1]
                test_proba = pipeline.predict_proba(X_test)[:, 1]
                calibrator = fit_isotonic_calibrator(val_proba, y_val)
                val_proba_cal = calibrator.transform(val_proba)
                test_proba_cal = calibrator.transform(test_proba)

                chosen_threshold, val_threshold_metrics = pick_best_threshold(y_val, val_proba)
                val_metrics = compute_classification_metrics(y_val, val_proba, chosen_threshold)
                test_metrics = compute_classification_metrics(y_test, test_proba, chosen_threshold)

                summary_rows.append(
                    {
                        "target": target,
                        "feature_set": feature_set_name,
                        "model": model_spec.name,
                        "n_features": len(feature_columns),
                        "rows_train": len(train_df),
                        "rows_val": len(val_df),
                        "rows_test": len(test_df),
                        "threshold": chosen_threshold,
                        "val_roc_auc": val_metrics["roc_auc"],
                        "val_pr_auc": val_metrics["pr_auc"],
                        "val_precision": val_metrics["precision"],
                        "val_recall": val_metrics["recall"],
                        "val_f1": val_metrics["f1"],
                        "test_roc_auc": test_metrics["roc_auc"],
                        "test_pr_auc": test_metrics["pr_auc"],
                        "test_precision": test_metrics["precision"],
                        "test_recall": test_metrics["recall"],
                        "test_f1": test_metrics["f1"],
                        "test_alert_rate": test_metrics["alert_rate"],
                        "test_positive_rate": test_metrics["positive_rate"],
                        "tp": test_metrics["tp"],
                        "fp": test_metrics["fp"],
                        "tn": test_metrics["tn"],
                        "fn": test_metrics["fn"],
                    }
                )

                strategy_specs = [
                    ("raw_val_f1", test_proba, chosen_threshold),
                    ("calibrated_val_f1", test_proba_cal, pick_best_threshold(y_val, val_proba_cal)[0]),
                    ("raw_match_positive_rate", test_proba, threshold_for_alert_rate(val_proba, float(y_val.mean()))),
                    ("cal_match_positive_rate", test_proba_cal, threshold_for_alert_rate(val_proba_cal, float(y_val.mean()))),
                    ("raw_alert_rate_1pct", test_proba, threshold_for_alert_rate(val_proba, 0.01)),
                    ("raw_alert_rate_2pct", test_proba, threshold_for_alert_rate(val_proba, 0.02)),
                ]
                lookback_seconds = 60 if "60s" in target else 30
                for strategy_name, strategy_test_proba, strategy_threshold in strategy_specs:
                    metrics = compute_classification_metrics(y_test, strategy_test_proba, strategy_threshold)
                    robust_rows.append(
                        {
                            "target": target,
                            "feature_set": feature_set_name,
                            "model": model_spec.name,
                            "strategy": strategy_name,
                            "threshold": strategy_threshold,
                            "test_roc_auc": metrics["roc_auc"],
                            "test_pr_auc": metrics["pr_auc"],
                            "test_precision": metrics["precision"],
                            "test_recall": metrics["recall"],
                            "test_f1": metrics["f1"],
                            "test_alert_rate": metrics["alert_rate"],
                            "test_positive_rate": metrics["positive_rate"],
                            "test_brier": float(brier_score_loss(y_test, strategy_test_proba)),
                        }
                    )
                    event_metrics = event_level_metrics(
                        timestamps=test_df["ts_second"],
                        button_counts=test_df["button_press_count"],
                        y_true=y_test,
                        proba=strategy_test_proba,
                        threshold=strategy_threshold,
                        lookback_seconds=lookback_seconds,
                    )
                    event_rows.append(
                        {
                            "target": target,
                            "feature_set": feature_set_name,
                            "model": model_spec.name,
                            "strategy": strategy_name,
                            "threshold": strategy_threshold,
                            **event_metrics,
                        }
                    )

                threshold_rows.append(
                    {
                        "target": target,
                        "feature_set": feature_set_name,
                        "model": model_spec.name,
                        "threshold": chosen_threshold,
                        "validation_precision": val_threshold_metrics["precision"],
                        "validation_recall": val_threshold_metrics["recall"],
                        "validation_f1": val_threshold_metrics["f1"],
                        "validation_alert_rate": val_threshold_metrics["alert_rate"],
                        "validation_mean_proba": float(val_proba.mean()),
                        "validation_p95_proba": float(np.quantile(val_proba, 0.95)),
                        "test_mean_proba": float(test_proba.mean()),
                        "test_p95_proba": float(np.quantile(test_proba, 0.95)),
                        "validation_mean_proba_cal": float(val_proba_cal.mean()),
                        "validation_p95_proba_cal": float(np.quantile(val_proba_cal, 0.95)),
                        "test_mean_proba_cal": float(test_proba_cal.mean()),
                        "test_p95_proba_cal": float(np.quantile(test_proba_cal, 0.95)),
                    }
                )

                if test_metrics["pr_auc"] > best_test_pr_auc:
                    best_test_pr_auc = test_metrics["pr_auc"]
                    best_prediction_frame = pd.DataFrame(
                        {
                            "ts_second": test_df["ts_second"].astype(str),
                            "target": target,
                            "model": model_spec.name,
                            "feature_set": feature_set_name,
                            "chosen_threshold": chosen_threshold,
                            "y_true": y_test.to_numpy(),
                            "y_proba": test_proba,
                            "y_proba_calibrated": test_proba_cal,
                            "y_pred": (test_proba >= chosen_threshold).astype(int),
                        }
                    )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["target", "test_pr_auc", "test_roc_auc"],
        ascending=[True, False, False],
    )
    threshold_df = pd.DataFrame(threshold_rows).sort_values(
        ["target", "validation_f1", "validation_precision"],
        ascending=[True, False, False],
    )
    robust_df = pd.DataFrame(robust_rows).sort_values(
        ["target", "strategy", "test_pr_auc", "test_f1"],
        ascending=[True, True, False, False],
    )
    event_df = pd.DataFrame(event_rows).sort_values(
        ["target", "strategy", "event_recall", "mean_lead_seconds"],
        ascending=[True, True, False, False],
    )
    predictions_df = best_prediction_frame if best_prediction_frame is not None else pd.DataFrame()
    return summary_df, threshold_df, predictions_df, feature_sets, robust_df, event_df


def main() -> None:
    if not MASTER_PATH.exists():
        raise FileNotFoundError(f"Missing required dataset: {MASTER_PATH}")

    df = load_master_dataset(MASTER_PATH)
    summary_df, threshold_df, predictions_df, feature_sets, robust_df, event_df = run_benchmark(df)

    summary_df.to_csv(SUMMARY_PATH, index=False)
    threshold_df.to_csv(THRESHOLD_PATH, index=False)
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)
    robust_df.to_csv(ROBUST_SUMMARY_PATH, index=False)
    event_df.to_csv(EVENT_SUMMARY_PATH, index=False)
    FEATURE_MANIFEST_PATH.write_text(json.dumps(feature_sets, indent=2), encoding="utf-8")

    print(f"Wrote summary: {SUMMARY_PATH}")
    print(f"Wrote thresholds: {THRESHOLD_PATH}")
    print(f"Wrote best-model predictions: {PREDICTIONS_PATH}")
    print(f"Wrote robust strategy summary: {ROBUST_SUMMARY_PATH}")
    print(f"Wrote event-level summary: {EVENT_SUMMARY_PATH}")
    print(f"Wrote feature manifest: {FEATURE_MANIFEST_PATH}")
    print()
    print("Top results by target:")
    print(
        summary_df.groupby("target", as_index=False)
        .head(5)[["target", "model", "feature_set", "threshold", "test_pr_auc", "test_f1", "test_recall"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

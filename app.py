from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_TABLES = ROOT / "reports" / "tables"
REPORT_FIGURES = ROOT / "reports" / "figures"

MASTER_PATH = DATA_DIR / "master_timeline_aligned.csv"
ROUTE_TRACE_PATH = DATA_DIR / "route_trace_points.csv"
REASON_PATH = DATA_DIR / "event_reason_inference.csv"
FEATURE_MANIFEST_PATH = DATA_DIR / "multiwindow_feature_manifest.json"
RECOMMENDED_PATH = REPORT_TABLES / "exhibition_recommended_operating_points.csv"

FIGURE_PATHS = {
    "feature_diff": REPORT_FIGURES / "feature_distribution_top_differences.png",
    "spatial": REPORT_FIGURES / "spatial_snapshot_hazard_context.png",
    "tradeoff": REPORT_FIGURES / "exhibition_window_comparison_metrics.png",
    "event_tradeoff": REPORT_FIGURES / "exhibition_window_comparison_events.png",
}

REASON_LABELS = {
    "surface_condition_risk": "Surface condition",
    "vehicle_dynamics_risk": "Vehicle movement",
    "environmental_transition": "Weather transition",
    "mixed_or_unknown": "Mixed / unknown",
}

REASON_COLORS = {
    "Surface condition": "#f59e0b",
    "Vehicle movement": "#2563eb",
    "Weather transition": "#0f766e",
    "Mixed / unknown": "#94a3b8",
}

REASON_DESCRIPTIONS = {
    "Surface condition": "slippery, grip-related road risk",
    "Vehicle movement": "bumps, jolts, sudden motion",
    "Weather transition": "changing environmental conditions",
    "Mixed / unknown": "no clear single cause",
}

FRIENDLY_LABELS = {
    "md30_grip_mean": "Road grip",
    "md30_surface_temperature_mean": "Road surface temp",
    "md30_air_temperature_mean": "Air temp",
    "md30_water_layer_thickness_mean": "Water on road",
    "md30_ice_layer_thickness_mean": "Ice on road",
    "g_acc_magnitude": "Vehicle vibration",
    "g_acc_magnitude_delta": "Sudden motion change",
    "g_risk_proxy_base": "Base road-risk signal",
}

FEATURE_HELP = {
    "md30_grip_mean": "Higher grip usually means better traction.",
    "md30_surface_temperature_mean": "Colder road surfaces can be trickier.",
    "md30_air_temperature_mean": "Helps the model understand the weather context.",
    "md30_water_layer_thickness_mean": "More water can increase slip risk.",
    "md30_ice_layer_thickness_mean": "Ice is a strong risk signal.",
    "g_acc_magnitude": "How much movement or vibration the device feels.",
    "g_acc_magnitude_delta": "How sharply that movement changes.",
    "g_risk_proxy_base": "A combined signal already engineered from the sensors.",
}

CONTROLLED_FEATURES = [
    "md30_grip_mean",
    "md30_surface_temperature_mean",
    "md30_air_temperature_mean",
    "md30_water_layer_thickness_mean",
    "md30_ice_layer_thickness_mean",
    "g_acc_magnitude",
    "g_acc_magnitude_delta",
    "g_risk_proxy_base",
]


st.set_page_config(page_title="Road Hazard Demo", layout="wide", initial_sidebar_state="collapsed")


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_master() -> pd.DataFrame:
    df = pd.read_csv(MASTER_PATH)
    df["ts_second"] = pd.to_datetime(df["ts_second"], errors="coerce", format="mixed")
    return df.dropna(subset=["ts_second"]).sort_values("ts_second").reset_index(drop=True)


@st.cache_data
def load_route_trace() -> pd.DataFrame:
    df = pd.read_csv(ROUTE_TRACE_PATH)
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", format="mixed")
    return df.dropna(subset=["ts", "lat", "lon"]).sort_values("ts").reset_index(drop=True)


@st.cache_data
def load_reason_data() -> pd.DataFrame:
    df = pd.read_csv(REASON_PATH)
    df["event_ts"] = pd.to_datetime(df["event_ts"], errors="coerce", format="mixed")
    df["reason_label"] = df["pred_reason"].map(REASON_LABELS).fillna(df["pred_reason"])
    return df.dropna(subset=["event_ts"]).sort_values("event_ts").reset_index(drop=True)


@st.cache_data
def load_feature_manifest() -> dict[str, list[str]]:
    with FEATURE_MANIFEST_PATH.open() as handle:
        return json.load(handle)


def require_files(paths: list[Path]) -> None:
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.exists()]
    if missing:
        st.error("Missing required files:\n- " + "\n- ".join(missing))
        st.stop()


def _fit_pipeline_safely(pipeline: Pipeline, features: pd.DataFrame, target: pd.Series) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
        pipeline.fit(features, target)


def _predict_proba_safely(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
        return pipeline.predict_proba(features)


@st.cache_resource
def train_demo_model(master: pd.DataFrame, feature_columns: tuple[str, ...]) -> dict[str, object]:
    target = "is_within_60s_of_button"
    df = master[list(feature_columns) + [target]].copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    quantiles = {}
    for column in feature_columns:
        series = pd.to_numeric(df[column], errors="coerce")
        low = series.quantile(0.01)
        high = series.quantile(0.99)
        quantiles[column] = (low, high)
        if pd.notna(low) and pd.notna(high):
            df[column] = series.clip(lower=low, upper=high)
    df[target] = df[target].fillna(0).astype(int)

    split_idx = max(int(len(df) * 0.8), 1)
    x_train = df.iloc[:split_idx][list(feature_columns)]
    y_train = df.iloc[:split_idx][target]
    x_test = df.iloc[split_idx:][list(feature_columns)]
    y_test = df.iloc[split_idx:][target]

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=0.05,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                    solver="liblinear",
                ),
            ),
        ]
    )
    _fit_pipeline_safely(pipeline, x_train, y_train)

    roc_auc = None
    pr_auc = None
    if len(x_test) > 0 and y_test.nunique() > 1:
        test_proba = _predict_proba_safely(pipeline, x_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, test_proba))
        pr_auc = float(average_precision_score(y_test, test_proba))

    final_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=0.05,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                    solver="liblinear",
                ),
            ),
        ]
    )
    _fit_pipeline_safely(final_pipeline, df[list(feature_columns)], df[target])

    baseline = df[list(feature_columns)].median(numeric_only=True).to_dict()
    return {
        "pipeline": final_pipeline,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "baseline": baseline,
        "clip_bounds": quantiles,
    }


def build_profiles(master: pd.DataFrame, feature_columns: list[str]) -> dict[str, dict[str, object]]:
    clean_master = master.replace([np.inf, -np.inf], np.nan).copy()
    safe_mask = (clean_master["is_within_60s_of_button"] == 0) & (
        clean_master["g_risk_proxy_base"] <= clean_master["g_risk_proxy_base"].quantile(0.35)
    )
    wet_mask = clean_master["md30_water_layer_thickness_mean"] >= clean_master["md30_water_layer_thickness_mean"].quantile(0.75)
    icy_mask = (
        (clean_master["md30_ice_layer_thickness_mean"] >= clean_master["md30_ice_layer_thickness_mean"].quantile(0.75))
        | (
            (clean_master["md30_surface_temperature_mean"] <= clean_master["md30_surface_temperature_mean"].quantile(0.25))
            & (clean_master["md30_grip_mean"] <= clean_master["md30_grip_mean"].quantile(0.25))
        )
    )
    rough_mask = (
        clean_master["g_acc_magnitude_delta"].abs() >= clean_master["g_acc_magnitude_delta"].abs().quantile(0.75)
    ) | (clean_master["g_acc_magnitude"] >= clean_master["g_acc_magnitude"].quantile(0.75))

    overall = clean_master[feature_columns].median(numeric_only=True)

    def build_profile(mask: pd.Series, subtitle: str) -> dict[str, object]:
        sample_columns = feature_columns + ["route_name"]
        if "route_cluster_id" not in feature_columns:
            sample_columns.append("route_cluster_id")
        sample = clean_master.loc[mask, sample_columns].copy()
        if sample.empty:
            sample = clean_master[sample_columns].copy()
        medians = sample[feature_columns].median(numeric_only=True).fillna(overall)
        route_mode = sample["route_name"].mode()
        cluster_mode = pd.to_numeric(sample["route_cluster_id"], errors="coerce").dropna().mode()
        return {
            "features": medians.to_dict(),
            "route_name": route_mode.iloc[0] if not route_mode.empty else "Route 1",
            "route_cluster_id": float(cluster_mode.iloc[0]) if not cluster_mode.empty else 1.0,
            "subtitle": subtitle,
        }

    return {
        "Calm drive": build_profile(safe_mask, "Low-noise baseline with calmer conditions."),
        "Wet road": build_profile(wet_mask, "Water builds up and the road starts to feel less stable."),
        "Icy patch": build_profile(icy_mask, "Cold surface, lower grip, and a sharper chance of slip."),
        "Bumpy ride": build_profile(rough_mask, "Movement spikes even if the surface itself is not the worst."),
    }


def make_slider_bounds(master: pd.DataFrame, feature: str) -> tuple[float, float, float]:
    series = pd.to_numeric(master[feature], errors="coerce").dropna()
    if series.empty:
        return 0.0, 1.0, 0.1
    low = float(series.quantile(0.05))
    high = float(series.quantile(0.95))
    if np.isclose(low, high):
        high = low + 1.0
    span = high - low
    step = max(round(span / 100, 3), 0.01)
    return low, high, step


def _apply_clip_bounds(frame: pd.DataFrame, clip_bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    clipped = frame.copy()
    for column, bounds in clip_bounds.items():
        low, high = bounds
        if column not in clipped.columns or pd.isna(low) or pd.isna(high):
            continue
        clipped[column] = pd.to_numeric(clipped[column], errors="coerce").clip(lower=low, upper=high)
    return clipped


def predict_probability(
    pipeline: Pipeline,
    row: dict[str, float],
    feature_columns: list[str],
    clip_bounds: dict[str, tuple[float, float]],
) -> float:
    frame = pd.DataFrame([{col: row.get(col, np.nan) for col in feature_columns}])
    frame = _apply_clip_bounds(frame, clip_bounds)
    return float(_predict_proba_safely(pipeline, frame)[0, 1])


def predict_probabilities(
    pipeline: Pipeline,
    frame: pd.DataFrame,
    feature_columns: list[str],
    clip_bounds: dict[str, tuple[float, float]],
) -> np.ndarray:
    feature_frame = frame.reindex(columns=feature_columns).copy()
    feature_frame = _apply_clip_bounds(feature_frame, clip_bounds)
    return _predict_proba_safely(pipeline, feature_frame)[:, 1]


def feature_impacts(
    pipeline: Pipeline,
    current_row: dict[str, float],
    baseline_row: dict[str, float],
    feature_columns: list[str],
    clip_bounds: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    current_df = pd.DataFrame([{col: current_row.get(col, np.nan) for col in feature_columns}])
    baseline_df = pd.DataFrame([{col: baseline_row.get(col, np.nan) for col in feature_columns}])
    current_df = _apply_clip_bounds(current_df, clip_bounds)
    baseline_df = _apply_clip_bounds(baseline_df, clip_bounds)

    transformed_current = pipeline.named_steps["scaler"].transform(
        pipeline.named_steps["imputer"].transform(current_df)
    )[0]
    transformed_baseline = pipeline.named_steps["scaler"].transform(
        pipeline.named_steps["imputer"].transform(baseline_df)
    )[0]
    coefs = pipeline.named_steps["model"].coef_[0]
    delta = (transformed_current - transformed_baseline) * coefs

    items = []
    for idx, feature in enumerate(feature_columns):
        if feature not in CONTROLLED_FEATURES:
            continue
        items.append(
            {
                "feature": FRIENDLY_LABELS.get(feature, feature),
                "impact": float(delta[idx]),
                "value": float(current_row.get(feature, np.nan)),
            }
        )
    impacts = pd.DataFrame(items)
    if impacts.empty:
        return impacts
    return impacts.sort_values("impact", ascending=False).reset_index(drop=True)


def risk_band(probability: float, threshold: float) -> tuple[str, str]:
    if probability >= max(threshold * 1.6, 0.35):
        return "High", "#c2410c"
    if probability >= threshold:
        return "Medium", "#b45309"
    return "Low", "#0f766e"


def make_reason_chart(reasons: pd.DataFrame) -> go.Figure:
    counts = reasons["reason_label"].value_counts().rename_axis("reason").reset_index(name="count")
    fig = px.pie(
        counts,
        names="reason",
        values="count",
        hole=0.58,
        color="reason",
        color_discrete_map=REASON_COLORS,
    )
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), showlegend=True)
    return fig


def make_replay_risk_mix_chart(event_points: pd.DataFrame) -> go.Figure:
    counts = event_points["reason_label"].value_counts().rename_axis("Risk type").reset_index(name="Events")
    fig = px.bar(
        counts,
        x="Risk type",
        y="Events",
        color="Risk type",
        color_discrete_map=REASON_COLORS,
        title="Which risk types appeared across all button presses?",
    )
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10), showlegend=False, xaxis_title="", yaxis_title="Button presses")
    return fig


def make_replay_risk_timeline(event_points: pd.DataFrame) -> go.Figure:
    timeline = event_points.copy()
    timeline["event_order"] = np.arange(1, len(timeline) + 1)
    fig = px.scatter(
        timeline,
        x="event_order",
        y="risk_score",
        color="reason_label",
        size="pred_confidence",
        hover_data={
            "event_time_label": True,
            "route_name": True,
            "risk_score": ":.1%",
            "pred_confidence": ":.1%",
            "event_order": False,
            "reason_label": False,
        },
        color_discrete_map=REASON_COLORS,
        title="How predicted risk changes across all button presses",
    )
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Replay order", yaxis_title="Predicted risk")
    fig.update_yaxes(tickformat=".0%")
    return fig


def make_top_risk_table(event_points: pd.DataFrame) -> pd.DataFrame:
    table = event_points.copy()
    table["Time"] = table["event_time_label"]
    table["Route"] = table["route_name"].fillna("Unknown route")
    table["Likely risk"] = table["reason_label"]
    table["Predicted risk"] = table["risk_score"]
    table["Confidence"] = table["pred_confidence"]
    return table[["Time", "Route", "Likely risk", "Predicted risk", "Confidence"]].sort_values(
        ["Predicted risk", "Confidence"], ascending=False
    )


def make_event_risk_distribution_chart(event_points: pd.DataFrame) -> go.Figure:
    hist = px.histogram(
        event_points,
        x="risk_score",
        nbins=16,
        color="reason_label",
        color_discrete_map=REASON_COLORS,
        title="Distribution of predicted hazard risk across replayed events",
    )
    hist.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis_title="Predicted risk",
        yaxis_title="Event count",
        bargap=0.08,
    )
    hist.update_xaxes(tickformat=".0%")
    return hist


def make_route_event_count_chart(event_points: pd.DataFrame) -> go.Figure:
    route_counts = (
        event_points["route_name"]
        .fillna("Unknown route")
        .value_counts()
        .rename_axis("Route")
        .reset_index(name="Events")
    )
    fig = px.bar(
        route_counts,
        x="Route",
        y="Events",
        color="Events",
        color_continuous_scale="Tealgrn",
        title="Where hazard events are concentrated by route",
    )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis_title="",
        yaxis_title="Hazard events",
        coloraxis_showscale=False,
    )
    return fig


def make_confidence_vs_risk_chart(event_points: pd.DataFrame) -> go.Figure:
    scatter = event_points.copy()
    scatter["Route"] = scatter["route_name"].fillna("Unknown route")
    fig = px.scatter(
        scatter,
        x="pred_confidence",
        y="risk_score",
        color="reason_label",
        size="risk_score",
        hover_data={
            "event_time_label": True,
            "Route": True,
            "pred_confidence": ":.1%",
            "risk_score": ":.1%",
            "reason_label": False,
        },
        color_discrete_map=REASON_COLORS,
        title="Confidence versus predicted risk across replayed events",
    )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis_title="Category confidence",
        yaxis_title="Predicted risk",
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    return fig


def build_eda_summary(event_points: pd.DataFrame) -> list[dict[str, str]]:
    if event_points.empty:
        return []

    dominant_route = event_points["route_name"].fillna("Unknown route").value_counts().idxmax()
    avg_confidence = float(event_points["pred_confidence"].mean())
    high_risk_share = float((event_points["risk_score"] >= 0.5).mean())

    return [
        {
            "label": "Replay-ready events",
            "value": f"{len(event_points):,}",
            "detail": "Button presses that were matched to route points and could be analyzed spatially.",
            "color": "#0f766e",
        },
        {
            "label": "Average confidence",
            "value": f"{avg_confidence:.0%}",
            "detail": "Mean model confidence for the inferred hazard category across replayed events.",
            "color": "#2563eb",
        },
        {
            "label": "High-risk share",
            "value": f"{high_risk_share:.0%}",
            "detail": f"Share of replayed events scoring at least 50% predicted risk, with the strongest concentration on {dominant_route}.",
            "color": "#c2410c",
        },
    ]


def build_eda_highlights(event_points: pd.DataFrame) -> list[str]:
    if event_points.empty:
        return []

    dominant_risk = event_points["reason_label"].value_counts().idxmax()
    dominant_share = event_points["reason_label"].value_counts(normalize=True).loc[dominant_risk]
    top_route = event_points["route_name"].fillna("Unknown route").value_counts().idxmax()
    top_route_share = event_points["route_name"].fillna("Unknown route").value_counts(normalize=True).loc[top_route]
    high_risk_share = (event_points["risk_score"] >= 0.7).mean()
    median_conf = event_points["pred_confidence"].median()

    return [
        f"{dominant_risk} is the most common inferred pattern, appearing in about {dominant_share:.0%} of replayed events.",
        f"{top_route} carries the largest share of hazard events, accounting for roughly {top_route_share:.0%} of the replay.",
        f"About {high_risk_share:.0%} of replayed events score at or above 70% predicted risk.",
        f"The median category confidence across replayed events is {median_conf:.0%}.",
    ]


def build_replay_summary(event_points: pd.DataFrame) -> list[dict[str, str]]:
    if event_points.empty:
        return []

    dominant_risk = event_points["reason_label"].value_counts().idxmax()
    dominant_share = event_points["reason_label"].value_counts(normalize=True).loc[dominant_risk]
    strongest_event = event_points.sort_values(["risk_score", "pred_confidence"], ascending=False).iloc[0]
    avg_risk = event_points["risk_score"].mean()
    route_count = event_points["route_name"].fillna("Unknown route").nunique()

    return [
        {
            "label": "Main thing happening",
            "value": dominant_risk,
            "detail": f"{REASON_DESCRIPTIONS.get(dominant_risk, '').capitalize()} across {dominant_share:.0%} of replayed button presses.",
            "color": REASON_COLORS.get(dominant_risk, "#94a3b8"),
        },
        {
            "label": "Strongest moment",
            "value": f"{strongest_event['risk_score']:.0%} risk",
            "detail": f"{strongest_event['reason_label']} on {strongest_event['event_time_label']}.",
            "color": REASON_COLORS.get(strongest_event["reason_label"], "#111827"),
        },
        {
            "label": "Overall pattern",
            "value": f"{avg_risk:.0%} average risk",
            "detail": f"Replay covers {len(event_points):,} button presses across {route_count} routes.",
            "color": "#111827",
        },
    ]


def build_current_replay_snapshot(current: pd.Series | None) -> dict[str, str]:
    if current is None or len(current) == 0:
        return {}
    return {
        "risk_name": str(current["reason_label"]),
        "risk_color": REASON_COLORS.get(str(current["reason_label"]), "#94a3b8"),
        "risk_description": REASON_DESCRIPTIONS.get(str(current["reason_label"]), ""),
        "predicted_risk": f"{float(current['risk_score']):.0%}",
        "confidence": f"{float(current['pred_confidence']):.0%}",
        "time": str(current["event_time_label"]),
        "route": str(current.get("route_name", "Unknown route")),
    }


def filter_replay_points(event_points: pd.DataFrame, route_name: str) -> pd.DataFrame:
    if event_points.empty or route_name == "All routes":
        return event_points.reset_index(drop=True)
    filtered = event_points[event_points["route_name"] == route_name].copy()
    if filtered.empty:
        return event_points.reset_index(drop=True)
    return filtered.reset_index(drop=True)


def render_scroll_keeper() -> None:
    components.html(
        """
        <script>
        const parentWindow = window.parent;
        const key = "road-hazard-scroll-y";

        const saveScroll = () => {
            parentWindow.sessionStorage.setItem(key, String(parentWindow.scrollY || 0));
        };

        parentWindow.addEventListener("scroll", saveScroll, { passive: true });
        saveScroll();

        const restoreScroll = () => {
            const saved = parentWindow.sessionStorage.getItem(key);
            if (saved !== null) {
                parentWindow.scrollTo({ top: parseInt(saved, 10) || 0, behavior: "auto" });
            }
        };

        setTimeout(restoreScroll, 0);
        setTimeout(restoreScroll, 120);
        setTimeout(restoreScroll, 300);
        </script>
        """,
        height=0,
    )


def make_timeline_chart(master: pd.DataFrame) -> go.Figure:
    timeline = master[["ts_second", "g_risk_proxy_base", "is_within_60s_of_button"]].copy()
    timeline["day"] = timeline["ts_second"].dt.strftime("%b %d")
    daily = timeline.groupby("day", as_index=False).agg(
        avg_risk=("g_risk_proxy_base", "mean"),
        hazard_moments=("is_within_60s_of_button", "sum"),
    )
    fig = px.bar(
        daily,
        x="day",
        y="hazard_moments",
        color="avg_risk",
        color_continuous_scale="Tealgrn",
        title="Hazard-related moments across the collection days",
    )
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="", yaxis_title="Moments")
    return fig


def make_scenario_chart(scenarios: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        scenarios,
        x="Scenario",
        y="Risk",
        color="Risk",
        text="Label",
        color_continuous_scale="YlOrRd",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Predicted hazard chance")
    fig.update_yaxes(tickformat=".0%")
    return fig


def _map_center_zoom(df: pd.DataFrame) -> tuple[dict[str, float], float]:
    lat_min, lat_max = float(df["lat"].min()), float(df["lat"].max())
    lon_min, lon_max = float(df["lon"].min()), float(df["lon"].max())
    center = {"lat": (lat_min + lat_max) / 2, "lon": (lon_min + lon_max) / 2}
    max_span = max(lat_max - lat_min, lon_max - lon_min)
    if max_span < 0.01:
        zoom = 13
    elif max_span < 0.03:
        zoom = 11
    elif max_span < 0.08:
        zoom = 10
    elif max_span < 0.2:
        zoom = 9
    else:
        zoom = 8
    return center, zoom


def make_route_map(route_df: pd.DataFrame, route_name: str) -> go.Figure:
    plot_df = route_df if route_name == "All routes" else route_df[route_df["route_name"] == route_name]
    plot_df = plot_df.sort_values(["route_name", "ts"])
    center, zoom = _map_center_zoom(plot_df)
    fig = go.Figure()
    colors = ["#0f766e", "#0284c7", "#f59e0b", "#dc2626", "#7c3aed"]
    for idx, (name, route_points) in enumerate(plot_df.groupby("route_name", dropna=False)):
        color = colors[idx % len(colors)]
        fig.add_trace(
            go.Scattermapbox(
                lat=route_points["lat"],
                lon=route_points["lon"],
                mode="lines",
                line=dict(width=4, color=color),
                name=str(name),
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        mapbox=dict(style="open-street-map", center=center, zoom=zoom),
        height=470,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h"),
    )
    return fig


def make_event_table(master: pd.DataFrame, reasons: pd.DataFrame) -> pd.DataFrame:
    risk_column = "predicted_risk_60s" if "predicted_risk_60s" in master.columns else "g_risk_proxy_base"
    events = master.loc[master["button_press_count"] > 0, ["ts_second", "route_name", risk_column]].copy()
    if events.empty:
        return events
    events = events.merge(
        reasons[["event_ts", "reason_label", "pred_confidence"]],
        left_on="ts_second",
        right_on="event_ts",
        how="left",
    )
    events["Time"] = events["ts_second"].dt.strftime("%Y-%m-%d %H:%M:%S")
    events["Route"] = events["route_name"].fillna("Unknown route")
    events["Likely reason"] = events["reason_label"].fillna("Mixed / unknown")
    events["Confidence"] = events["pred_confidence"].fillna(0.0)
    events["Risk signal"] = events[risk_column].fillna(0.0)
    return events[["Time", "Route", "Likely reason", "Confidence", "Risk signal"]].sort_values(
        ["Confidence", "Risk signal"], ascending=False
    )


def build_event_replay_points(master: pd.DataFrame, route_trace: pd.DataFrame, reasons: pd.DataFrame) -> pd.DataFrame:
    event_rows = master.loc[master["button_press_count"] > 0].copy()
    if event_rows.empty or route_trace.empty:
        return pd.DataFrame()

    event_rows = event_rows.sort_values("ts_second")
    trace = route_trace.sort_values("ts").copy()
    matched = pd.merge_asof(
        event_rows,
        trace[["ts", "lat", "lon", "route_name"]],
        left_on="ts_second",
        right_on="ts",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=15),
    )
    matched = matched.dropna(subset=["lat", "lon"]).copy()
    if matched.empty:
        return matched

    if "route_name_y" in matched.columns:
        matched["route_name"] = matched["route_name_y"]
    elif "route_name_x" in matched.columns:
        matched["route_name"] = matched["route_name_x"]
    elif "route_name" not in matched.columns:
        matched["route_name"] = "Unknown route"

    matched = matched.merge(
        reasons[["event_ts", "reason_label", "pred_confidence"]],
        left_on="ts_second",
        right_on="event_ts",
        how="left",
    )
    matched["reason_label"] = matched["reason_label"].fillna("Mixed / unknown")
    matched["pred_confidence"] = matched["pred_confidence"].fillna(0.0)
    matched["risk_score"] = pd.to_numeric(
        matched.get("predicted_risk_60s", matched.get("g_risk_proxy_base", 0.0)),
        errors="coerce",
    ).fillna(0.0)
    matched["event_time_label"] = matched["ts_second"].dt.strftime("%Y-%m-%d %H:%M:%S")
    matched["event_frame"] = [f"{idx + 1:03d}" for idx in range(len(matched))]
    matched["risk_percent"] = matched["risk_score"].map(lambda v: f"{v:.0%}")
    matched["confidence_percent"] = matched["pred_confidence"].map(lambda v: f"{v:.0%}")
    matched["hover_text"] = matched.apply(
        lambda row: (
            f"{row['event_time_label']}<br>"
            f"Likely risk: {row['reason_label']}<br>"
            f"Predicted risk: {row['risk_percent']}<br>"
            f"Category confidence: {row['confidence_percent']}"
        ),
        axis=1,
    )
    return matched.reset_index(drop=True)


def make_all_events_replay_map(
    route_df: pd.DataFrame,
    event_points: pd.DataFrame,
    route_name: str = "All routes",
    current_index: int = 0,
) -> go.Figure:
    if event_points.empty:
        return go.Figure()

    plot_routes = route_df if route_name == "All routes" else route_df[route_df["route_name"] == route_name]
    replay_points = filter_replay_points(event_points, route_name)
    current_index = min(max(int(current_index), 0), len(replay_points) - 1)
    current = replay_points.iloc[current_index]
    seen = replay_points.iloc[: current_index + 1].copy()

    center_source = plot_routes[["lat", "lon"]].copy() if not plot_routes.empty else replay_points[["lat", "lon"]].copy()
    center, zoom = _map_center_zoom(center_source)

    base_traces: list[go.BaseTraceType] = []
    if not plot_routes.empty:
        for name, route_points in plot_routes.sort_values(["route_name", "ts"]).groupby("route_name", dropna=False):
            base_traces.append(
                go.Scattermapbox(
                    lat=route_points["lat"],
                    lon=route_points["lon"],
                    mode="lines",
                    line=dict(width=4, color="rgba(15,23,42,0.18)"),
                    name=str(name),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    category_traces: list[go.BaseTraceType] = []
    category_names = list(REASON_COLORS.keys())
    for category in category_names:
        category_df = seen[seen["reason_label"] == category].copy()
        category_traces.append(
            go.Scattermapbox(
                lat=category_df["lat"],
                lon=category_df["lon"],
                mode="markers",
                marker=dict(
                    size=(category_df["risk_score"].clip(0, 1) * 18 + 11).tolist(),
                    color=REASON_COLORS[category],
                    opacity=0.8,
                ),
                text=category_df["hover_text"] if not category_df.empty else [],
                hovertemplate="%{text}<extra></extra>",
                name=category,
            )
        )
    current_df = replay_points.iloc[[current_index]].copy()
    data = list(base_traces) + category_traces + [
        go.Scattermapbox(
            lat=[current["lat"]],
            lon=[current["lon"]],
            mode="markers+text",
            marker=dict(size=[(float(current["risk_score"]) * 24) + 18], color="#111827"),
            text=["Current event"],
            textposition="top right",
            customdata=current_df[["event_time_label", "reason_label", "risk_percent", "confidence_percent"]].to_numpy(),
            hovertemplate=(
                "%{customdata[0]}<br>"
                "Likely risk: %{customdata[1]}<br>"
                "Predicted risk: %{customdata[2]}<br>"
                "Category confidence: %{customdata[3]}<extra></extra>"
            ),
            name="Current event",
            showlegend=False,
        ),
        go.Scattermapbox(
            lat=[current["lat"]],
            lon=[current["lon"]],
            mode="markers",
            marker=dict(size=[(float(current["risk_score"]) * 28) + 28], color="rgba(17,24,39,0.16)"),
            hoverinfo="skip",
            showlegend=False,
            name="Current event halo",
        ),
    ]

    fig = go.Figure(data=data)
    fig.update_layout(
        mapbox=dict(style="open-street-map", center=center, zoom=zoom),
        height=700,
        margin=dict(l=0, r=0, t=40, b=0),
        title=f"Replay point {current_index + 1} of {len(replay_points)}",
        legend=dict(orientation="h"),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    return fig


def main() -> None:
    require_files(
        [
            MASTER_PATH,
            ROUTE_TRACE_PATH,
            REASON_PATH,
            FEATURE_MANIFEST_PATH,
            RECOMMENDED_PATH,
            *FIGURE_PATHS.values(),
        ]
    )

    master = load_master()
    route_trace = load_route_trace()
    reasons = load_reason_data()
    feature_manifest = load_feature_manifest()
    recommended = load_csv(RECOMMENDED_PATH)

    feature_columns = [col for col in feature_manifest.get("base", []) if col in master.columns]
    model_bundle = train_demo_model(master, tuple(feature_columns))
    pipeline = model_bundle["pipeline"]
    master["predicted_risk_60s"] = predict_probabilities(pipeline, master, feature_columns, model_bundle["clip_bounds"])
    profiles = build_profiles(master, feature_columns)
    event_table = make_event_table(master, reasons)
    event_replay_points = build_event_replay_points(master, route_trace, reasons)
    recommended_60s = recommended[recommended["target_window"] == "60S"].copy()
    if recommended_60s.empty:
        threshold = 0.2
        event_recall = None
        lead_seconds = None
    else:
        best_row = recommended_60s.sort_values("selection_score", ascending=False).iloc[0]
        threshold = float(best_row["threshold"])
        event_recall = float(best_row["event_recall"])
        lead_seconds = float(best_row["mean_lead_seconds"])

    st.markdown(
        """
        <style>
        .stApp {background: #ffffff;}
        .block-container {max-width: 1320px; padding-top: 0.5rem; padding-bottom: 2rem;}
        [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], #MainMenu, footer {display:none;}
        .hero {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.05);
        }
        .hero p {margin-bottom: 0.15rem;}
        .hero-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 0.4rem;
            align-items: center;
        }
        .eyebrow {
            display: inline-block;
            padding: 0.22rem 0.55rem;
            border-radius: 999px;
            border: 1px solid #e5e7eb;
            background: #f8fafc;
            font-size: 0.7rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #475569;
            margin-bottom: 0.35rem;
        }
        .hero h1, .hero h2, .hero h3, .hero h4, .hero h5, .hero h6 {
            margin: 0 0 0.55rem 0;
            line-height: 1.02;
            color: #0f172a;
        }
        .hero-title {
            font-size: clamp(1.28rem, 2vw, 1.7rem);
            font-weight: 650;
            letter-spacing: -0.03em;
            color: #111827;
        }
        .hero-copy {
            color: #4b5563;
            font-size: 0.9rem;
            max-width: 56ch;
            line-height: 1.4;
        }
        .section-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 1rem 1.05rem;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.03);
        }
        .big-number {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 16px;
            padding: 0.95rem 1rem;
            text-align: center;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.03);
        }
        .big-number .label {font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b;}
        .big-number .value {font-size: 1.55rem; font-weight: 700; color: #0f172a;}
        .summary-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 16px;
            padding: 0.9rem 1rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.03);
            min-height: 126px;
            border-top-width: 5px;
        }
        .summary-card-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748b;
            line-height: 1.2;
            margin-bottom: 0.45rem;
        }
        .summary-card-value {
            font-size: clamp(1.05rem, 1.55vw, 1.45rem);
            font-weight: 700;
            color: #0f172a;
            line-height: 1.15;
            word-break: break-word;
        }
        .summary-card-detail {
            margin-top: 0.45rem;
            color: #475569;
            font-size: 0.88rem;
            line-height: 1.3;
        }
        .prediction-intro {
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.95rem;
            background: linear-gradient(135deg, #f8fafc 0%, #ffffff 100%);
        }
        .prediction-intro-title {
            font-size: 1rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.2rem;
        }
        .prediction-intro-copy {
            color: #475569;
            font-size: 0.92rem;
            line-height: 1.4;
        }
        .prediction-panel {
            border: 1px solid #e5e7eb;
            border-radius: 18px;
            padding: 1rem;
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.04);
        }
        .prediction-score {
            font-size: clamp(2rem, 3vw, 2.8rem);
            font-weight: 750;
            line-height: 1;
            color: #0f172a;
            margin: 0.35rem 0 0.25rem 0;
        }
        .prediction-score-label {
            color: #64748b;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .prediction-support {
            margin-top: 0.65rem;
            color: #475569;
            font-size: 0.92rem;
            line-height: 1.4;
        }
        .current-condition {
            display: grid;
            grid-template-columns: 1.1fr 0.9fr;
            gap: 0.8rem;
            margin: 0.2rem 0 0.9rem 0;
        }
        .current-main {
            border: 1px solid #e5e7eb;
            border-left: 6px solid #111827;
            border-radius: 18px;
            padding: 1rem 1.05rem;
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        }
        .current-kicker {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #64748b;
            margin-bottom: 0.35rem;
        }
        .current-risk {
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.05;
            margin-bottom: 0.3rem;
            color: #0f172a;
        }
        .current-copy {
            color: #475569;
            font-size: 0.95rem;
            line-height: 1.35;
        }
        .current-side {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.7rem;
        }
        .current-stat {
            border: 1px solid #e5e7eb;
            border-radius: 16px;
            padding: 0.85rem 0.9rem;
            background: #ffffff;
        }
        .current-stat-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748b;
            margin-bottom: 0.25rem;
        }
        .current-stat-value {
            font-size: 1.1rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.15;
        }
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin: 0.15rem 0 0.8rem 0;
        }
        .legend-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.38rem 0.58rem;
            border-radius: 999px;
            background: #f8fafc;
            border: 1px solid #e5e7eb;
            color: #334155;
            font-size: 0.8rem;
        }
        .legend-dot {
            width: 0.7rem;
            height: 0.7rem;
            border-radius: 999px;
            display: inline-block;
        }
        .risk-pill {
            display:inline-block; padding: 0.5rem 0.75rem; border-radius: 999px; color: white; font-weight: 700;
        }
        div[data-testid="stMetric"] {border-radius: 16px; border: 1px solid #e5e7eb; background: #ffffff;}
        div[role="radiogroup"] {
            display: flex;
            gap: 0.45rem;
            align-items: center;
            margin: 0.2rem 0 0.1rem 0;
            padding-bottom: 0.1rem;
            border-bottom: 1px solid #e5e7eb;
        }
        div[role="radiogroup"] label {
            margin: 0 !important;
            background: #f8fafc !important;
            border: 1px solid #e5e7eb !important;
            border-radius: 999px !important;
            padding: 0.55rem 0.95rem !important;
            color: #475569 !important;
            box-shadow: none !important;
            min-height: auto !important;
        }
        div[role="radiogroup"] label:has(input:checked) {
            background: #ffffff !important;
            color: #111827 !important;
            border-color: #cbd5e1 !important;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06) !important;
            font-weight: 600 !important;
        }
        div[role="radiogroup"] label > div:first-child {
            display: none !important;
        }
        div[role="radiogroup"] label p {
            margin: 0 !important;
            font-size: 1rem !important;
            color: inherit !important;
        }
        [data-testid="stImage"], .js-plotly-plot, [data-testid="stDataFrame"] {
            border-radius: 20px; overflow: hidden;
        }
        @media (max-width: 900px) {
            .hero-grid {grid-template-columns: 1fr;}
            .current-condition {grid-template-columns: 1fr;}
            .current-side {grid-template-columns: 1fr 1fr;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <div class="hero-grid">
                <div>
                    <div class="eyebrow">Hazard Intelligence</div>
                    <div class="hero-title">Road Hazard Analysis from Vehicle Routes and Event Data</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4)
    metric_cols[0].markdown(
        f'<div class="big-number"><div class="label">Sensor rows</div><div class="value">{len(master):,}</div></div>',
        unsafe_allow_html=True,
    )
    metric_cols[1].markdown(
        f'<div class="big-number"><div class="label">Routes tracked</div><div class="value">{route_trace["route_name"].nunique()}</div></div>',
        unsafe_allow_html=True,
    )
    metric_cols[2].markdown(
        f'<div class="big-number"><div class="label">Hazard button events</div><div class="value">{int(master["button_press_count"].sum()):,}</div></div>',
        unsafe_allow_html=True,
    )
    metric_cols[3].markdown(
        f'<div class="big-number"><div class="label">Typical warning lead</div><div class="value">{lead_seconds:.0f}s</div></div>' if lead_seconds is not None else
        '<div class="big-number"><div class="label">Typical warning lead</div><div class="value">N/A</div></div>',
        unsafe_allow_html=True,
    )

    active_section = st.radio(
        "Section",
        ["Overview", "Prediction", "Replay", "EDA Insights"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if active_section == "Overview":
        overview_left, overview_right = st.columns([1.2, 1.0], gap="large")
        with overview_left:
            st.subheader("At a glance")
            st.plotly_chart(make_timeline_chart(master), use_container_width=True)
        with overview_right:
            st.subheader("Why hazards were flagged")
            st.plotly_chart(make_reason_chart(reasons), use_container_width=True)
            st.caption(
                "Most flagged moments cluster around surface condition changes, with some explained by vehicle movement."
            )

    elif active_section == "Prediction":
        st.markdown(
            """
            <div class="prediction-intro">
                <div class="prediction-intro-title">Live prediction sandbox</div>
                <div class="prediction-intro-copy">
                    Choose a driving scenario, adjust the road and vehicle signals, and watch the predicted next-minute hazard chance update.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        presets_col, result_col = st.columns([1.15, 0.85], gap="large")
        with presets_col:
            profile_name = st.selectbox("Scenario", list(profiles.keys()))
            profile = profiles[profile_name]
            st.caption(profile["subtitle"])

            current_features = dict(profile["features"])
            current_features["route_cluster_id"] = profile["route_cluster_id"]
            current_features["has_gps"] = 1.0
            current_features["has_route"] = 1.0
            current_features["has_g_data"] = 1.0
            current_features["has_md30"] = 1.0

            slider_cols = st.columns(2, gap="medium")
            for idx, feature in enumerate(CONTROLLED_FEATURES):
                if feature not in master.columns:
                    continue
                low, high, step = make_slider_bounds(master, feature)
                default_value = float(np.clip(current_features.get(feature, low), low, high))
                with slider_cols[idx % 2]:
                    current_features[feature] = st.slider(
                        FRIENDLY_LABELS.get(feature, feature),
                        min_value=float(low),
                        max_value=float(high),
                        value=float(default_value),
                        step=float(step),
                        help=FEATURE_HELP.get(feature),
                    )

            scenario_rows = []
            for name, preset in profiles.items():
                row = dict(model_bundle["baseline"])
                row.update(preset["features"])
                row["route_cluster_id"] = preset["route_cluster_id"]
                row["has_gps"] = 1.0
                row["has_route"] = 1.0
                row["has_g_data"] = 1.0
                row["has_md30"] = 1.0
                prob = predict_probability(pipeline, row, feature_columns, model_bundle["clip_bounds"])
                label, _ = risk_band(prob, threshold)
                scenario_rows.append({"Scenario": name, "Risk": prob, "Label": label})

            st.plotly_chart(make_scenario_chart(pd.DataFrame(scenario_rows)), use_container_width=True)

        with result_col:
            probability = predict_probability(pipeline, current_features, feature_columns, model_bundle["clip_bounds"])
            level, color = risk_band(probability, threshold)
            st.markdown(
                f"""
                <div class="prediction-panel">
                    <span class="risk-pill" style="background:{color};">{level} risk</span>
                    <div class="prediction-score">{probability:.1%}</div>
                    <div class="prediction-score-label">Predicted chance of a hazard in the next 60 seconds</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(float(min(max(probability, 0.0), 1.0)))

            compare_text = f"The current demo threshold is {threshold:.1%}."
            if event_recall is not None:
                compare_text += f" In the benchmark setup, that operating point warned on about {event_recall:.0%} of events."
            st.markdown(f'<div class="prediction-support">{compare_text}</div>', unsafe_allow_html=True)

            impacts = feature_impacts(
                pipeline,
                current_features,
                model_bundle["baseline"],
                feature_columns,
                model_bundle["clip_bounds"],
            )
            if not impacts.empty:
                stronger = impacts[impacts["impact"] > 0].head(3)
                calmer = impacts.sort_values("impact")
                calmer = calmer[calmer["impact"] < 0].head(2)

                if not stronger.empty:
                    st.markdown("**What is pushing the score up**")
                    for _, row in stronger.iterrows():
                        st.write(f"- {row['feature']}")

                if not calmer.empty:
                    st.markdown("**What is helping keep it down**")
                    for _, row in calmer.iterrows():
                        st.write(f"- {row['feature']}")

            if model_bundle["roc_auc"] is not None and model_bundle["pr_auc"] is not None:
                st.caption(
                    f"Demo model check on the held-out latest 20% of the timeline: ROC AUC {model_bundle['roc_auc']:.3f}, PR AUC {model_bundle['pr_auc']:.3f}."
                )

    elif active_section == "Replay":
        if not event_replay_points.empty:
            route_options = ["All routes"] + sorted(route_trace["route_name"].dropna().unique().tolist())
            selected_route = st.session_state.get("replay_route", "All routes")
            if selected_route not in route_options:
                selected_route = "All routes"
            replay_points_for_view = filter_replay_points(event_replay_points, selected_route)
            replay_total = len(replay_points_for_view)

            if st.session_state.get("replay_route") != selected_route:
                st.session_state.replay_route = selected_route
                st.session_state.replay_index = 0
                st.session_state.replay_playing = True

            if "replay_index" not in st.session_state:
                st.session_state.replay_index = 0
            if "replay_playing" not in st.session_state:
                st.session_state.replay_playing = True

            st.session_state.replay_index = min(max(int(st.session_state.replay_index), 0), replay_total - 1)
            current_replay_index = st.session_state.replay_index

            current_replay = build_current_replay_snapshot(replay_points_for_view.iloc[current_replay_index])
            st.markdown(
                f"""
                <div class="current-condition">
                    <div class="current-main" style="border-left-color:{current_replay['risk_color']};">
                        <div class="current-kicker">Current Replay Condition</div>
                        <div class="current-risk">{current_replay['risk_name']}</div>
                        <div class="current-copy">{current_replay['risk_description'].capitalize()}.</div>
                    </div>
                    <div class="current-side">
                        <div class="current-stat">
                            <div class="current-stat-label">Predicted risk</div>
                            <div class="current-stat-value">{current_replay['predicted_risk']}</div>
                        </div>
                        <div class="current-stat">
                            <div class="current-stat-label">Category confidence</div>
                            <div class="current-stat-value">{current_replay['confidence']}</div>
                        </div>
                        <div class="current-stat">
                            <div class="current-stat-label">Replay starts at</div>
                            <div class="current-stat-value">{current_replay['time']}</div>
                        </div>
                        <div class="current-stat">
                            <div class="current-stat-label">Route</div>
                            <div class="current-stat-value">{current_replay['route']}</div>
                        </div>
                    </div>
                </div>
                <div class="legend-row">
                    <div class="legend-chip"><span class="legend-dot" style="background:{REASON_COLORS['Surface condition']};"></span>Surface condition</div>
                    <div class="legend-chip"><span class="legend-dot" style="background:{REASON_COLORS['Vehicle movement']};"></span>Vehicle movement</div>
                    <div class="legend-chip"><span class="legend-dot" style="background:{REASON_COLORS['Weather transition']};"></span>Weather transition</div>
                    <div class="legend-chip"><span class="legend-dot" style="background:{REASON_COLORS['Mixed / unknown']};"></span>Mixed / unknown</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                make_all_events_replay_map(route_trace, replay_points_for_view, selected_route, current_replay_index),
                use_container_width=True,
            )
            control_row = st.columns([1.2, 4.8])
            with control_row[0]:
                selected_route = st.selectbox("Route view", route_options, index=route_options.index(selected_route))
            with control_row[1]:
                current_replay_index = st.slider(
                    "Replay point",
                    min_value=1,
                    max_value=replay_total,
                    value=st.session_state.replay_index + 1,
                    step=1,
                ) - 1
            st.session_state.replay_route = selected_route
            st.session_state.replay_index = current_replay_index

            controls_left, controls_mid, controls_right = st.columns([0.9, 0.9, 4.2])
            if controls_left.button("Play", use_container_width=True):
                st.session_state.replay_playing = True
            if controls_mid.button("Pause", use_container_width=True):
                st.session_state.replay_playing = False
            if st.session_state.replay_playing:
                time.sleep(1.2)
                if current_replay_index >= replay_total - 1:
                    st.session_state.replay_index = 0
                else:
                    st.session_state.replay_index = current_replay_index + 1
                st.rerun()
        else:
            st.info("No button-press events could be matched to route points for the replay.")

        if not event_replay_points.empty:
            replay_metrics = st.columns(3)
            summary_items = build_replay_summary(replay_points_for_view)
            for col, item in zip(replay_metrics, summary_items):
                col.markdown(
                    f"""
                    <div class="summary-card" style="border-top-color:{item['color']};">
                        <div class="summary-card-label">{item['label']}</div>
                        <div class="summary-card-value">{item['value']}</div>
                        <div class="summary-card-detail">{item['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            replay_insight_left, replay_insight_right = st.columns(2, gap="large")
            with replay_insight_left:
                st.plotly_chart(make_replay_risk_mix_chart(replay_points_for_view), use_container_width=True)
            with replay_insight_right:
                st.plotly_chart(make_replay_risk_timeline(replay_points_for_view), use_container_width=True)

    elif active_section == "EDA Insights":
        st.subheader("EDA insights from hazard events and route patterns")
        st.caption("This view summarizes the strongest event patterns in the collected data, including high-risk moments, route context, and confidence trends.")
        if not event_replay_points.empty:
            st.write("EDA content loaded")

            summary = build_eda_summary(event_replay_points)
            metric_cols = st.columns(3)
            for col, item in zip(metric_cols, summary):
                col.metric(item["label"], item["value"])
                col.caption(item["detail"])

            st.markdown("**EDA takeaways**")
            for item in build_eda_highlights(event_replay_points):
                st.write(f"- {item}")

            st.markdown("**Risk distribution and route concentration**")
            eda_top_left, eda_top_right = st.columns(2, gap="large")
            with eda_top_left:
                st.plotly_chart(make_event_risk_distribution_chart(event_replay_points), use_container_width=True)
            with eda_top_right:
                st.plotly_chart(make_route_event_count_chart(event_replay_points), use_container_width=True)

            st.markdown("**Confidence and hazard type patterns**")
            eda_mid_left, eda_mid_right = st.columns(2, gap="large")
            with eda_mid_left:
                st.plotly_chart(make_confidence_vs_risk_chart(event_replay_points), use_container_width=True)
            with eda_mid_right:
                st.plotly_chart(make_replay_risk_mix_chart(event_replay_points), use_container_width=True)

            st.markdown("**Detailed event tables**")
            evidence_left, evidence_right = st.columns([1.05, 0.95], gap="large")
            with evidence_left:
                st.dataframe(
                    make_top_risk_table(event_replay_points).head(12),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Predicted risk": st.column_config.ProgressColumn("Predicted risk", min_value=0.0, max_value=1.0, format="%.0f%%"),
                        "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.0f%%"),
                    },
                )
            with evidence_right:
                st.dataframe(
                    event_table.head(12),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.0f%%"),
                        "Risk signal": st.column_config.NumberColumn("Risk signal", format="%.2f"),
                    },
                )
        else:
            st.info("No replay evidence is available yet because the event-to-route match returned no rows.")
        st.caption("This remains a project demo, not a production safety system.")


if __name__ == "__main__":
    main()

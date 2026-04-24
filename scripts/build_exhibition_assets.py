from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORT_TABLES = ROOT / "reports" / "tables"
REPORT_FIGURES = ROOT / "reports" / "figures"

ROBUST_PATH = DATA_DIR / "multiwindow_robust_strategy_benchmark.csv"
EVENT_PATH = DATA_DIR / "multiwindow_event_level_benchmark.csv"
MODEL_PATH = DATA_DIR / "multiwindow_model_benchmark.csv"

RECOMMENDED_TABLE_PATH = REPORT_TABLES / "exhibition_recommended_operating_points.csv"
RANKING_TABLE_PATH = REPORT_TABLES / "exhibition_model_ranking.csv"
SUMMARY_MD_PATH = REPORT_TABLES / "exhibition_summary.md"

PR_FIG_PATH = REPORT_FIGURES / "exhibition_pr_auc_by_target.png"
TRADEOFF_FIG_PATH = REPORT_FIGURES / "exhibition_window_comparison_metrics.png"
EVENT_FIG_PATH = REPORT_FIGURES / "exhibition_window_comparison_events.png"


def target_label(target: str) -> str:
    return target.replace("is_within_", "").replace("_of_button", "").upper()


def load_joined_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    robust = pd.read_csv(ROBUST_PATH)
    event = pd.read_csv(EVENT_PATH)
    model = pd.read_csv(MODEL_PATH)
    merged = robust.merge(event, on=["target", "feature_set", "model", "strategy", "threshold"], how="left")
    return merged, model


def choose_recommended_points(merged: pd.DataFrame) -> pd.DataFrame:
    candidates = merged[
        (merged["model"] != "dummy_prior")
        & (merged["test_alert_rate"] <= 0.05)
        & (merged["false_alerts_per_hour"] <= 150)
    ].copy()

    candidates["selection_score"] = (
        candidates["test_f1"]
        + 0.35 * candidates["event_recall"]
        + 0.10 * candidates["test_precision"]
        - 0.0005 * candidates["false_alerts_per_hour"]
    )

    recommended = (
        candidates.sort_values(
            ["target", "selection_score", "test_f1", "event_recall", "test_precision"],
            ascending=[True, False, False, False, False],
        )
        .groupby("target", as_index=False)
        .head(1)
        .copy()
    )
    recommended["target_window"] = recommended["target"].map(target_label)
    recommended["recommended_for_demo"] = "Yes"
    return recommended


def build_ranking_table(model_df: pd.DataFrame) -> pd.DataFrame:
    ranking = (
        model_df.sort_values(["target", "test_pr_auc", "test_roc_auc"], ascending=[True, False, False])
        .groupby("target", as_index=False)
        .head(5)
        .copy()
    )
    ranking["target_window"] = ranking["target"].map(target_label)
    return ranking


def write_summary_markdown(recommended: pd.DataFrame) -> None:
    lines = [
        "# Exhibition Summary",
        "",
        "## Recommended operating points",
        "",
    ]
    for _, row in recommended.sort_values("target").iterrows():
        lines.extend(
            [
                f"### {row['target_window']}",
                f"- Model: `{row['model']}`",
                f"- Feature set: `{row['feature_set']}`",
                f"- Strategy: `{row['strategy']}`",
                f"- Threshold: `{row['threshold']:.4f}`",
                f"- Test precision: `{row['test_precision']:.3f}`",
                f"- Test recall: `{row['test_recall']:.3f}`",
                f"- Test F1: `{row['test_f1']:.3f}`",
                f"- Event recall: `{row['event_recall']:.3f}`",
                f"- Mean lead time (s): `{row['mean_lead_seconds']:.1f}`",
                f"- False alerts per hour: `{row['false_alerts_per_hour']:.1f}`",
                "",
            ]
        )
    SUMMARY_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def make_pr_auc_plot(ranking: pd.DataFrame) -> None:
    plot_df = ranking.copy()
    plt.figure(figsize=(10, 5.5))
    sns.barplot(
        data=plot_df,
        x="target_window",
        y="test_pr_auc",
        hue="model",
        palette="Set2",
    )
    plt.title("Top Model Ranking Quality by Prediction Window")
    plt.xlabel("Prediction Window")
    plt.ylabel("Test PR-AUC")
    plt.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(PR_FIG_PATH, dpi=180)
    plt.close()


def make_tradeoff_plot(recommended: pd.DataFrame) -> None:
    plot_df = recommended.copy()
    metric_df = plot_df.melt(
        id_vars=["target_window"],
        value_vars=["test_precision", "test_recall", "test_f1"],
        var_name="metric",
        value_name="value",
    )
    metric_df["metric"] = metric_df["metric"].map(
        {
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_f1": "F1",
        }
    )

    plt.figure(figsize=(8.8, 5.2))
    sns.barplot(
        data=metric_df,
        x="metric",
        y="value",
        hue="target_window",
        palette=["#ef4444", "#2563eb"],
    )
    plt.title("30s vs 60s Model Quality")
    plt.xlabel("")
    plt.ylabel("Score")
    plt.ylim(0, max(0.25, metric_df["value"].max() * 1.25))
    plt.legend(title="Window")
    plt.tight_layout()
    plt.savefig(TRADEOFF_FIG_PATH, dpi=180)
    plt.close()


def make_event_plot(merged: pd.DataFrame, recommended: pd.DataFrame) -> None:
    plot_df = recommended.copy()
    metric_df = plot_df.melt(
        id_vars=["target_window"],
        value_vars=["event_recall", "mean_lead_seconds", "false_alerts_per_hour"],
        var_name="metric",
        value_name="value",
    )
    metric_df["metric"] = metric_df["metric"].map(
        {
            "event_recall": "Event recall",
            "mean_lead_seconds": "Mean lead time (s)",
            "false_alerts_per_hour": "False alerts / hour",
        }
    )

    plt.figure(figsize=(9.2, 5.4))
    sns.barplot(
        data=metric_df,
        x="metric",
        y="value",
        hue="target_window",
        palette=["#ef4444", "#2563eb"],
    )
    plt.title("30s vs 60s Warning Behavior")
    plt.xlabel("")
    plt.ylabel("Value")
    plt.legend(title="Window")
    plt.tight_layout()
    plt.savefig(EVENT_FIG_PATH, dpi=180)
    plt.close()


def main() -> None:
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)

    merged, model_df = load_joined_frames()
    recommended = choose_recommended_points(merged)
    ranking = build_ranking_table(model_df)

    recommended.to_csv(RECOMMENDED_TABLE_PATH, index=False)
    ranking.to_csv(RANKING_TABLE_PATH, index=False)
    write_summary_markdown(recommended)
    make_pr_auc_plot(ranking)
    make_tradeoff_plot(recommended)
    make_event_plot(merged, recommended)

    print(f"Wrote {RECOMMENDED_TABLE_PATH}")
    print(f"Wrote {RANKING_TABLE_PATH}")
    print(f"Wrote {SUMMARY_MD_PATH}")
    print(f"Wrote {PR_FIG_PATH}")
    print(f"Wrote {TRADEOFF_FIG_PATH}")
    print(f"Wrote {EVENT_FIG_PATH}")


if __name__ == "__main__":
    main()

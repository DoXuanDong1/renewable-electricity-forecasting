"""Generate publication-style visualizations from experiment outputs."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"Persistence": "#9CA3AF", "Historical trend": "#8EA5B5", "Ridge": "#247C88", "Gradient boosting": "#D38C39"}


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#D5DEDF", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelsize=10, colors="#263B44")


def make_figures(out: Path) -> None:
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    df = pd.read_csv(out / "metrics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey="row", layout="constrained")
    fig.patch.set_facecolor("#F7F9F8")
    names = list(COLORS)
    short = ["Persist.", "Trend", "Ridge", "Boosting"]
    for col, h in enumerate([1, 3]):
        for row, metric in enumerate(["rmsle", "mae_twh"]):
            ax = axes[row, col]
            ax.set_facecolor("#F7F9F8")
            style(ax)
            for i, name in enumerate(names):
                m = df.query("horizon == @h and model == @name").set_index("publication_lag")
                for lag, pos in [(0, i - 0.18), (1, i + 0.18)]:
                    ax.bar(pos, m.loc[lag, metric], width=0.32, color=COLORS[name], alpha=1 if lag == 0 else 0.45)
            ax.set_xticks(range(4), short)
            ax.set_ylabel("RMSLE (log units)" if metric == "rmsle" else "MAE (TWh)", fontsize=10)
            ax.set_title(f"{h}-year horizon" if row == 0 else "", loc="left", fontsize=13, fontweight="bold", color="#193842")
            ax.set_ylim(0, df[metric].max() * 1.13)
    fig.suptitle("Forecast error by model and information delay", fontsize=19, weight="bold", color="#193842")
    fig.supxlabel("Solid = origin-year inputs  •  Faded = one-year-delayed inputs  •  Lower is better", fontsize=10)
    fig.savefig(figs / "model_comparison.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    case = pd.read_csv(out / "vietnam_case.csv").query("publication_lag == 0")
    if case.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, layout="constrained")
    fig.patch.set_facecolor("#F7F9F8")
    for h, ax in zip([1, 3], axes):
        ax.set_facecolor("#F7F9F8")
        style(ax)
        pool = case.query("horizon == @h")
        actual = pool.drop_duplicates("target_year").sort_values("target_year")
        ax.plot(actual.target_year, actual.actual_twh, color="#193842", marker="o", lw=2.7, label="Observed")
        for name in ["Persistence", "Historical trend", "Ridge", "Gradient boosting"]:
            m = pool.query("model == @name").sort_values("target_year")
            ax.plot(m.target_year, m.prediction_twh, color=COLORS[name], marker=".", linestyle="--", lw=1.8, label=name)
        ax.set_title(f"{h}-year horizon", loc="left", weight="bold", color="#193842")
        ax.set_xticks(sorted(actual.target_year.unique()))
        ax.set_xlabel("Target year")
        ax.set_ylim(0, max(case.actual_twh.max(), case.prediction_twh.max()) * 1.12)
    axes[0].set_ylabel("Renewable generation (TWh)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Vietnam | Held-out retrospective forecasts", fontsize=18, weight="bold", color="#193842")
    fig.savefig(figs / "vietnam_case.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

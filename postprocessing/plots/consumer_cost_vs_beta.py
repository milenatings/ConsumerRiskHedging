"""Scatter: total consumer cost per scenario vs risk aversion beta."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from postprocessing.plots.style import apply_style, setup_color, setup_label, setup_marker
from postprocessing.plots.welfare_vs_beta import _beta_axis_order


def plot_consumer_cost_vs_beta(
    df: pd.DataFrame,
    out_path: Path,
    *,
    beta_col: str = "beta",
    cost_col: str = "total_consumer_cost_meur",
    scenario_col: str = "scenario",
    setup_key_col: str = "setup",
    setup_label_col: str = "setup_label",
    beta_order: tuple[float, ...] | None = None,
    jitter: float = 0.06,
    title: str | None = None,
) -> Path:
    """
    One point per (beta, scenario): total consumer cost in million €.

    X-axis: β from 1.0 (left) to 0.2 (right), with slight horizontal jitter per scenario.
    """
    apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        raise ValueError("No consumer cost data to plot.")

    order = _beta_axis_order(df, beta_col, beta_order)
    pos_map = {b: i for i, b in enumerate(order)}
    scenarios = sorted(df[scenario_col].unique())

    plot_df = df.copy()
    plot_df[beta_col] = plot_df[beta_col].astype(float)
    plot_df["_x"] = plot_df[beta_col].map(pos_map)
    n_scen = max(len(scenarios), 1)
    jitter_map = {
        s: (i - (n_scen - 1) / 2) * jitter for i, s in enumerate(scenarios)
    }
    plot_df["_x"] = plot_df["_x"] + plot_df[scenario_col].map(jitter_map)

    fig, ax = plt.subplots(figsize=(10, 6))
    group_col = setup_key_col if setup_key_col in plot_df.columns else setup_label_col
    for setup_val, sub_setup in plot_df.groupby(group_col, sort=False):
        setup_key = str(setup_val)
        setup_name = setup_label(
            setup_key,
            fallback=str(sub_setup[setup_label_col].iloc[0])
            if setup_label_col in sub_setup.columns
            else setup_key,
        )
        ax.scatter(
            sub_setup["_x"],
            sub_setup[cost_col],
            s=55,
            alpha=0.85,
            color=setup_color(setup_key),
            marker=setup_marker(setup_key),
            label=setup_name,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )

    ax.set_xlabel(r"Risk aversion $\beta$")
    ax.set_ylabel("Total consumer cost (million €)")
    if title:
        ax.set_title(title)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{b:g}" for b in order])
    ax.set_xlim(-0.35, len(order) - 1 + 0.35)
    ax.legend(
        title="Setup",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
        ncol=1,
    )
    ax.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_consumer_cost_vs_beta_per_consumer(
    df: pd.DataFrame,
    plots_dir: Path,
    *,
    consumer_col: str = "consumer",
    beta_order: tuple[float, ...] | None = None,
    jitter: float = 0.06,
) -> list[Path]:
    """Write one scatter plot per consumer under plots_dir."""
    if df.empty or consumer_col not in df.columns:
        raise ValueError("Per-consumer plot requires a non-empty dataframe with a consumer column.")

    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for consumer in sorted(df[consumer_col].unique()):
        sub = df[df[consumer_col] == consumer]
        out_path = plots_dir / f"consumer_cost_vs_beta_{consumer}.png"
        plot_consumer_cost_vs_beta(
            sub,
            out_path,
            beta_order=beta_order,
            jitter=jitter,
            title=f"Consumer {consumer}",
        )
        paths.append(out_path)
    return paths

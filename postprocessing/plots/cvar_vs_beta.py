"""CVaR plots vs risk aversion beta: tail-loss scatter and aggregate line plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from postprocessing.plots.style import apply_style, setup_color, setup_label, setup_marker
from postprocessing.plots.welfare_vs_beta import _beta_axis_order


def _line_plot_vs_beta(
    df: pd.DataFrame,
    out_path: Path,
    *,
    y_cols: list[tuple[str, str]],
    ylabel: str,
    beta_col: str = "beta",
    setup_col: str = "setup_label",
    setup_key_col: str = "setup",
    beta_order: tuple[float, ...] | None = None,
    linestyles: list[str] | None = None,
) -> Path:
    """Shared line plot: β on x-axis (1.0 left), one or more series per setup."""
    apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        raise ValueError("No CVaR summary data to plot.")

    order = _beta_axis_order(df, beta_col, beta_order)
    pos = {b: i for i, b in enumerate(order)}

    plot_df = df.copy()
    plot_df[beta_col] = plot_df[beta_col].astype(float)
    plot_df["_x"] = plot_df[beta_col].map(pos)

    if linestyles is None:
        linestyles = ["-", "--", ":", "-."]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    group_col = setup_key_col if setup_key_col in plot_df.columns else setup_col
    setups = list(plot_df[group_col].unique())
    multi_setup = len(setups) > 1

    for setup_i, setup_val in enumerate(setups):
        grp = plot_df[plot_df[group_col] == setup_val].sort_values("_x")
        setup_key = str(setup_val)
        setup_name = setup_label(
            setup_key,
            fallback=str(grp[setup_col].iloc[0]) if setup_col in grp.columns else setup_key,
        )
        color = setup_color(setup_key)
        marker = setup_marker(setup_key)
        for series_i, (col, series_label) in enumerate(y_cols):
            ls = linestyles[series_i % len(linestyles)]
            legend_label = (
                f"{setup_name} — {series_label}" if multi_setup else series_label
            )
            ax.plot(
                grp["_x"],
                grp[col],
                marker=marker,
                linewidth=2.2,
                markersize=8,
                linestyle=ls,
                color=color,
                label=legend_label,
            )

    ax.set_xlabel(r"Risk aversion $\beta$")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{b:g}" for b in order])
    ax.set_xlim(-0.15, len(order) - 1 + 0.15)
    ax.legend(title="")
    ax.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cvar_aggregate_vs_beta(
    df: pd.DataFrame,
    out_path: Path,
    *,
    cvar_col: str = "cvar_aggregate_meur",
    beta_col: str = "beta",
    beta_order: tuple[float, ...] | None = None,
) -> Path:
    """One point per β: aggregate system-welfare CVaR (million €)."""
    return _line_plot_vs_beta(
        df,
        out_path,
        y_cols=[(cvar_col, "CVaR")],
        ylabel="System welfare CVaR (million €)",
        beta_col=beta_col,
        beta_order=beta_order,
    )


def plot_cvar_and_expected_welfare_vs_beta(
    df: pd.DataFrame,
    out_path: Path,
    *,
    cvar_col: str = "cvar_aggregate_meur",
    expected_col: str = "expected_welfare_meur",
    beta_col: str = "beta",
    beta_order: tuple[float, ...] | None = None,
) -> Path:
    """CVaR and probability-weighted expected welfare vs β on the same axes."""
    return _line_plot_vs_beta(
        df,
        out_path,
        y_cols=[
            (cvar_col, "CVaR"),
            (expected_col, "Expected welfare"),
        ],
        ylabel="Welfare (million €)",
        beta_col=beta_col,
        beta_order=beta_order,
        linestyles=["-", "--"],
    )


def plot_cvar_vs_beta(
    df: pd.DataFrame,
    out_path: Path,
    *,
    beta_col: str = "beta",
    cvar_col: str = "cvar_tail_loss_meur",
    scenario_col: str = "scenario",
    setup_key_col: str = "setup",
    setup_label_col: str = "setup_label",
    beta_order: tuple[float, ...] | None = None,
    jitter: float = 0.06,
) -> Path:
    """
    One point per (beta, scenario): tail shortfall u[jy] from the planner CVaR
    constraint (million €).
    """
    apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        raise ValueError("No CVaR data to plot.")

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
            sub_setup[cvar_col],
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
    ax.set_ylabel("Per-scenario CVaR tail loss u (million €)")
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

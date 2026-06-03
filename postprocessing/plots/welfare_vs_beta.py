"""Line plot: expected system welfare vs risk aversion beta."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from postprocessing.plots.style import apply_style, setup_color, setup_label, setup_marker

# Left → right on the x-axis (β = 1.0 first).
DEFAULT_BETA_ORDER: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4, 0.2)


def _beta_axis_order(
    df: pd.DataFrame,
    beta_col: str,
    beta_order: tuple[float, ...] | None,
) -> list[float]:
    """β values present in df, ordered 1.0 → 0.2."""
    present = set(float(b) for b in df[beta_col].unique())
    if beta_order is not None:
        order = [float(b) for b in beta_order if float(b) in present]
    else:
        order = [float(b) for b in DEFAULT_BETA_ORDER if float(b) in present]
    if not order:
        order = sorted(present, reverse=True)
    return order


def plot_system_welfare_vs_beta(
    df: pd.DataFrame,
    out_path: Path,
    *,
    welfare_col: str = "total_system_welfare_meur",
    beta_col: str = "beta",
    setup_col: str = "setup_label",
    setup_key_col: str = "setup",
    beta_order: tuple[float, ...] | None = None,
) -> Path:
    """
    Parameters
    ----------
    df : one row per (setup, beta).
    beta_order : x-axis order, left to right; default 1.0, 0.8, …, 0.2.
    """
    apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    order = _beta_axis_order(df, beta_col, beta_order)
    pos = {b: i for i, b in enumerate(order)}

    plot_df = df.copy()
    plot_df[beta_col] = plot_df[beta_col].astype(float)
    plot_df["_x"] = plot_df[beta_col].map(pos)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    group_col = setup_key_col if setup_key_col in plot_df.columns else setup_col
    for group_value, grp in plot_df.groupby(group_col, sort=False):
        grp = grp.sort_values("_x")
        if group_col == setup_key_col:
            key = str(group_value)
            label = setup_label(key, fallback=str(grp[setup_col].iloc[0]) if setup_col in grp.columns else key)
            color = setup_color(key)
            marker = setup_marker(key)
        else:
            key = str(group_value)
            label = str(group_value)
            color = setup_color(key)
            marker = setup_marker(key)
        ax.plot(
            grp["_x"],
            grp[welfare_col],
            marker=marker,
            linewidth=2.2,
            markersize=8,
            color=color,
            label=label,
        )

    ax.set_xlabel(r"Risk aversion $\beta$")
    ax.set_ylabel("Expected system welfare (million €)")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{b:g}" for b in order])
    ax.set_xlim(-0.15, len(order) - 1 + 0.15)
    ax.legend(title="")
    ax.grid(True, axis="y", alpha=0.35)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path

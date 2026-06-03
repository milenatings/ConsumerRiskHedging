"""Stacked bar chart: generator installed capacity (MW) vs beta."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from postprocessing.capacity_data import (
    GENERATOR_COLORS,
    GENERATOR_DISPLAY_NAMES,
    GENERATOR_TYPES,
)
from postprocessing.plots.style import apply_style, setup_hatch, setup_label
from postprocessing.plots.welfare_vs_beta import _beta_axis_order


def plot_stacked_generator_capacity(
    df_long: pd.DataFrame,
    out_path: Path,
    *,
    beta_col: str = "beta",
    setup_col: str = "setup_label",
    setup_key_col: str = "setup",
    capacity_col: str = "installed_capacity_mw",
    generator_col: str = "generator",
    beta_order: tuple[float, ...] | None = None,
) -> Path:
    """
    Stacked bars of installed capacity (MW) per generator type.

    One stacked bar per beta value; β = 1.0 on the left, 0.2 on the right.
    If multiple setups are present, bars are grouped side-by-side per beta.
    """
    apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if df_long.empty:
        raise ValueError("No generator capacity data to plot.")

    order = _beta_axis_order(df_long, beta_col, beta_order)
    group_col = setup_key_col if setup_key_col in df_long.columns else setup_col
    setups = list(df_long[group_col].unique())
    n_beta = len(order)
    n_setup = len(setups)
    bar_width = 0.75 / max(n_setup, 1)
    x_base = np.arange(n_beta)

    fig, ax = plt.subplots(figsize=(max(9, n_beta * 1.6), 6))

    setup_handles: list[Patch] = []
    for si, setup_val in enumerate(setups):
        sub = df_long[df_long[group_col] == setup_val]
        setup_key = str(setup_val)
        setup_name = setup_label(
            setup_key,
            fallback=str(sub[setup_col].iloc[0]) if setup_col in sub.columns else setup_key,
        )
        x_offset = (si - (n_setup - 1) / 2) * bar_width
        x = x_base + x_offset
        bottom = np.zeros(n_beta)
        hatch = setup_hatch(setup_key)

        for gen in GENERATOR_TYPES:
            heights = []
            for beta in order:
                row = sub[(sub[beta_col].astype(float) == float(beta)) & (sub[generator_col] == gen)]
                heights.append(
                    float(row[capacity_col].iloc[0]) if len(row) else 0.0
                )
            heights = np.array(heights)
            ax.bar(
                x,
                heights,
                bar_width,
                bottom=bottom,
                label=GENERATOR_DISPLAY_NAMES[gen] if si == 0 else None,
                color=GENERATOR_COLORS[gen],
                edgecolor="white",
                linewidth=0.4,
                hatch=hatch,
            )
            bottom += heights

        if n_setup > 1:
            setup_handles.append(
                Patch(
                    facecolor="#E6E6E6",
                    edgecolor="#666666",
                    hatch=hatch,
                    label=setup_name,
                )
            )

    ax.set_xlabel(r"Risk aversion $\beta$")
    ax.set_ylabel("Installed capacity (MW)")
    ax.set_xticks(x_base)
    ax.set_xticklabels([f"{b:g}" for b in order])
    ax.set_xlim(-0.5, n_beta - 0.5)
    gen_handles = [
        Patch(
            facecolor=GENERATOR_COLORS[g],
            edgecolor="white",
            label=GENERATOR_DISPLAY_NAMES[g],
        )
        for g in GENERATOR_TYPES
    ]
    handles = gen_handles + setup_handles if n_setup > 1 else gen_handles
    ax.legend(handles=handles, title="", loc="upper right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.35)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path

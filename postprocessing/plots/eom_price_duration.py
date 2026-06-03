"""Price duration curves: EOM prices sorted high → low, one line per scenario."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from postprocessing.plots.style import (
    apply_style,
    setup_color,
    setup_label,
    setup_marker,
)


def _beta_tag(beta: float) -> str:
    return f"beta{str(beta).replace('.', '_')}"


def plot_eom_price_duration_for_beta(
    df: pd.DataFrame,
    beta: float,
    out_path: Path,
    *,
    setup_label: str | None = None,
    price_col: str = "price_eur_per_mwh",
    rank_col: str = "hour_rank",
    scenario_col: str = "scenario",
    scenario_name_col: str = "scenario_name",
) -> Path:
    """One figure: duration curves for all scenarios at a single β."""
    apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sub = df[df["beta"].astype(float) == float(beta)].copy()
    if sub.empty:
        raise ValueError(f"No price duration data for beta={beta}")

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.tab10
    scenarios = sorted(sub[scenario_col].unique())

    for i, scen in enumerate(scenarios):
        line = sub[sub[scenario_col] == scen].sort_values(rank_col)
        label = str(line[scenario_name_col].iloc[0]) if scenario_name_col in line.columns else str(scen)
        ax.plot(
            line[rank_col],
            line[price_col],
            linewidth=1.6,
            alpha=0.9,
            color=cmap(i % 10),
            label=label,
        )

    title = rf"EOM price duration curve ($\beta$ = {beta:g})"
    if setup_label:
        title = f"{setup_label} — {title}"
    ax.set_title(title)
    ax.set_xlabel("Hours (sorted by price, highest left)")
    ax.set_ylabel("EOM price (€/MWh)")
    ax.set_xlim(left=1)
    ax.legend(
        title="Scenario",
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


def plot_eom_price_duration_combined_for_beta(
    df: pd.DataFrame,
    beta: float,
    out_path: Path,
    *,
    price_col: str = "price_eur_per_mwh",
    rank_col: str = "hour_rank",
    scenario_col: str = "scenario",
    scenario_name_col: str = "scenario_name",
    setup_key_col: str = "setup",
    setup_label_col: str = "setup_label",
) -> Path:
    """One figure per β: overlay SP and EOM duration curves (one line per scenario × setup)."""
    apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sub = df[df["beta"].astype(float) == float(beta)].copy()
    if sub.empty:
        raise ValueError(f"No price duration data for beta={beta}")

    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.cm.tab10
    scenarios = sorted(sub[scenario_col].unique())
    setups = list(sub[setup_key_col].unique()) if setup_key_col in sub.columns else [None]

    for i, scen in enumerate(scenarios):
        scen_color = cmap(i % 10)
        for setup_key in setups:
            mask = sub[scenario_col] == scen
            if setup_key is not None:
                mask &= sub[setup_key_col] == setup_key
            line = sub[mask].sort_values(rank_col)
            if line.empty:
                continue
            setup_key_str = str(setup_key) if setup_key is not None else ""
            setup_name = setup_label(
                setup_key_str,
                fallback=str(line[setup_label_col].iloc[0])
                if setup_label_col in line.columns
                else setup_key_str,
            )
            scen_name = (
                str(line[scenario_name_col].iloc[0])
                if scenario_name_col in line.columns
                else str(scen)
            )
            ax.plot(
                line[rank_col],
                line[price_col],
                linewidth=1.6,
                alpha=0.9,
                color=setup_color(setup_key_str) if setup_key is not None else scen_color,
                linestyle="-" if setup_key_str == "social_planner" else "--",
                marker=setup_marker(setup_key_str) if setup_key is not None else None,
                markevery=max(len(line) // 12, 1),
                markersize=5,
                label=f"{scen_name} — {setup_name}",
            )

    ax.set_title(rf"EOM price duration ($\beta$ = {beta:g})")
    ax.set_xlabel("Hours (sorted by price, highest left)")
    ax.set_ylabel("EOM price (€/MWh)")
    ax.set_xlim(left=1)
    ax.legend(
        title="Scenario — setup",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=7,
        ncol=1,
    )
    ax.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_all_eom_price_duration_by_beta(
    df: pd.DataFrame,
    plots_dir: Path,
    *,
    beta_values: tuple[float, ...],
    setup_col: str = "setup_label",
) -> list[Path]:
    """
    Write one PNG per β under plots_dir, each with one line per scenario.

    If multiple market setups are present, filenames include the setup key.
    """
    if df.empty:
        raise ValueError("No price duration data to plot.")

    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    multi_setup = "setup" in df.columns and df["setup"].nunique() > 1
    group_cols = ["setup", setup_col] if "setup" in df.columns else [setup_col]

    for beta in beta_values:
        beta_f = float(beta)
        if not (df["beta"].astype(float) == beta_f).any():
            continue

        for group_keys, grp in df.groupby(group_cols, sort=False):
            if not isinstance(group_keys, tuple):
                group_keys = (group_keys,)
            setup_key = grp["setup"].iloc[0] if "setup" in grp.columns else "setup"
            setup_name = (
                setup_label(str(setup_key), fallback=str(group_keys[-1]))
                if setup_col in df.columns
                else None
            )
            if not (grp["beta"].astype(float) == beta_f).any():
                continue
            fname = f"eom_price_duration_{_beta_tag(beta_f)}"
            if multi_setup:
                fname += f"_{setup_key}"
            out_path = plots_dir / f"{fname}.png"
            plot_eom_price_duration_for_beta(
                grp,
                beta_f,
                out_path,
                setup_label=setup_name,
            )
            paths.append(out_path)

        if multi_setup:
            combined_path = plots_dir / f"eom_price_duration_{_beta_tag(beta_f)}_combined.png"
            plot_eom_price_duration_combined_for_beta(df, beta_f, combined_path)
            paths.append(combined_path)

    return paths

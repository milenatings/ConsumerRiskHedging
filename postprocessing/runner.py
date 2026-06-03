"""Orchestrate post-processing: tables in output_dir, plots in output_dir/plots."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from postprocessing.config import PostprocessConfig, default_config
from postprocessing.capacity_data import build_generator_capacity_long, build_generator_capacity_wide
from postprocessing.consumer_cost_data import (
    build_all_consumer_costs,
    build_all_consumer_costs_per_consumer,
)
from postprocessing.cvar_data import build_all_cvar_by_scenario, summarize_cvar_by_beta
from postprocessing.eom_price_data import build_all_price_duration_long
from postprocessing.io_utils import read_csv, read_yaml, write_csv
from postprocessing.plots.consumer_cost_vs_beta import (
    plot_consumer_cost_vs_beta,
    plot_consumer_cost_vs_beta_per_consumer,
)
from postprocessing.plots.cvar_vs_beta import (
    plot_cvar_aggregate_vs_beta,
    plot_cvar_and_expected_welfare_vs_beta,
    plot_cvar_vs_beta,
)
from postprocessing.plots.eom_price_duration import plot_all_eom_price_duration_by_beta
from postprocessing.plots.stacked_generator_capacity import plot_stacked_generator_capacity
from postprocessing.plots.welfare_vs_beta import plot_system_welfare_vs_beta
from postprocessing.setups.base import MarketSetupRegistry
from postprocessing.setups.social_planner import register_default_setups
from postprocessing.weights import fuel_labels_from_folders, load_repr_day_weights

logger = logging.getLogger(__name__)


def _pad_setup_beta_rows(
    df: pd.DataFrame,
    *,
    setups: list,
    beta_values: tuple[float, ...],
    key_cols: list[str],
    zero_cols: list[str],
) -> pd.DataFrame:
    """Ensure one row per (setup, beta, ...keys), filling missing rows with zeros."""
    if df.empty:
        return df
    out = df.copy()
    for setup in setups:
        sub = out[out["setup"] == setup.key]
        unique_keys = (
            sub[key_cols].drop_duplicates().to_dict("records")
            if key_cols
            else [{}]
        )
        if not unique_keys:
            continue
        for beta in beta_values:
            for key_vals in unique_keys:
                mask = (out["setup"] == setup.key) & (out["beta"].astype(float) == float(beta))
                for k, v in key_vals.items():
                    mask &= out[k] == v
                if mask.any():
                    continue
                row = {
                    "setup": setup.key,
                    "setup_label": setup.label,
                    "beta": float(beta),
                    **key_vals,
                }
                row.update({c: 0.0 for c in zero_cols})
                out = pd.concat([out, pd.DataFrame([row])], ignore_index=True)
    return out


def _resolve_home_dir() -> Path:
    import os

    env = os.environ.get("COPY_ADMM_HOME", "").strip()
    if env and Path(env).is_dir():
        return Path(env).resolve()
    script = Path(__file__).resolve().parent.parent
    if (script / "Results").is_dir():
        return script
    cwd = Path.cwd()
    if (cwd / "Results").is_dir():
        return cwd
    return script


def build_welfare_accounting_table(cfg: PostprocessConfig) -> pd.DataFrame:
    yaml_data = read_yaml(cfg.config_path)
    fuel_df = read_csv(cfg.fuel_prices_path, sep=";")
    weights, folders = load_repr_day_weights(cfg.clustered_days_dir)
    fuel_labels = fuel_labels_from_folders(folders)

    rows: list[dict] = []
    for setup in MarketSetupRegistry.all_enabled():
        for beta in cfg.beta_values:
            try:
                row = setup.compute_accounting_row(
                    cfg,
                    beta,
                    weights=weights,
                    fuel_labels=fuel_labels,
                    yaml_data=yaml_data,
                    fuel_df=fuel_df,
                )
                rows.append(row)
            except Exception:
                logger.warning("Accounting fallback to zeros for %s beta=%s", setup.key, beta)
                rows.append(
                    {
                        "setup": setup.key,
                        "setup_label": setup.label,
                        "beta": float(beta),
                        "total_system_welfare_meur": 0.0,
                        "total_consumer_utility_meur": 0.0,
                        "total_variable_cost_meur": 0.0,
                        "total_pv_investment_meur": 0.0,
                        "total_storage_investment_meur": 0.0,
                        "total_inverter_pv_investment_meur": 0.0,
                        "total_inverter_storage_investment_meur": 0.0,
                        "total_generator_investment_meur": 0.0,
                        "recomposed_welfare_meur": 0.0,
                        "welfare_balance_gap_meur": 0.0,
                    }
                )

    if not rows:
        raise RuntimeError("No accounting rows produced; check Results paths and beta sweep.")

    df = pd.DataFrame(rows)
    col_order = [
        "setup",
        "setup_label",
        "beta",
        "total_system_welfare_meur",
        "total_consumer_utility_meur",
        "total_variable_cost_meur",
        "total_pv_investment_meur",
        "total_storage_investment_meur",
        "total_inverter_pv_investment_meur",
        "total_inverter_storage_investment_meur",
        "total_generator_investment_meur",
        "recomposed_welfare_meur",
        "welfare_balance_gap_meur",
    ]
    return df[[c for c in col_order if c in df.columns]]


def run_all(cfg: PostprocessConfig | None = None) -> None:
    if cfg is None:
        cfg = default_config(_resolve_home_dir())

    register_default_setups()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = cfg.output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Post-processing → %s", cfg.output_dir)

    accounting_df = build_welfare_accounting_table(cfg)
    accounting_path = cfg.output_dir / "welfare_accounting_by_beta.csv"
    write_csv(accounting_df, accounting_path)
    logger.info("Wrote %s", accounting_path)

    plot_path = plots_dir / "system_welfare_vs_beta.png"
    plot_system_welfare_vs_beta(accounting_df, plot_path, beta_order=cfg.beta_values)
    logger.info("Wrote %s", plot_path)

    # Slim summary for quick plotting (one row per setup × beta).
    summary = accounting_df[
        ["setup_label", "beta", "total_system_welfare_meur"]
    ].copy()
    write_csv(summary, cfg.output_dir / "system_welfare_vs_beta_summary.csv")

    cap_wide = build_generator_capacity_wide(cfg)
    if cap_wide.empty:
        logger.warning("No generator capacity CSVs found; skipping capacity table and plot.")
    else:
        write_csv(cap_wide, cfg.output_dir / "generator_installed_capacity_by_beta.csv")
        logger.info("Wrote %s", cfg.output_dir / "generator_installed_capacity_by_beta.csv")

        cap_long_parts = []
        for setup in MarketSetupRegistry.all_enabled():
            part = build_generator_capacity_long(cfg, setup)
            if not part.empty:
                cap_long_parts.append(part)
        if cap_long_parts:
            cap_long = pd.concat(cap_long_parts, ignore_index=True)
            cap_long = _pad_setup_beta_rows(
                cap_long,
                setups=MarketSetupRegistry.all_enabled(),
                beta_values=cfg.beta_values,
                key_cols=["generator", "generator_label"],
                zero_cols=["installed_capacity_mw"],
            )
            write_csv(cap_long, cfg.output_dir / "generator_installed_capacity_by_beta_long.csv")
            cap_plot = plots_dir / "stacked_generator_capacity_vs_beta.png"
            plot_stacked_generator_capacity(
                cap_long, cap_plot, beta_order=cfg.beta_values
            )
            logger.info("Wrote %s", cap_plot)

    yaml_data = read_yaml(cfg.config_path)
    weights, scenario_folders = load_repr_day_weights(cfg.clustered_days_dir)
    consumer_cost_df = build_all_consumer_costs(
        cfg, yaml_data, weights, scenario_folders
    )
    if consumer_cost_df.empty:
        logger.warning("No consumer cost data; skipping consumer cost CSV and plot.")
    else:
        consumer_cost_df = _pad_setup_beta_rows(
            consumer_cost_df,
            setups=MarketSetupRegistry.all_enabled(),
            beta_values=cfg.beta_values,
            key_cols=["scenario", "scenario_name"],
            zero_cols=[
                "eom_payment_meur",
                "pv_investment_meur",
                "storage_investment_meur",
                "inverter_pv_investment_meur",
                "inverter_storage_investment_meur",
                "cfd_net_payment_meur",
                "ao_premium_meur",
                "ao_payout_meur",
                "total_consumer_cost_meur",
            ],
        )
        write_csv(consumer_cost_df, cfg.output_dir / "consumer_cost_by_beta_scenario.csv")
        cost_plot = plots_dir / "consumer_cost_vs_beta.png"
        plot_consumer_cost_vs_beta(
            consumer_cost_df, cost_plot, beta_order=cfg.beta_values
        )
        logger.info("Wrote %s", cost_plot)

        per_consumer_df = build_all_consumer_costs_per_consumer(
            cfg, yaml_data, weights, scenario_folders
        )
        if not per_consumer_df.empty:
            per_consumer_df = _pad_setup_beta_rows(
                per_consumer_df,
                setups=MarketSetupRegistry.all_enabled(),
                beta_values=cfg.beta_values,
                key_cols=["consumer", "scenario", "scenario_name"],
                zero_cols=[
                    "eom_payment_meur",
                    "pv_investment_meur",
                    "storage_investment_meur",
                    "inverter_pv_investment_meur",
                    "inverter_storage_investment_meur",
                    "cfd_net_payment_meur",
                    "ao_premium_meur",
                    "ao_payout_meur",
                    "total_consumer_cost_meur",
                ],
            )
            write_csv(
                per_consumer_df,
                cfg.output_dir / "consumer_cost_by_beta_scenario_per_consumer.csv",
            )
            per_consumer_plots = plot_consumer_cost_vs_beta_per_consumer(
                per_consumer_df,
                plots_dir / "consumer_cost_by_consumer",
                beta_order=cfg.beta_values,
            )
            for p in per_consumer_plots:
                logger.info("Wrote %s", p)

    scenario_names = list(scenario_folders)
    cvar_df = build_all_cvar_by_scenario(cfg, scenario_names)
    if cvar_df.empty:
        logger.warning("No CVaR data; skipping CVaR CSV and plot.")
    else:
        cvar_df = _pad_setup_beta_rows(
            cvar_df,
            setups=MarketSetupRegistry.all_enabled(),
            beta_values=cfg.beta_values,
            key_cols=["scenario", "scenario_name"],
            zero_cols=[
                "welfare_meur",
                "expected_welfare_meur",
                "cvar_alpha_meur",
                "cvar_tail_loss_meur",
                "cvar_aggregate_meur",
            ],
        )
        write_csv(cvar_df, cfg.output_dir / "cvar_by_beta_scenario.csv")
        cvar_plot = plots_dir / "cvar_tail_loss_vs_beta.png"
        plot_cvar_vs_beta(cvar_df, cvar_plot, beta_order=cfg.beta_values)
        logger.info("Wrote %s", cvar_plot)

        cvar_summary = summarize_cvar_by_beta(cvar_df)
        write_csv(cvar_summary, cfg.output_dir / "cvar_by_beta.csv")
        logger.info("Wrote %s", cfg.output_dir / "cvar_by_beta.csv")

        cvar_agg_plot = plots_dir / "cvar_aggregate_vs_beta.png"
        plot_cvar_aggregate_vs_beta(
            cvar_summary, cvar_agg_plot, beta_order=cfg.beta_values
        )
        logger.info("Wrote %s", cvar_agg_plot)

        cvar_ew_plot = plots_dir / "cvar_and_expected_welfare_vs_beta.png"
        plot_cvar_and_expected_welfare_vs_beta(
            cvar_summary, cvar_ew_plot, beta_order=cfg.beta_values
        )
        logger.info("Wrote %s", cvar_ew_plot)

    pdc_df = build_all_price_duration_long(cfg, scenario_names)
    if pdc_df.empty:
        logger.warning("No EOM price data; skipping price duration curves.")
    else:
        write_csv(pdc_df, cfg.output_dir / "eom_price_duration_curves.csv")
        logger.info("Wrote %s", cfg.output_dir / "eom_price_duration_curves.csv")
        pdc_plots = plot_all_eom_price_duration_by_beta(
            pdc_df,
            plots_dir / "eom_price_duration",
            beta_values=cfg.beta_values,
        )
        for p in pdc_plots:
            logger.info("Wrote %s", p)

    logger.info("Done.")

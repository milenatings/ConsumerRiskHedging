"""Per-scenario consumer cost breakdown (million €) for post-processing plots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from postprocessing.accounting.economics import annuity, consumer_ids_from_eom
from postprocessing.config import PostprocessConfig
from postprocessing.io_utils import read_csv
from postprocessing.setups.base import MarketSetup, MarketSetupRegistry

# Extensible cost columns (placeholders default to 0 for social planner).
COST_COMPONENTS: tuple[str, ...] = (
    "eom_payment_meur",
    "pv_investment_meur",
    "storage_investment_meur",
    "inverter_pv_investment_meur",
    "inverter_storage_investment_meur",
    "cfd_net_payment_meur",
    "ao_premium_meur",
    "ao_payout_meur",
)

PLACEHOLDER_COMPONENTS: frozenset[str] = frozenset(
    {
        "cfd_net_payment_meur",
        "ao_premium_meur",
        "ao_payout_meur",
    }
)


def n_scenarios_from_eom(df_eom: pd.DataFrame) -> int:
    """Number of scenarios in an EOM results table (1..n), not the input folder count."""
    scen = df_eom["Scenario"].to_numpy(dtype=int)
    if scen.size == 0:
        return 0
    return int(np.max(scen))


def _price_column(df_eom: pd.DataFrame) -> str:
    for name in ("Price_EOM_EUR_per_MWh", "Price_EOM_weighted_dual_EUR_per_MWh", "Price"):
        if name in df_eom.columns:
            return name
    raise KeyError("No EOM price column found in results CSV.")


def _read_consumer_capacities(df_cap: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    pv_mw: dict[str, float] = {}
    stor_mwh: dict[str, float] = {}
    inv_pv_mw: dict[str, float] = {}
    inv_stor_mw: dict[str, float] = {}
    for _, row in df_cap.iterrows():
        if str(row.get("Type")) != "Consumer":
            continue
        agent = str(row["Agent"])
        pv_mw[agent] = float(row.get("PV_Capacity_MW", 0.0) or 0.0)
        stor_mwh[agent] = float(row.get("Storage_Capacity_MWh", 0.0) or 0.0)
        inv_pv_mw[agent] = float(row.get("Inverter_PV_Capacity_MW", 0.0) or 0.0)
        inv_stor_mw[agent] = float(row.get("Inverter_Storage_Capacity_MW", 0.0) or 0.0)
    return pv_mw, stor_mwh, inv_pv_mw, inv_stor_mw


def _consumer_yaml(c: str, yaml_data: dict) -> dict:
    consumers = yaml_data.get("Consumers", {})
    return {**yaml_data.get("General", {}), **consumers.get(c, {})}


def _investment_for_consumer(
    c: str,
    yaml_data: dict,
    pv_mw: dict[str, float],
    stor_mwh: dict[str, float],
    inv_pv_mw: dict[str, float],
    inv_stor_mw: dict[str, float],
) -> dict[str, float]:
    cdata = _consumer_yaml(c, yaml_data)
    return {
        "pv_investment_meur": annuity(float(cdata["i"]), 25, float(cdata["PV_inst"]))
        * pv_mw.get(c, 0.0)
        / 1000.0,
        "storage_investment_meur": annuity(float(cdata["i"]), 18, float(cdata["Bat_inst"]))
        * stor_mwh.get(c, 0.0)
        / 1000.0,
        "inverter_pv_investment_meur": annuity(
            float(cdata["i"]), 15, float(cdata["PV_inv_inst"])
        )
        * inv_pv_mw.get(c, 0.0)
        / 1000.0,
        "inverter_storage_investment_meur": annuity(
            float(cdata["i"]), 20, float(cdata["Bat_inv_inst"])
        )
        * inv_stor_mw.get(c, 0.0)
        / 1000.0,
    }


def _system_investment_totals(
    consumer_ids: list[str],
    yaml_data: dict,
    pv_mw: dict[str, float],
    stor_mwh: dict[str, float],
    inv_pv_mw: dict[str, float],
    inv_stor_mw: dict[str, float],
) -> dict[str, float]:
    totals = {
        "pv_investment_meur": 0.0,
        "storage_investment_meur": 0.0,
        "inverter_pv_investment_meur": 0.0,
        "inverter_storage_investment_meur": 0.0,
    }
    for c in consumer_ids:
        inv = _investment_for_consumer(c, yaml_data, pv_mw, stor_mwh, inv_pv_mw, inv_stor_mw)
        for k in totals:
            totals[k] += inv[k]
    return totals


def _net_mwh_row(df_eom: pd.DataFrame, row_idx: int, consumer_id: str) -> float:
    c = consumer_id
    return (
        float(df_eom[f"d_ELA_{c}_MWh"].iloc[row_idx])
        + float(df_eom[f"d_VOLL_{c}_MWh"].iloc[row_idx])
        - float(df_eom[f"gpv_{c}_MWh"].iloc[row_idx])
        - float(df_eom[f"dis_{c}_MWh"].iloc[row_idx])
        + float(df_eom[f"ch_{c}_MWh"].iloc[row_idx])
    )


def _eom_payment_per_consumer_scenario(
    df_eom: pd.DataFrame,
    consumer_ids: list[str],
    weights: np.ndarray,
    price_col: str,
) -> dict[str, np.ndarray]:
    """Weighted EOM energy bill per consumer and scenario (million €)."""
    n_scen = n_scenarios_from_eom(df_eom)
    eom = {c: np.zeros(n_scen, dtype=float) for c in consumer_ids}
    scen = df_eom["Scenario"].to_numpy(dtype=int) - 1
    day = df_eom["Day"].to_numpy(dtype=int) - 1
    price = df_eom[price_col].to_numpy(dtype=float)

    for i in range(len(df_eom)):
        jy = scen[i]
        jd = day[i]
        if jy < 0 or jy >= n_scen or jd < 0 or jd >= weights.shape[0]:
            continue
        w = weights[jd, jy]
        for c in consumer_ids:
            net_mwh = _net_mwh_row(df_eom, i, c)
            eom[c][jy] += w * price[i] * net_mwh / 1e6
    return eom


def _eom_payment_per_scenario(
    df_eom: pd.DataFrame,
    consumer_ids: list[str],
    weights: np.ndarray,
    price_col: str,
) -> np.ndarray:
    """Weighted EOM energy bill per scenario, all consumers summed (million €)."""
    by_c = _eom_payment_per_consumer_scenario(df_eom, consumer_ids, weights, price_col)
    n_scen = n_scenarios_from_eom(df_eom)
    total = np.zeros(n_scen, dtype=float)
    for arr in by_c.values():
        total += arr
    return total


def build_consumer_cost_by_scenario(
    cfg: PostprocessConfig,
    setup: MarketSetup,
    yaml_data: dict,
    weights: np.ndarray,
    scenario_names: list[str],
) -> pd.DataFrame:
    """
    One row per (setup, beta, scenario).

    Investment costs are capacity-driven and identical across scenarios at a given beta;
    EOM payment varies by scenario. Placeholder columns are zero until market setups fill them.
    """
    rows: list[dict] = []
    for beta in cfg.beta_values:
        eom_path = setup.eom_results_path(cfg, beta)
        cap_path = setup.capacities_path(cfg, beta)
        if not eom_path.is_file() or not cap_path.is_file():
            continue

        df_eom = read_csv(eom_path)
        df_cap = read_csv(cap_path)
        consumer_ids = consumer_ids_from_eom(df_eom)
        price_col = _price_column(df_eom)

        pv_mw, stor_mwh, inv_pv_mw, inv_stor_mw = _read_consumer_capacities(df_cap)
        inv = _system_investment_totals(
            consumer_ids, yaml_data, pv_mw, stor_mwh, inv_pv_mw, inv_stor_mw
        )
        eom_jy = _eom_payment_per_scenario(df_eom, consumer_ids, weights, price_col)
        n_scen = len(eom_jy)

        placeholders = {k: 0.0 for k in PLACEHOLDER_COMPONENTS}

        for jy in range(n_scen):
            row = {
                "setup": setup.key,
                "setup_label": setup.label,
                "beta": float(beta),
                "scenario": jy + 1,
                "scenario_name": scenario_names[jy] if jy < len(scenario_names) else f"scenario_{jy + 1}",
                "eom_payment_meur": float(eom_jy[jy]),
                **inv,
                **placeholders,
            }
            row["total_consumer_cost_meur"] = float(
                sum(row[k] for k in COST_COMPONENTS)
            )
            rows.append(row)

    return pd.DataFrame(rows)


def build_consumer_cost_by_consumer_and_scenario(
    cfg: PostprocessConfig,
    setup: MarketSetup,
    yaml_data: dict,
    weights: np.ndarray,
    scenario_names: list[str],
) -> pd.DataFrame:
    """One row per (setup, beta, consumer, scenario)."""
    rows: list[dict] = []
    for beta in cfg.beta_values:
        eom_path = setup.eom_results_path(cfg, beta)
        cap_path = setup.capacities_path(cfg, beta)
        if not eom_path.is_file() or not cap_path.is_file():
            continue

        df_eom = read_csv(eom_path)
        df_cap = read_csv(cap_path)
        consumer_ids = consumer_ids_from_eom(df_eom)
        price_col = _price_column(df_eom)

        pv_mw, stor_mwh, inv_pv_mw, inv_stor_mw = _read_consumer_capacities(df_cap)
        eom_by_c = _eom_payment_per_consumer_scenario(
            df_eom, consumer_ids, weights, price_col
        )
        n_scen = len(next(iter(eom_by_c.values()), []))

        placeholders = {k: 0.0 for k in PLACEHOLDER_COMPONENTS}

        for c in consumer_ids:
            inv = _investment_for_consumer(
                c, yaml_data, pv_mw, stor_mwh, inv_pv_mw, inv_stor_mw
            )
            for jy in range(n_scen):
                row = {
                    "setup": setup.key,
                    "setup_label": setup.label,
                    "consumer": c,
                    "beta": float(beta),
                    "scenario": jy + 1,
                    "scenario_name": (
                        scenario_names[jy]
                        if jy < len(scenario_names)
                        else f"scenario_{jy + 1}"
                    ),
                    "eom_payment_meur": float(eom_by_c[c][jy]),
                    **inv,
                    **placeholders,
                }
                row["total_consumer_cost_meur"] = float(
                    sum(row[k] for k in COST_COMPONENTS)
                )
                rows.append(row)

    return pd.DataFrame(rows)


def build_all_consumer_costs_per_consumer(
    cfg: PostprocessConfig,
    yaml_data: dict,
    weights: np.ndarray,
    scenario_names: list[str],
) -> pd.DataFrame:
    parts = [
        build_consumer_cost_by_consumer_and_scenario(
            cfg, setup, yaml_data, weights, scenario_names
        )
        for setup in MarketSetupRegistry.all_enabled()
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def build_all_consumer_costs(
    cfg: PostprocessConfig,
    yaml_data: dict,
    weights: np.ndarray,
    scenario_names: list[str],
) -> pd.DataFrame:
    parts = [
        build_consumer_cost_by_scenario(cfg, setup, yaml_data, weights, scenario_names)
        for setup in MarketSetupRegistry.all_enabled()
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)

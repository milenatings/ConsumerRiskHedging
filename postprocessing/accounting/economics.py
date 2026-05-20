"""Welfare accounting consistent with Source/optimal_social_planner.jl (million €)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from postprocessing.io_utils import read_csv


def annuity(rate_pct: float, years: int, inst_cost: float) -> float:
    r = rate_pct / 100.0
    return inst_cost / ((1.0 - (1.0 / (1.0 + r) ** years)) / r)


def expected_welfare(welfare_by_scenario: pd.Series, probabilities: list[float]) -> float:
    w = welfare_by_scenario.to_numpy(dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if len(p) != len(w):
        raise ValueError(f"P length {len(p)} != welfare length {len(w)}")
    return float(np.dot(p, w))


def _first_col(df: pd.DataFrame, candidates: list[str]) -> str:
    cols = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in cols:
            return cols[name.lower()]
    raise KeyError(f"None of {candidates} found in {list(df.columns)}")


def consumer_ids_from_eom(df_eom: pd.DataFrame) -> list[str]:
    ids: list[str] = []
    for col in df_eom.columns:
        c = str(col)
        if c.startswith("d_ELA_") and not c.startswith("d_ELA_max_"):
            ids.append(c.replace("d_ELA_", "").replace("_MWh", ""))
    return sorted(set(ids))


def _fuelprice_b(fuel_df: pd.DataFrame, fuel_scenario: str, b_col: str) -> float:
    scen_col = fuel_df.columns[0]
    row = fuel_df.loc[fuel_df[scen_col].astype(str) == fuel_scenario]
    if row.empty:
        raise KeyError(f"Fuel scenario '{fuel_scenario}' not in fuel prices")
    return float(row[b_col].iloc[0])


def generator_B_vector(gen_entry: dict, fuel_df: pd.DataFrame, fuel_labels: list[str]) -> np.ndarray:
    b = gen_entry["b"]
    if isinstance(b, str):
        return np.array([_fuelprice_b(fuel_df, fuel_labels[jy], b) for jy in range(len(fuel_labels))])
    return np.full(len(fuel_labels), float(b))


def _aggregate_per_scenario(
    df_eom: pd.DataFrame,
    weights: np.ndarray,
    n_scen: int,
    per_row_values: np.ndarray,
) -> np.ndarray:
    """Sum weighted per-row values into a vector of length n_scen (index 0 = scenario 1)."""
    out = np.zeros(n_scen, dtype=float)
    scen = df_eom["Scenario"].to_numpy(dtype=int) - 1
    day = df_eom["Day"].to_numpy(dtype=int) - 1
    for i in range(len(scen)):
        jy = scen[i]
        if 0 <= jy < n_scen:
            out[jy] += weights[day[i], jy] * per_row_values[i]
    return out


def compute_social_planner_accounting(
    df_eom: pd.DataFrame,
    df_cap: pd.DataFrame,
    yaml_data: dict,
    weights: np.ndarray,
    fuel_labels: list[str],
    fuel_df: pd.DataFrame,
    welfare_by_scenario: pd.Series,
    probabilities: list[float],
) -> dict:
    """
    Decompose expected social welfare (million €) into components.

    Each component is aggregated as sum_jy P[jy] * (scenario jy total), matching
    sum_jy P[jy] * system_welfare[jy] from the planner welfare CSV.
    """
    consumers = yaml_data.get("Consumers", {})
    generators = yaml_data.get("Generators", {})
    consumer_ids = consumer_ids_from_eom(df_eom)
    gen_ids = sorted(generators.keys())
    n_scen = len(welfare_by_scenario)
    p = np.asarray(probabilities, dtype=float)

    util_jy = np.zeros(n_scen, dtype=float)
    var_jy = np.zeros(n_scen, dtype=float)
    pv_jy = np.zeros(n_scen, dtype=float)
    stor_jy = np.zeros(n_scen, dtype=float)
    inv_pv_jy = np.zeros(n_scen, dtype=float)
    inv_stor_jy = np.zeros(n_scen, dtype=float)
    gen_inv_jy = np.zeros(n_scen, dtype=float)

    cap_mw: dict[str, float] = {}
    pv_mw: dict[str, float] = {}
    stor_mwh: dict[str, float] = {}
    inv_pv_mw: dict[str, float] = {}
    inv_stor_mw: dict[str, float] = {}
    for _, row in df_cap.iterrows():
        agent = str(row["Agent"])
        if row.get("Type") == "Generator":
            cap_mw[agent] = float(row.get("Installed_Capacity_MW", 0.0) or 0.0)
        elif row.get("Type") == "Consumer":
            pv_mw[agent] = float(row.get("PV_Capacity_MW", 0.0) or 0.0)
            stor_mwh[agent] = float(row.get("Storage_Capacity_MWh", 0.0) or 0.0)
            inv_pv_mw[agent] = float(row.get("Inverter_PV_Capacity_MW", 0.0) or 0.0)
            inv_stor_mw[agent] = float(row.get("Inverter_Storage_Capacity_MW", 0.0) or 0.0)

    for c in consumer_ids:
        cdata = {**yaml_data.get("General", {}), **consumers.get(c, {})}
        voll = float(cdata.get("VOLL", 1000.0))
        ic_pv = annuity(float(cdata["i"]), 25, float(cdata["PV_inst"]))
        ic_s = annuity(float(cdata["i"]), 18, float(cdata["Bat_inst"]))
        ic_inv_pv = annuity(float(cdata["i"]), 15, float(cdata["PV_inv_inst"]))
        ic_inv_s = annuity(float(cdata["i"]), 20, float(cdata["Bat_inv_inst"]))
        pv_gw = pv_mw.get(c, 0.0) / 1000.0
        stor_gw = stor_mwh.get(c, 0.0) / 1000.0
        inv_pv_gw = inv_pv_mw.get(c, 0.0) / 1000.0
        inv_stor_gw = inv_stor_mw.get(c, 0.0) / 1000.0
        pv_jy += p * (ic_pv * pv_gw)  # investment same all scenarios
        stor_jy += p * (ic_s * stor_gw)
        inv_pv_jy += p * (ic_inv_pv * inv_pv_gw)
        inv_stor_jy += p * (ic_inv_s * inv_stor_gw)

        d_ela = df_eom[f"d_ELA_{c}_MWh"].to_numpy(dtype=float) / 1000.0
        d_voll = df_eom[f"d_VOLL_{c}_MWh"].to_numpy(dtype=float) / 1000.0
        d_ela_max = np.maximum(
            df_eom[f"d_ELA_max_{c}_MWh"].to_numpy(dtype=float) / 1000.0, 1e-12
        )
        utility_row = voll * (d_ela + d_voll) - (voll / (2.0 * d_ela_max)) * d_ela**2
        util_jy += _aggregate_per_scenario(df_eom, weights, n_scen, utility_row)

    for r in gen_ids:
        gentry = generators[r]
        a0 = float(gentry.get("a", 0.0))
        b_vec = generator_B_vector(gentry, fuel_df, fuel_labels)
        ic = annuity(float(gentry["i"]), 25, float(gentry["IC"]))
        cap_gw = cap_mw.get(r, 0.0) / 1000.0
        gen_inv_jy += p * (ic * cap_gw)

        gcol = f"G_{r}"
        if gcol not in df_eom.columns:
            continue
        g_gwh = df_eom[gcol].to_numpy(dtype=float) / 1000.0
        scen = df_eom["Scenario"].to_numpy(dtype=int) - 1
        b_row = np.array([b_vec[s] for s in scen])
        var_row = (a0 / 2.0) * g_gwh**2 + b_row * g_gwh
        var_jy += _aggregate_per_scenario(df_eom, weights, n_scen, var_row)

    total_consumer_utility = float(np.dot(p, util_jy))
    total_variable_cost = float(np.dot(p, var_jy))
    total_pv_investment = float(np.sum(pv_jy))
    total_storage_investment = float(np.sum(stor_jy))
    total_inverter_pv_investment = float(np.sum(inv_pv_jy))
    total_inverter_storage_investment = float(np.sum(inv_stor_jy))
    total_generator_investment = float(np.sum(gen_inv_jy))

    total_system_welfare_file = expected_welfare(welfare_by_scenario, probabilities)
    recomposed = (
        total_consumer_utility
        - total_pv_investment
        - total_storage_investment
        - total_inverter_pv_investment
        - total_inverter_storage_investment
        - total_variable_cost
        - total_generator_investment
    )

    return {
        "total_system_welfare_meur": total_system_welfare_file,
        "total_consumer_utility_meur": total_consumer_utility,
        "total_variable_cost_meur": total_variable_cost,
        "total_pv_investment_meur": total_pv_investment,
        "total_storage_investment_meur": total_storage_investment,
        "total_inverter_pv_investment_meur": total_inverter_pv_investment,
        "total_inverter_storage_investment_meur": total_inverter_storage_investment,
        "total_generator_investment_meur": total_generator_investment,
        "recomposed_welfare_meur": recomposed,
        "welfare_balance_gap_meur": total_system_welfare_file - recomposed,
    }


def load_welfare_series(path: Path) -> pd.Series:
    df = read_csv(path)
    scen_col = _first_col(df, ["Scenario", "scenario"])
    w_col = _first_col(df, ["Welfare", "welfare", "social_welfare_eur"])
    df = df.sort_values(scen_col)
    return pd.Series(df[w_col].to_numpy(dtype=float), index=df[scen_col].to_numpy(dtype=int))

"""EOM-only market results under Results/<base>/EOM_only/."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from postprocessing.accounting.economics import (
    annuity,
    compute_social_planner_accounting,
    consumer_ids_from_eom,
    generator_B_vector,
    load_welfare_series,
)
from postprocessing.config import PostprocessConfig
from postprocessing.io_utils import read_csv, read_yaml
from postprocessing.setups.base import MarketSetup
from postprocessing.weights import fuel_labels_from_folders, load_repr_day_weights


def _aggregate_per_scenario(
    df_eom: pd.DataFrame,
    weights: np.ndarray,
    n_scen: int,
    per_row_values: np.ndarray,
) -> np.ndarray:
    out = np.zeros(n_scen, dtype=float)
    scen = df_eom["Scenario"].to_numpy(dtype=int) - 1
    day = df_eom["Day"].to_numpy(dtype=int) - 1
    for i in range(len(scen)):
        jy = scen[i]
        jd = day[i]
        if 0 <= jy < n_scen and 0 <= jd < weights.shape[0]:
            out[jy] += weights[jd, jy] * per_row_values[i]
    return out


def _reconstruct_eom_welfare_series(
    df_eom: pd.DataFrame,
    df_cap: pd.DataFrame,
    yaml_data: dict,
    weights: np.ndarray,
    fuel_labels: list[str],
    fuel_df: pd.DataFrame,
) -> pd.Series:
    n_scen = int(df_eom["Scenario"].max())
    consumers = yaml_data.get("Consumers", {})
    generators = yaml_data.get("Generators", {})

    cap_mw: dict[str, float] = {}
    pv_mw: dict[str, float] = {}
    stor_mwh: dict[str, float] = {}
    inv_pv_mw: dict[str, float] = {}
    inv_stor_mw: dict[str, float] = {}
    for _, row in df_cap.iterrows():
        agent = str(row["Agent"])
        if str(row.get("Type")) == "Generator":
            cap_mw[agent] = float(row.get("Installed_Capacity_MW", 0.0) or 0.0)
        elif str(row.get("Type")) == "Consumer":
            pv_mw[agent] = float(row.get("PV_Capacity_MW", 0.0) or 0.0)
            stor_mwh[agent] = float(row.get("Storage_Capacity_MWh", 0.0) or 0.0)
            inv_pv_mw[agent] = float(row.get("Inverter_PV_Capacity_MW", 0.0) or 0.0)
            inv_stor_mw[agent] = float(row.get("Inverter_Storage_Capacity_MW", 0.0) or 0.0)

    utility_jy = np.zeros(n_scen, dtype=float)
    var_cost_jy = np.zeros(n_scen, dtype=float)

    consumer_ids = consumer_ids_from_eom(df_eom)
    for c in consumer_ids:
        cdata = {**yaml_data.get("General", {}), **consumers.get(c, {})}
        voll = float(cdata.get("VOLL", 1000.0))
        d_ela = df_eom[f"d_ELA_{c}_MWh"].to_numpy(dtype=float) / 1000.0
        d_voll = df_eom[f"d_VOLL_{c}_MWh"].to_numpy(dtype=float) / 1000.0
        d_ela_max = np.maximum(df_eom[f"d_ELA_max_{c}_MWh"].to_numpy(dtype=float) / 1000.0, 1e-12)
        utility_row = voll * (d_ela + d_voll) - (voll / (2.0 * d_ela_max)) * d_ela**2
        utility_jy += _aggregate_per_scenario(df_eom, weights, n_scen, utility_row)

    gen_ids = sorted(generators.keys())
    for r in gen_ids:
        gentry = generators[r]
        a0 = float(gentry.get("a", 0.0))
        b_vec = generator_B_vector(gentry, fuel_df, fuel_labels)
        gcol = f"G_{r}"
        if gcol not in df_eom.columns:
            continue
        g_gwh = df_eom[gcol].to_numpy(dtype=float) / 1000.0
        scen = df_eom["Scenario"].to_numpy(dtype=int) - 1
        b_row = np.array([b_vec[s] for s in scen])
        var_row = (a0 / 2.0) * g_gwh**2 + b_row * g_gwh
        var_cost_jy += _aggregate_per_scenario(df_eom, weights, n_scen, var_row)

    pv_inv = 0.0
    stor_inv = 0.0
    inv_pv_inv = 0.0
    inv_stor_inv = 0.0
    for c in consumer_ids:
        cdata = {**yaml_data.get("General", {}), **consumers.get(c, {})}
        pv_inv += annuity(float(cdata["i"]), 25, float(cdata["PV_inst"])) * (pv_mw.get(c, 0.0) / 1000.0)
        stor_inv += annuity(float(cdata["i"]), 18, float(cdata["Bat_inst"])) * (stor_mwh.get(c, 0.0) / 1000.0)
        inv_pv_inv += annuity(float(cdata["i"]), 15, float(cdata["PV_inv_inst"])) * (inv_pv_mw.get(c, 0.0) / 1000.0)
        inv_stor_inv += annuity(float(cdata["i"]), 20, float(cdata["Bat_inv_inst"])) * (inv_stor_mw.get(c, 0.0) / 1000.0)

    gen_inv = 0.0
    for r in gen_ids:
        gentry = generators[r]
        gen_inv += annuity(float(gentry["i"]), 25, float(gentry["IC"])) * (cap_mw.get(r, 0.0) / 1000.0)

    inv_total = pv_inv + stor_inv + inv_pv_inv + inv_stor_inv + gen_inv
    welfare_jy = utility_jy - var_cost_jy - inv_total
    idx = np.arange(1, n_scen + 1, dtype=int)
    return pd.Series(welfare_jy, index=idx)


@dataclass(frozen=True)
class EOMOnlySetup(MarketSetup):
    key: str = "eom_only"
    label: str = "EOM only"
    results_folder: str = "EOM_only"
    capacity_suffix: str = "EOMonlywithrisk"
    eom_suffix: str = "EOMonly_withrisk"

    def welfare_file_suffix(self) -> str:
        return "EOMonly"

    def has_results(self, cfg: PostprocessConfig, beta: float) -> bool:
        return (
            self.welfare_per_scenario_path(cfg, beta).is_file()
            or (
                self.eom_results_path(cfg, beta).is_file()
                and self.capacities_path(cfg, beta).is_file()
            )
        )

    def load_welfare_per_scenario(self, cfg: PostprocessConfig, beta: float) -> pd.Series:
        welfare_path = self.welfare_per_scenario_path(cfg, beta)
        if welfare_path.is_file():
            return load_welfare_series(welfare_path)
        eom_path = self.eom_results_path(cfg, beta)
        cap_path = self.capacities_path(cfg, beta)
        if not eom_path.is_file() or not cap_path.is_file():
            raise FileNotFoundError(
                f"Missing EOM-only inputs for welfare reconstruction at beta={beta}: "
                f"{eom_path} / {cap_path}"
            )
        yaml_data = read_yaml(cfg.config_path)
        fuel_df = read_csv(cfg.fuel_prices_path, sep=";")
        weights, folders = load_repr_day_weights(cfg.clustered_days_dir)
        fuel_labels = fuel_labels_from_folders(folders)
        df_eom = read_csv(eom_path)
        df_cap = read_csv(cap_path)
        return _reconstruct_eom_welfare_series(
            df_eom,
            df_cap,
            yaml_data,
            weights,
            fuel_labels,
            fuel_df,
        )

    def compute_accounting_row(
        self,
        cfg: PostprocessConfig,
        beta: float,
        *,
        weights: np.ndarray,
        fuel_labels: list[str],
        yaml_data: dict,
        fuel_df: pd.DataFrame,
    ) -> dict:
        eom_path = self.eom_results_path(cfg, beta)
        cap_path = self.capacities_path(cfg, beta)
        if not eom_path.is_file() or not cap_path.is_file():
            return {
                "setup": self.key,
                "setup_label": self.label,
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

        df_eom = read_csv(eom_path)
        df_cap = read_csv(cap_path)
        n_scen = int(df_eom["Scenario"].max())
        probs = cfg.scenario_probabilities_vector(n_scen)
        welfare = self.load_welfare_per_scenario(cfg, beta)
        metrics = compute_social_planner_accounting(
            df_eom,
            df_cap,
            yaml_data,
            weights,
            fuel_labels,
            fuel_df,
            welfare,
            probs,
        )
        return {
            "setup": self.key,
            "setup_label": self.label,
            "beta": float(beta),
            "total_system_welfare_meur": float(metrics["total_system_welfare_meur"]),
            "total_consumer_utility_meur": float(metrics["total_consumer_utility_meur"]),
            "total_variable_cost_meur": float(metrics["total_variable_cost_meur"]),
            "total_pv_investment_meur": float(metrics["total_pv_investment_meur"]),
            "total_storage_investment_meur": float(metrics["total_storage_investment_meur"]),
            "total_inverter_pv_investment_meur": float(metrics["total_inverter_pv_investment_meur"]),
            "total_inverter_storage_investment_meur": float(metrics["total_inverter_storage_investment_meur"]),
            "total_generator_investment_meur": float(metrics["total_generator_investment_meur"]),
            "recomposed_welfare_meur": float(metrics["recomposed_welfare_meur"]),
            "welfare_balance_gap_meur": float(metrics["welfare_balance_gap_meur"]),
        }


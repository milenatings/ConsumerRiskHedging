"""Social planner results under Results/<base>/SocialPlanner/."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from postprocessing.accounting.economics import (
    compute_social_planner_accounting,
    load_welfare_series,
)
from postprocessing.config import PostprocessConfig
from postprocessing.io_utils import read_csv
from postprocessing.setups.base import MarketSetup, MarketSetupRegistry
from postprocessing.setups.eom_only import EOMOnlySetup


@dataclass(frozen=True)
class SocialPlannerSetup(MarketSetup):
    key: str = "social_planner"
    label: str = "Social planner"
    results_folder: str = "SocialPlanner"
    capacity_suffix: str = "SocialPlanner_withrisk"
    eom_suffix: str = "SocialPlanner_withrisk"

    def welfare_file_suffix(self) -> str:
        return "SocialPlanner"

    def has_results(self, cfg: PostprocessConfig, beta: float) -> bool:
        return (
            self.welfare_per_scenario_path(cfg, beta).is_file()
            or (
                self.eom_results_path(cfg, beta).is_file()
                and self.capacities_path(cfg, beta).is_file()
            )
        )

    def load_welfare_per_scenario(self, cfg: PostprocessConfig, beta: float) -> pd.Series:
        return load_welfare_series(self.welfare_per_scenario_path(cfg, beta))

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
        welfare = self.load_welfare_per_scenario(cfg, beta)
        n_scen = len(welfare)
        probs = cfg.scenario_probabilities_vector(n_scen)

        df_eom = read_csv(self.eom_results_path(cfg, beta))
        df_cap = read_csv(self.capacities_path(cfg, beta))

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
        metrics["setup"] = self.key
        metrics["setup_label"] = self.label
        metrics["beta"] = beta
        return metrics


def register_default_setups() -> None:
    MarketSetupRegistry.register(SocialPlannerSetup())
    MarketSetupRegistry.register(EOMOnlySetup())

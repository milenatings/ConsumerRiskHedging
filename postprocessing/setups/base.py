"""Abstract interface for a results folder / market design."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pandas as pd

if TYPE_CHECKING:
    import numpy as np

from postprocessing.config import PostprocessConfig


@dataclass(frozen=True)
class MarketSetup:
    """One market design whose CSV outputs live under Results/<base>/<folder>/."""

    key: str
    label: str
    results_folder: str
    capacity_suffix: str
    eom_suffix: str

    @property
    def enabled(self) -> bool:
        return True

    def results_path(self, cfg: PostprocessConfig) -> Path:
        return cfg.results_base_dir / self.results_folder

    def sens_str(self, beta: float) -> str:
        return f"beta{str(beta).replace('.', '_')}"

    def welfare_per_scenario_path(self, cfg: PostprocessConfig, beta: float) -> Path:
        s = self.sens_str(beta)
        suffix = self.welfare_file_suffix()
        return self.results_path(cfg) / (
            f"Scenario_{cfg.scenario_number}_welfare_per_scenario_{s}_{suffix}.csv"
        )

    def welfare_file_suffix(self) -> str:
        """Filename suffix for welfare_per_scenario CSV (override if different from capacity_suffix)."""
        return self.capacity_suffix

    def capacities_path(self, cfg: PostprocessConfig, beta: float) -> Path:
        s = self.sens_str(beta)
        return self.results_path(cfg) / (
            f"Scenario_{cfg.scenario_number}_Capacities_{s}_{self.capacity_suffix}.csv"
        )

    def eom_results_path(self, cfg: PostprocessConfig, beta: float) -> Path:
        s = self.sens_str(beta)
        return self.results_path(cfg) / (
            f"Scenario_{cfg.scenario_number}_EOMresults_{s}_{self.eom_suffix}.csv"
        )

    def has_results(self, cfg: PostprocessConfig, beta: float) -> bool:
        return self.welfare_per_scenario_path(cfg, beta).is_file()

    @abstractmethod
    def load_welfare_per_scenario(self, cfg: PostprocessConfig, beta: float) -> pd.Series:
        """Welfare per scenario index (1..n_scenarios), model units (million €)."""

    @abstractmethod
    def compute_accounting_row(
        self,
        cfg: PostprocessConfig,
        beta: float,
        *,
        weights: "np.ndarray",
        fuel_labels: list[str],
        yaml_data: dict,
        fuel_df: pd.DataFrame,
    ) -> dict:
        """One row of welfare accounting metrics for this setup and beta."""


class MarketSetupRegistry:
    """Register setups; iterate enabled setups for plotting and tables."""

    _setups: ClassVar[dict[str, MarketSetup]] = {}

    @classmethod
    def register(cls, setup: MarketSetup) -> MarketSetup:
        cls._setups[setup.key] = setup
        return setup

    @classmethod
    def get(cls, key: str) -> MarketSetup:
        return cls._setups[key]

    @classmethod
    def all_enabled(cls) -> list[MarketSetup]:
        return [s for s in cls._setups.values() if s.enabled]

    @classmethod
    def keys(cls) -> list[str]:
        return list(cls._setups.keys())

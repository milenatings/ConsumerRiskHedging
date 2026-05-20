"""Shared configuration for post-processing runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PostprocessConfig:
    """Paths and sweep parameters for a post-processing batch."""

    home_dir: Path
    results_base_subdir: str = "9scen"
    scenario_number: int = 1
    config_file: str = "config_10consumers.yaml"
    beta_values: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4, 0.2)
    postprocess_folder_name: str = "postprocessed"
    # Equal scenario probabilities unless overridden later.
    scenario_probabilities: tuple[float, ...] | None = None

    @property
    def results_dir(self) -> Path:
        return self.home_dir / "Results"

    @property
    def results_base_dir(self) -> Path:
        return self.results_dir / self.results_base_subdir

    @property
    def output_dir(self) -> Path:
        return self.results_base_dir / self.postprocess_folder_name

    @property
    def config_path(self) -> Path:
        return self.home_dir / "Input" / self.config_file

    @property
    def fuel_prices_path(self) -> Path:
        return self.home_dir / "Input" / "fuelprices.csv"

    @property
    def clustered_days_dir(self) -> Path:
        return self.home_dir / "Input" / "clusteredrepresentativedays"

    def scenario_probabilities_vector(self, n_scenarios: int) -> list[float]:
        if self.scenario_probabilities is not None:
            if len(self.scenario_probabilities) != n_scenarios:
                raise ValueError("scenario_probabilities length mismatch")
            return list(self.scenario_probabilities)
        return [1.0 / n_scenarios] * n_scenarios


def default_config(home_dir: Path | None = None) -> PostprocessConfig:
    if home_dir is None:
        home_dir = Path(__file__).resolve().parent.parent
    return PostprocessConfig(home_dir=Path(home_dir))

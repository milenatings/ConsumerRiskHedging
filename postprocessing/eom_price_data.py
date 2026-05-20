"""EOM hourly prices and price-duration curves from planner EOM result CSVs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from postprocessing.config import PostprocessConfig
from postprocessing.consumer_cost_data import _price_column
from postprocessing.io_utils import read_csv
from postprocessing.setups.base import MarketSetup, MarketSetupRegistry


def sorted_prices_duration_curve(prices: np.ndarray) -> np.ndarray:
    """Descending sort for a price duration curve (highest price at rank 1)."""
    p = prices[np.isfinite(prices)]
    if p.size == 0:
        return p
    return np.sort(p)[::-1]


def price_duration_curve_for_scenario(
    df_eom: pd.DataFrame,
    scenario: int,
    price_col: str,
) -> np.ndarray:
    """All representative (day, hour) EOM prices for one scenario, sorted high → low."""
    scen = df_eom["Scenario"].to_numpy(dtype=int)
    mask = scen == int(scenario)
    if not np.any(mask):
        return np.array([], dtype=float)
    prices = df_eom.loc[mask, price_col].to_numpy(dtype=float)
    return sorted_prices_duration_curve(prices)


def build_price_duration_long(
    cfg: PostprocessConfig,
    setup: MarketSetup,
    scenario_names: list[str],
) -> pd.DataFrame:
    """
    Long table for price duration curves.

    One row per (beta, scenario, hour_rank) with EOM price at that duration rank.
    """
    rows: list[dict] = []
    for beta in cfg.beta_values:
        eom_path = setup.eom_results_path(cfg, beta)
        if not eom_path.is_file():
            continue

        df_eom = read_csv(eom_path)
        price_col = _price_column(df_eom)
        scenarios = sorted(int(s) for s in df_eom["Scenario"].unique())

        for jy in scenarios:
            curve = price_duration_curve_for_scenario(df_eom, jy, price_col)
            name = (
                scenario_names[jy - 1]
                if 1 <= jy <= len(scenario_names)
                else f"scenario_{jy}"
            )
            for rank, price in enumerate(curve, start=1):
                rows.append(
                    {
                        "setup": setup.key,
                        "setup_label": setup.label,
                        "beta": float(beta),
                        "scenario": jy,
                        "scenario_name": name,
                        "hour_rank": rank,
                        "price_eur_per_mwh": float(price),
                    }
                )

    return pd.DataFrame(rows)


def build_all_price_duration_long(
    cfg: PostprocessConfig,
    scenario_names: list[str],
) -> pd.DataFrame:
    parts = [
        build_price_duration_long(cfg, setup, scenario_names)
        for setup in MarketSetupRegistry.all_enabled()
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)

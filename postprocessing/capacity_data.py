"""Load installed generator capacities from capacity CSVs across beta sweeps."""

from __future__ import annotations

import pandas as pd

from postprocessing.config import PostprocessConfig
from postprocessing.io_utils import read_csv
from postprocessing.setups.base import MarketSetup, MarketSetupRegistry

# Stack order (bottom → top) and legend labels.
GENERATOR_TYPES: tuple[str, ...] = (
    "Baseload",
    "MidMerit",
    "Peak",
    "WindOnshore",
    "SolarCommercial",
)

GENERATOR_DISPLAY_NAMES: dict[str, str] = {
    "Baseload": "Baseload",
    "MidMerit": "MidMerit",
    "Peak": "Peak",
    "WindOnshore": "Wind",
    "SolarCommercial": "Solar",
}

GENERATOR_COLORS: dict[str, str] = {
    "Baseload": "#D4A017",      # gold
    "MidMerit": "#7B2CBF",      # purple
    "Peak": "#2D6A4F",          # green
    "WindOnshore": "#1D4E89",   # blue
    "SolarCommercial": "#C1121F",  # red
}


def _capacity_mw_by_generator(df_cap: pd.DataFrame) -> dict[str, float]:
    gen_df = df_cap[df_cap["Type"].astype(str) == "Generator"]
    out = {g: 0.0 for g in GENERATOR_TYPES}
    cap_col = "Installed_Capacity_MW"
    for _, row in gen_df.iterrows():
        agent = str(row["Agent"])
        if agent in out:
            val = row.get(cap_col, 0.0)
            out[agent] += float(val) if pd.notna(val) else 0.0
    return out


def build_generator_capacity_long(
    cfg: PostprocessConfig,
    setup: MarketSetup,
) -> pd.DataFrame:
    """Long table: one row per (setup, beta, generator type)."""
    rows: list[dict] = []
    for beta in cfg.beta_values:
        path = setup.capacities_path(cfg, beta)
        if not path.is_file():
            continue
        caps = _capacity_mw_by_generator(read_csv(path))
        for gen in GENERATOR_TYPES:
            rows.append(
                {
                    "setup": setup.key,
                    "setup_label": setup.label,
                    "beta": float(beta),
                    "generator": gen,
                    "generator_label": GENERATOR_DISPLAY_NAMES[gen],
                    "installed_capacity_mw": caps[gen],
                }
            )
    return pd.DataFrame(rows)


def build_generator_capacity_wide(
    cfg: PostprocessConfig,
    setups: list[MarketSetup] | None = None,
) -> pd.DataFrame:
    """Wide table: one row per (setup, beta); columns per generator type (MW)."""
    if setups is None:
        setups = MarketSetupRegistry.all_enabled()
    parts: list[pd.DataFrame] = []
    for setup in setups:
        long = build_generator_capacity_long(cfg, setup)
        if long.empty:
            continue
        wide = long.pivot_table(
            index=["setup", "setup_label", "beta"],
            columns="generator",
            values="installed_capacity_mw",
            aggfunc="sum",
        ).reset_index()
        wide.columns.name = None
        parts.append(wide)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)

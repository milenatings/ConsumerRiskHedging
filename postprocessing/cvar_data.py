"""Per-scenario CVaR tail losses from social-welfare scenarios (million €)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from postprocessing.config import PostprocessConfig
from postprocessing.setups.base import MarketSetup, MarketSetupRegistry


def _cvar_alpha_and_tail(
    welfare: np.ndarray,
    probs: np.ndarray,
    beta_conf: float,
) -> tuple[float, np.ndarray, float]:
    """
    Match Source/optimal_social_planner.jl: u[jy] >= alpha - welfare[jy],
    CVaR = alpha - (1/beta) * sum(P[jy] * u[jy]).

    Given optimal welfare per scenario, recover alpha that maximizes the CVaR
    expression and u[jy] = max(0, alpha - welfare[jy]).
    """
    w = np.asarray(welfare, dtype=float)
    p = np.asarray(probs, dtype=float)
    p = p / p.sum()
    beta_conf = float(beta_conf)
    if not (0.0 < beta_conf <= 1.0):
        raise ValueError(f"beta must be in (0, 1], got {beta_conf}")

    best_alpha: float | None = None
    best_cvar = -np.inf
    for alpha in np.unique(w):
        u = np.maximum(0.0, alpha - w)
        cvar = alpha - float(np.dot(p, u)) / beta_conf
        if cvar > best_cvar:
            best_cvar = cvar
            best_alpha = float(alpha)

    if best_alpha is None:
        raise ValueError("Empty welfare vector")

    u = np.maximum(0.0, best_alpha - w)
    return best_alpha, u, best_cvar


def build_cvar_by_scenario(
    cfg: PostprocessConfig,
    setup: MarketSetup,
    scenario_names: list[str],
) -> pd.DataFrame:
    """
    One row per (setup, beta, scenario).

    Columns include per-scenario tail shortfall u[jy] and aggregate CVaR at that beta.
    """
    rows: list[dict] = []
    for beta in cfg.beta_values:
        if not setup.has_results(cfg, beta):
            continue

        welfare = setup.load_welfare_per_scenario(cfg, beta)
        w = welfare.to_numpy(dtype=float)
        scenarios = welfare.index.to_numpy(dtype=int)
        n_scen = len(w)
        probs = np.asarray(cfg.scenario_probabilities_vector(n_scen), dtype=float)

        alpha, u, cvar = _cvar_alpha_and_tail(w, probs, beta)
        expected_welfare = float(np.dot(probs, w))

        for i, jy in enumerate(scenarios):
            rows.append(
                {
                    "setup": setup.key,
                    "setup_label": setup.label,
                    "beta": float(beta),
                    "scenario": int(jy),
                    "scenario_name": (
                        scenario_names[jy - 1]
                        if 1 <= jy <= len(scenario_names)
                        else f"scenario_{jy}"
                    ),
                    "welfare_meur": float(w[i]),
                    "expected_welfare_meur": expected_welfare,
                    "cvar_alpha_meur": alpha,
                    "cvar_tail_loss_meur": float(u[i]),
                    "cvar_aggregate_meur": cvar,
                }
            )

    return pd.DataFrame(rows)


def summarize_cvar_by_beta(cvar_by_scenario: pd.DataFrame) -> pd.DataFrame:
    """One row per (setup, beta): aggregate CVaR and expected welfare (million €)."""
    if cvar_by_scenario.empty:
        return pd.DataFrame()
    cols = [
        "setup",
        "setup_label",
        "beta",
        "cvar_aggregate_meur",
        "expected_welfare_meur",
        "cvar_alpha_meur",
    ]
    missing = [c for c in cols if c not in cvar_by_scenario.columns]
    if missing:
        raise KeyError(f"Missing columns for CVaR summary: {missing}")
    summary = cvar_by_scenario[cols].drop_duplicates()
    return summary.sort_values(
        ["setup", "beta"],
        ascending=[True, False],
    ).reset_index(drop=True)


def build_all_cvar_by_scenario(
    cfg: PostprocessConfig,
    scenario_names: list[str],
) -> pd.DataFrame:
    parts = [
        build_cvar_by_scenario(cfg, setup, scenario_names)
        for setup in MarketSetupRegistry.all_enabled()
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)

"""Representative-day weights W[jd, jy] from clustered input folders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from postprocessing.io_utils import read_csv


def load_repr_day_weights(clustered_dir: Path) -> tuple[np.ndarray, list[str]]:
    """
    Returns
    -------
    W : ndarray, shape (n_repr_days, n_scenarios)
    scenario_folders : list of folder names (column order matches jy index 0..n-1)
    """
    if not clustered_dir.is_dir():
        raise FileNotFoundError(f"Missing clustered days directory: {clustered_dir}")

    scenario_folders = sorted(
        d.name for d in clustered_dir.iterdir() if d.is_dir()
    )
    if not scenario_folders:
        raise FileNotFoundError(f"No scenario folders under {clustered_dir}")

    n_scen = len(scenario_folders)
    first = read_csv(clustered_dir / scenario_folders[0] / "decision_variables_short.csv", sep=",")
    n_days = len(first)
    w = np.zeros((n_days, n_scen), dtype=float)

    for jy, folder in enumerate(scenario_folders):
        path = clustered_dir / folder / "decision_variables_short.csv"
        df = read_csv(path, sep=",") if path.is_file() else first
        if "weights" not in df.columns:
            raise KeyError(f"'weights' column missing in {path}")
        w[:, jy] = df["weights"].to_numpy(dtype=float)

    return w, scenario_folders


def fuel_labels_from_folders(scenario_folders: list[str]) -> list[str]:
    fuel_map = {"S1": "Low", "S2": "Mid", "S3": "High"}
    labels: list[str] = []
    for folder in scenario_folders:
        parts = folder.split("_")
        key = parts[1] if len(parts) > 1 else parts[0]
        labels.append(fuel_map.get(key, key))
    return labels

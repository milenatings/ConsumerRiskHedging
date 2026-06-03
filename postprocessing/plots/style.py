"""Seaborn / matplotlib styling shared across figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

SETUP_LABELS: dict[str, str] = {
    "social_planner": "Social planner",
    "eom_only": "EOM only",
}

SETUP_COLORS: dict[str, str] = {
    "social_planner": "#1D4E89",
    "eom_only": "#C1121F",
}

SETUP_MARKERS: dict[str, str] = {
    "social_planner": "o",
    "eom_only": "s",
}

SETUP_HATCHES: dict[str, str] = {
    "social_planner": "",
    "eom_only": "///",
}


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def setup_label(setup_key: str, fallback: str | None = None) -> str:
    return SETUP_LABELS.get(setup_key, fallback or setup_key)


def setup_color(setup_key: str, fallback: str | None = None) -> str:
    return SETUP_COLORS.get(setup_key, fallback or "#4C4C4C")


def setup_marker(setup_key: str, fallback: str | None = None) -> str:
    return SETUP_MARKERS.get(setup_key, fallback or "o")


def setup_hatch(setup_key: str, fallback: str | None = None) -> str:
    return SETUP_HATCHES.get(setup_key, fallback or "")

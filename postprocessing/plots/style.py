"""Seaborn / matplotlib styling shared across figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns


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

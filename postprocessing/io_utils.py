"""CSV and YAML I/O helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


def read_csv(path: Path, *, sep: str = ";") -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_csv(df: pd.DataFrame, path: Path, *, sep: str = ";") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=sep, index=False)
    return path

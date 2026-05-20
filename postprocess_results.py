#!/usr/bin/env python3
"""
Post-process simulation results (plots and accounting tables).

Uses seaborn/matplotlib. Outputs go to Results/<RESULTS_BASE_SUBDIR>/postprocessed/.

Run from project root:
    pip install -r requirements-postprocess.txt
    python postprocess_results.py

Run from Cursor:
    1. Select interpreter: .venv\\Scripts\\python.exe (Command Palette → "Python: Select Interpreter")
    2. Open postprocess_results.py → Run ▷ (top-right) or F5 → "Postprocess results"
    3. Or: Terminal → Run Task… → "Postprocess results"

Environment:
    COPY_ADMM_HOME  — project root if not the script directory
    RESULTS_BASE_SUBDIR — override subfolder under Results/ (default: 9scen)
"""

from __future__ import annotations

import logging
import os
import sys

from postprocessing.config import PostprocessConfig
from postprocessing.runner import _resolve_home_dir, run_all

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> int:
    home = _resolve_home_dir()
    subdir = os.environ.get("RESULTS_BASE_SUBDIR", "9scen")
    cfg = PostprocessConfig(home_dir=home, results_base_subdir=subdir)
    try:
        run_all(cfg)
    except Exception as exc:
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

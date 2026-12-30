"""Where the project keeps its files.

Set FINAGENT_WORKSPACE to a folder to read and write the pipeline's files there. A run with
``--as-of`` uses this to keep its files apart from the latest data.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SAMPLE = DATA / "sample"
AS_OF = DATA / "as_of"
WORKSPACE = Path(os.environ.get("FINAGENT_WORKSPACE") or DATA)

RAW = WORKSPACE / "raw"
PROCESSED = WORKSPACE / "processed" / "processed_data"
CHARTS = WORKSPACE / "processed" / "visualization"

QUANT = WORKSPACE / "quant_outputs"
SIGNALS = QUANT / "signals"
BACKTESTS = QUANT / "backtests"
PORTFOLIO = QUANT / "portfolio"
RISK = QUANT / "risk"

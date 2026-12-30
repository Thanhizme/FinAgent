"""Where the project keeps its files."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

RAW = DATA / "raw"
PROCESSED = DATA / "processed" / "processed_data"
CHARTS = DATA / "processed" / "visualization"
SAMPLE = DATA / "sample"

QUANT = DATA / "quant_outputs"
SIGNALS = QUANT / "signals"
BACKTESTS = QUANT / "backtests"
PORTFOLIO = QUANT / "portfolio"
RISK = QUANT / "risk"

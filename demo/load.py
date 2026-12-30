"""Fetch stocks outside the sample for the public demo.

Runs as its own process, so that the data clients never load into the web server:
``python demo/load.py --tickers JEF --start 2024-06-28 --end 2026-12-29 --out FOLDER``.
Results go through the same processing as every other stock and are written to FOLDER.
"""

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out, ignore_cleanup_errors=True) as folder:
        os.chdir(folder)
        try:
            _load(args, Path(folder))
        finally:
            logging.shutdown()  # Windows cannot delete the folder while the log is open.
            os.chdir(ROOT)


def _load(args: argparse.Namespace, folder: Path) -> None:
    import pandas as pd

    from finagent.pipeline import runner as pipeline
    from finagent.pipeline import collector, processor

    # Keep the user's own workspace untouched when the demo runs on a computer that has one.
    collector.RAW_DATA_DIR = processor.PROCESSED_DATA_DIR = pipeline.PROCESSED_DATA_DIR = folder

    market = "VN" if pipeline._infer_market_from_tickers(args.tickers) == "VN" else "US"
    source = collector.DataCollector(args.tickers, args.start, args.end, "VN" if market == "VN" else "GLOBAL")
    prices = pipeline.usable_prices(source.fetch_stock_prices())
    if not prices:
        return
    source.tickers = list(prices)
    # Statements only need the policy rate, which the sample has: this saves a dozen requests.
    source._macro_df = pd.read_csv(SAMPLE / "macro_processed.csv")
    pipeline.run_processing({
        "prices": prices,
        "fundamental": source.fetch_financial_statements(),
        "benchmark": pd.read_csv(SAMPLE / f"benchmark_{market}_processed.csv"),
        "market": market,
    })
    for ticker in prices:
        # Prices last: a reader that finds them can rely on the statements being in place.
        for suffix in ("_fundamental", ""):
            path = folder / f"{ticker}{suffix}_processed.csv"
            if path.exists():
                os.replace(path, args.out / path.name)


if __name__ == "__main__":
    main()

"""Copy processed tickers into data/sample, the data shown before the first load.

Load the tickers first, then run ``python scripts/build_sample_data.py AAPL MSFT FPT``.
Headlines are left out: publishers do not allow them to be redistributed.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "processed_data"
TARGET = ROOT / "data" / "sample"
INDEX_COLUMNS = ["date", "ticker", "close", "volume"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tickers", nargs="+", type=str.upper)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()

    names = [n for t in args.tickers for n in (t, f"{t}_fundamental")]
    names += ["benchmark_US", "benchmark_VN", "macro"]
    TARGET.mkdir(parents=True, exist_ok=True)
    for old in TARGET.glob("*_processed.csv"):
        old.unlink()
    for name in names:
        path = args.source / f"{name}_processed.csv"
        if not path.exists():
            print(f"Skipped {name}: not loaded")
            continue
        frame = pd.read_csv(path)
        if name.startswith("benchmark"):
            frame = frame[INDEX_COLUMNS]
        frame.to_csv(TARGET / path.name, index=False, float_format="%.7g", lineterminator="\n")
        print(f"Wrote {name}: {len(frame)} rows")


if __name__ == "__main__":
    main()

"""Long price history for the strategy lab, apart from the dashboard's data."""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from datetime import date

import pandas as pd

from finagent import paths

logger = logging.getLogger(__name__)

FOLDER = paths.RAW / "long_history"
UNIVERSES = {
    "US": ("AAPL MSFT JPM V AMGN ELV AMZN TSLA MDLZ KMB LMT GE XOM CVX NEE D PLD LIN GOOGL META").split(),
    "VN": ("VCB BID CTG TCB MBB VHM VIC VRE VNM MSN SSI VND HPG GAS PLX MWG PNJ FPT GVR POW VJC").split(),
}
INDEX = {"US": "^SP500TR"}  # Yahoo has no VN-Index.
# Vietnamese exchanges stop a price after 7% to 15% a day. A larger move is an error in the adjustment
# for a bonus or rights issue, which a backtest would book as a profit or a loss.
VN_LARGEST_MOVE = 0.155


@dataclass(frozen=True)
class History:
    """Daily bars up to some day, adjusted for dividends and splits. One column per ticker.

    A cell is empty on a day without a trade, for example before the stock was listed.
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    index: pd.Series | None = None

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def first(self, days: int) -> History:
        """The first ``days`` sessions only: what was known on the last of them."""
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return History(**{name: None if v is None else v.iloc[:days] for name, v in values.items()})


def from_frames(frames: dict[str, pd.DataFrame], index: pd.DataFrame | None = None) -> History:
    """Line up one table of daily bars per ticker on the days that any of them traded."""
    bars = {t: f.assign(date=pd.to_datetime(f["date"])).drop_duplicates("date").set_index("date").sort_index()
            for t, f in frames.items()}
    panel = {c: pd.DataFrame({t: pd.to_numeric(f[c], errors="coerce") for t, f in bars.items()}).sort_index()
             for c in ("open", "high", "low", "close", "volume")}
    dates = panel["close"].dropna(how="all").index
    line = None
    if index is not None:
        line = index.assign(date=pd.to_datetime(index["date"])).drop_duplicates("date").set_index("date")["close"]
        line = line.sort_index().reindex(dates, method="ffill")
    return History(**{c: v.reindex(dates) for c, v in panel.items()}, index=line)


def wrong_moves(close: pd.Series) -> pd.Series:
    """Daily changes that the price limits of Vietnamese exchanges rule out."""
    change = close.dropna().pct_change()
    return change[change.abs() > VN_LARGEST_MOVE]


def _stored(symbol: str, start: date, end: date) -> pd.DataFrame | None:
    """Bars downloaded today for at least these dates, if any."""
    path = FOLDER / f"{symbol.strip('^')}_{start}_{end}.csv"
    if path.exists() and date.fromtimestamp(path.stat().st_mtime) == date.today():
        return pd.read_csv(path)
    return None


def load(tickers: list[str], market: str, start: date, end: date) -> tuple[History, dict[str, str]]:
    """Return the history of the tickers, and why any of them was left out."""
    from finagent.pipeline.collector import DataCollector

    symbols = {t: f"{t}.VN" if market == "VN" else t for t in tickers}
    wanted = [*symbols.values(), *([INDEX[market]] if market in INDEX else [])]
    frames = {s: f for s in wanted if (f := _stored(s, start, end)) is not None}
    missing = [s for s in wanted if s not in frames]
    if missing:
        FOLDER.mkdir(parents=True, exist_ok=True)
        fresh = DataCollector(tickers, str(start), str(end), market)._download(missing)
        for symbol, frame in fresh.items():
            for old in FOLDER.glob(f"{symbol.strip('^')}_*.csv"):
                old.unlink()  # Adjusted prices change with every dividend, so old files are of no use.
            frame.to_csv(FOLDER / f"{symbol.strip('^')}_{start}_{end}.csv", index=False)
        frames |= fresh

    kept, left_out = {}, {}
    for ticker, symbol in symbols.items():
        if symbol not in frames:
            left_out[ticker] = "no prices found"
            continue
        if market == "VN":
            bars = frames[symbol].assign(date=pd.to_datetime(frames[symbol]["date"]))
            wrong = wrong_moves(bars.set_index("date")["close"])
            if len(wrong):
                left_out[ticker] = (f"wrong price on {wrong.index[0]:%d %b %Y} ({wrong.iloc[0]:+.0%} in a day, "
                                    "more than the exchange allows)")
                continue
        kept[ticker] = frames[symbol]
    if not kept:
        raise ValueError("No usable prices: " + "; ".join(f"{t}: {why}" for t, why in left_out.items()))
    return from_frames(kept, frames.get(INDEX.get(market, ""))), left_out

"""The trend, momentum and risk score of stage 5, unchanged, as one strategy among others."""

import numpy as np
import pandas as pd

from finagent.pipeline.processor import DataProcessor
from finagent.quant.market import History
from finagent.quant.strategies.base import Strategy
from finagent.quant.strategy import QuantStrategy


class MultiFactor(Strategy):
    name = "multi_factor"
    description = "Buy and sell on a score of trend, momentum and risk (stage 5)"

    def weights(self, history: History) -> pd.DataFrame:
        index = history.index
        if index is None:  # The average stock stands in for a missing market index.
            index = (1 + history.close.ffill().pct_change().mean(axis=1).fillna(0)).cumprod()
        market = index.rename("close").rename_axis("date").reset_index()
        held = {t: self._position(history, t, market) for t in history.tickers}
        return pd.DataFrame(held).reindex(history.dates).ffill().fillna(0.0) / len(history.tickers)

    @staticmethod
    def _position(history: History, ticker: str, market: pd.DataFrame) -> pd.Series:
        bars = pd.DataFrame({c: getattr(history, c)[ticker] for c in ("open", "high", "low", "close", "volume")})
        bars = bars.dropna(subset=["close"]).rename_axis("date").reset_index()
        if len(bars) < 30:
            return pd.Series(0.0, history.dates)
        processor = DataProcessor(bars.assign(ticker=ticker, adj_close=bars["close"]), ticker)
        processor.run_pipeline()
        processor.calc_relative_strength(market[market["date"] >= bars["date"].iloc[0]])
        # Stage 5 reads the exported file, which has no roc_12 and stoch_k, so its score leaves them out.
        exported = processor._prepare_export_df(f"{ticker}_processed.csv")
        signals = QuantStrategy(ticker).build_signals(exported)
        # Stage 5 delays its positions by a day. The lab does that itself, so start from the raw signal.
        state = np.select([signals["raw_signal"] == "Buy", signals["raw_signal"] == "Sell"], [1.0, 0.0], np.nan)
        return pd.Series(state, pd.to_datetime(signals["date"])).ffill().fillna(0.0)

"""Hold a stock while its 50-day average is above its 200-day average."""

import pandas as pd

from finagent.quant.market import History
from finagent.quant.strategies.base import Strategy


class MovingAverageCross(Strategy):
    name = "ma_cross"
    description = "Hold each stock while its 50-day average is above its 200-day average"

    fast = 50
    slow = 200

    def weights(self, history: History) -> pd.DataFrame:
        close = history.close.ffill()
        rising = close.rolling(self.fast).mean() > close.rolling(self.slow).mean()
        # Every stock has an equal slice of the capital. Slices not in use stay in cash.
        return rising.astype(float) / len(history.tickers)

"""What a strategy has to provide. Everything else is shared by the lab."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from finagent.quant.market import History


class Strategy(ABC):
    """Turns prices into the share of capital to hold in each stock.

    ``weights`` returns one row per day and one column per ticker. A row uses the closing prices of its own
    day and nothing later. The lab trades on it afterwards, so do not shift it yourself.

    1.0 is all capital in that stock, 0 is none, and a negative weight is a short position. What is left is
    cash. An empty row keeps the positions of the day before.
    """

    name = ""  # Short and unique, used on the command line. A class without one is ignored.
    description = ""
    markets = ("US", "VN")
    method = ""  # Filled in from the name of the folder.

    @abstractmethod
    def weights(self, history: History) -> pd.DataFrame:
        ...


class WalkForward(Strategy):
    """For models that learn from data, such as machine learning.

    The model is trained again every ``refit_every`` sessions. Both methods only receive the past, so the
    model cannot learn from the future. Fix the random seed, or the look-ahead check will fail.
    """

    train_days = 504
    refit_every = 21

    @abstractmethod
    def fit(self, history: History) -> None:
        """Train on everything known so far and keep the model on ``self``."""

    @abstractmethod
    def decide(self, history: History) -> pd.Series:
        """Weights per ticker for the last day of ``history``."""

    def weights(self, history: History) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, history.dates, history.tickers)
        for i in range(self.train_days, len(history.dates) + 1):
            known = history.first(i)
            if (i - self.train_days) % self.refit_every == 0:
                self.fit(known)
            out.iloc[i - 1] = self.decide(known).reindex(history.tickers).fillna(0.0)
        return out

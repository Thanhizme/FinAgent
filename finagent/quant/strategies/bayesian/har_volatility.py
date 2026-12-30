"""Hold less of a stock when a Bayesian model expects larger price swings.

From my project on online Bayesian forecasting with forgetting (method AU-A). For each stock, tomorrow's log
variance is a regression on today, last week and last month (HAR):

    x[t+1] = b0 + b1 x[t] + b2 mean(x[t-4..t-1]) + b3 mean(x[t-20..t-5]) + noise

The coefficients have a Normal-Inverse-Gamma prior, so a new day only adds to a few sums. Multiplying the
old sums by ``forgetting`` first makes the model remember about 1 / (1 - forgetting) days.

Differences from the research version: daily close-to-close returns, no overnight or implied volatility
inputs, and many stocks at once.
"""

import numpy as np
import pandas as pd
from scipy import stats

from finagent.quant.market import History
from finagent.quant.strategies.base import Strategy

FLOOR = 1e-7  # Smallest daily variance, to keep the logarithm finite.
# Middle points of 200 equal slices of the predictive distribution, without the extreme 0.25% on each side.
QUANTILES = (np.arange(200) + 0.5) / 200 * 0.995 + 0.0025


class BayesianVolatility(Strategy):
    name = "bayes_har"
    description = "Hold less when a Bayesian HAR model with forgetting expects higher volatility"
    # The Vietnamese holdout of the research project is still sealed. Results here would open it early.
    markets = ("US",)

    forgetting = 0.995
    prior_variance, a0, b0 = 100.0, 2.0, 1.0
    warm_up = 250  # Days of learning before the first position; they also set the target volatility.
    band = 0.05  # Ignore changes smaller than this share of a stock's slice.

    def weights(self, history: History) -> pd.DataFrame:
        slices = {t: self._share(history, t) for t in history.tickers}
        return pd.DataFrame(slices).reindex(history.dates).ffill().fillna(0.0) / len(history.tickers)

    def _share(self, history: History, ticker: str) -> pd.Series:
        bars = pd.DataFrame({c: getattr(history, c)[ticker] for c in ("high", "low", "close")}).dropna()
        returns = np.log(bars["close"]).diff()
        realised = self.realised_variance(bars)
        forecast = self.forecast(np.log(realised.clip(lower=FLOOR)))
        # Daily ranges understate the variance of returns: correct by what was seen so far.
        forecast *= (returns ** 2).cumsum() / realised.cumsum()
        target = returns.iloc[:self.warm_up + 1].std()
        wanted = (target / np.sqrt(forecast)).clip(upper=1.0).to_numpy()
        held, now = np.zeros(len(wanted)), 0.0
        for i, share in enumerate(wanted):
            if np.isfinite(share) and abs(share - now) > self.band:
                now = share
            held[i] = now
        return pd.Series(held, bars.index)

    @staticmethod
    def realised_variance(bars: pd.DataFrame) -> pd.Series:
        """Garman-Klass variance from the previous close to the close."""
        before = bars["close"].shift(1)
        high, low = bars["high"].combine(before, max), bars["low"].combine(before, min)
        return 0.5 * np.log(high / low) ** 2 - (2 * np.log(2) - 1) * np.log(bars["close"] / before) ** 2

    def forecast(self, x: pd.Series) -> pd.Series:
        """Expected variance of the next day, from what is known at each close."""
        inputs = np.column_stack([np.ones(len(x)), x, x.shift(1).rolling(4).mean(), x.shift(5).rolling(16).mean()])
        values = x.to_numpy()
        k = inputs.shape[1]
        prior = np.eye(k) / self.prior_variance
        zz, zx, xx, n, seen = np.zeros((k, k)), np.zeros(k), 0.0, 0.0, 0
        out = np.full(len(x), np.nan)
        for i in range(1, len(x)):
            z, y = inputs[i - 1], values[i]
            if np.isfinite(z).all() and np.isfinite(y):
                keep = self.forgetting
                zz, zx, xx, n = keep * zz + np.outer(z, z), keep * zx + z * y, keep * xx + y * y, keep * n + 1
                seen += 1
            now = inputs[i]
            if seen < self.warm_up or not np.isfinite(now).all():
                continue
            precision = prior + zz
            solved = np.linalg.solve(precision, np.column_stack([zx, now]))
            mean = solved[:, 0]
            a = self.a0 + n / 2
            b = max(self.b0 + (xx - mean @ precision @ mean) / 2, 1e-12)
            scale = np.sqrt(b / a * (1 + now @ solved[:, 1]))
            out[i] = np.exp(now @ mean + scale * stats.t.ppf(QUANTILES, 2 * a)).mean()
        return pd.Series(out, x.index)

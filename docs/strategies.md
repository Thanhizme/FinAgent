# Strategy lab

The place to write trading strategies and compare them fairly. Every strategy runs on the same stocks, days
and costs, and is checked for look-ahead bias before its result is saved.

## Where things go

```
finagent/quant/
  strategies/              One file per strategy, in the folder of its method
    rules/                 ma_cross.py (the example to copy), multi_factor.py
    ranking/               Planned: momentum, value, low volatility across many stocks
    pairs/                 Planned: long one stock, short a related one
    machine_learning/      Planned: models trained on the past
    bayesian/              har_volatility.py
    base.py                What a strategy has to provide
  market.py                Ten years of prices, checked for errors
  lab.py                   Backtest, look-ahead check, comparison
data/quant_outputs/strategies/<stocks>/<strategy>/    Results, not committed
```

## Run

```bash
python -m finagent.quant list                              # what there is
python -m finagent.quant run                               # everything, on 20 US stocks
python -m finagent.quant run ma_cross bayes_har            # only these
python -m finagent.quant run --market VN
python -m finagent.quant run --tickers KO PEP --start 2020-01-01 --end 2024-12-31
```

Then open the **Strategies** page of the dashboard (`streamlit run web_app.py`). It is only shown on your own
computer, not in the public demo.

| Option | Default | Meaning |
| --- | --- | --- |
| `--market` | `US` | `US` or `VN`. One run covers one market |
| `--tickers` | About 20 large companies | The stocks to trade |
| `--start` | 8 years ago | First day that counts. About two years before it are loaded for learning |
| `--end` | Yesterday | Last day used. Pick a past day to keep later data unseen |
| `--cost` | 15 | Basis points per trade: 10 of fees and 5 of slippage |
| `--delay` | 0 | `0` trades at the close that gave the signal, `1` at the next close |

## Add a strategy

Copy `strategies/rules/ma_cross.py` into the folder of its method and change the name and `weights`. There is
no list to update. This one holds the three stocks that rose most over six months:

```python
class Momentum(Strategy):
    name = "momentum"
    description = "Hold the three stocks that rose most over six months"

    def weights(self, history):
        growth = history.close.ffill().pct_change(126)
        return (growth.rank(axis=1, ascending=False) <= 3) / 3
```

`weights` returns one row per day and one column per ticker: the share of capital wanted after that day's close.

- `1.0` is all capital, `0` none, and a negative number a short position. The rest is cash.
- Do not shift the weights. The lab trades after the decision.
- An empty (`NaN`) row keeps the positions of the day before.
- `history` has `open`, `high`, `low`, `close` and `volume` tables, and `index` for the S&P 500.

**Pairs:** return `+0.5` for one stock and `-0.5` for the other. Estimate the hedge ratio on a rolling window,
never on the whole history.

**Machine learning:** start from `WalkForward` and write two methods. `fit(history)` trains the model and
`decide(history)` returns today's weights. Both only ever receive the past, and the lab trains again every
21 sessions. Fix the random seed.

## How results stay fair

- **Look-ahead check.** Each strategy also runs on the first 55%, 75% and 95% of the history. If an earlier
  decision changes, it used the future, and the result is not saved.
- **Same conditions.** Results with other stocks, costs or start dates are left out of the comparison.
- **Real trading costs.** Fees, slippage and 1% a year for borrowing shorted stock. Positions drift with
  prices and are only traded when the wanted weights change.
- **References.** Holding all stocks in equal parts, and the S&P 500 with dividends.
- **Wrong prices.** A Vietnamese stock with a daily move that the exchange does not allow is left out, with
  the date. Yahoo sometimes adjusts bonus and rights issues wrongly.

What the numbers cannot tell:

- The default stocks are large companies of today. Those that failed are missing, which flatters every result.
- Trying many strategies and keeping the best one finds luck as well as skill. Settle the design on data up to
  an earlier `--end`, then test the later years once.
- Vietnamese stocks cannot be sold short in practice.
- Cash earns nothing, and Sharpe is before any risk-free rate.

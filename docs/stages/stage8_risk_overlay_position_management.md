# Stage 8 - Risk Overlay and Position Management (`risk_manager.py`)

## Objective

Reduce the exposure of the Stage 7 portfolios when risk rises, and hold the rest in cash.
Three rules are applied on top of the portfolio weights:

1. **Volatility target**: hold less when recent volatility is above the target.
2. **Drawdown control**: halve the exposure in a moderate drawdown, and leave the market in a deep one.
3. **Asset cap**: limit the weight of any single asset.

Outputs are saved to:

- `data/quant_outputs/risk/<STRATEGY>_risk_overlay.csv`
- `data/quant_outputs/risk/<STRATEGY>_risk_metrics.csv`

---

## Data Flow

```text
data/quant_outputs/portfolio/<STRATEGY>_equity.csv
data/quant_outputs/portfolio/<STRATEGY>_weights.csv
        |
        v
[RiskManager]
        |
        +- load_portfolio_equity()   -> daily asset and portfolio returns
        +- load_portfolio_weights()  -> static weights from Stage 7
        |
        +- apply_risk_overlays()     -> scales, capped weights, cash, costs, equity
        +- compute_risk_metrics()    -> performance after the overlay
        +- save_outputs()            -> CSV artifacts
        |
        v
data/quant_outputs/risk/<STRATEGY>_*.csv
```

---

## Input Schema

| File | Columns used |
|---|---|
| `<STRATEGY>_equity.csv` | `date`, one return column per ticker, `portfolio_return` (or `portfolio_return_gross`), `portfolio_drawdown` |
| `<STRATEGY>_weights.csv` | One row, one column per ticker |

If `portfolio_drawdown` is missing, it is rebuilt from the portfolio returns.

---

## Risk Rules

### 1. Volatility scale

$$s_{vol}(t) = \text{clip}\left(\frac{\sigma_{target}}{\sigma_{20}(t)},\ e_{min},\ e_{max}\right)$$

$\sigma_{20}(t)$ is the 20-day standard deviation of portfolio returns, annualised with $\sqrt{252}$.
The scale is 1 until 10 sessions are available. With the default maximum of 1, the rule only
reduces exposure and never borrows.

### 2. Drawdown scale

| Portfolio drawdown | Scale |
|---|---|
| Above -10% | 1.0 |
| -10% or below | 0.5 |
| -15% or below | 0.0 (all cash) |

The drawdown is that of the Stage 7 portfolio, not of the portfolio after the overlay. Exposure
therefore returns when the original portfolio recovers.

### 3. Final weights

$$s(t) = \text{clip}\left(s_{vol}(t) \cdot s_{dd}(t),\ e_{min},\ e_{max}\right)$$

$$w_i(t) = \min\left(w_i \cdot s(t),\ w_{cap}\right), \qquad w_{cash}(t) = 1 - \sum_i w_i(t)$$

Stage 7 weights are first normalised to sum to 1. Weight removed by the cap goes to cash and is
not given to the other assets, so a concentrated portfolio such as Max Sharpe can hold a large
cash share even when both scales are 1.

---

## Return and Cost Calculation

$$r_{gross}(t) = \sum_i w_i(t) \cdot r_i(t)$$

$$\text{turnover}(t) = \left|\sum_i w_i(t) - \sum_i w_i(t-1)\right|, \qquad r(t) = r_{gross}(t) - \text{turnover}(t) \cdot c$$

The cost $c$ is 5 basis points by default. The first day pays for opening the position. Cash earns nothing.

---

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `initial_capital` | 100,000 | Starting equity |
| `target_vol` | 0.15 | Annual volatility target |
| `vol_lookback` | 20 | Sessions in the volatility window |
| `min_exposure`, `max_leverage` | 0.0, 1.0 | Limits of the exposure scale |
| `drawdown_soft`, `drawdown_hard` | -0.10, -0.15 | Drawdown thresholds |
| `soft_exposure` | 0.50 | Scale between the two thresholds |
| `asset_cap` | 0.35 | Largest weight of one asset |
| `transaction_cost_bps` | 5.0 | Cost per unit of turnover |

---

## Output Files

1. **{strategy}_risk_overlay.csv**: the Stage 7 columns plus `risk_weight_<TICKER>`, `vol_scale`,
   `drawdown_scale`, `gross_scale`, `risky_weight`, `cash_weight`, `risk_turnover`, `risk_cost`,
   `risk_return_gross`, `risk_return`, `risk_equity` and `risk_drawdown`.
2. **{strategy}_risk_metrics.csv**: one row with total return, CAGR, volatility (daily), Sharpe, Sortino,
   maximum drawdown, win rate, average risky and cash weights, turnover events and total cost.

---

## Running the Risk Overlay

It runs at the end of `python main.py` unless `--skip-quant` is given. To run it alone on existing
Stage 7 files, from the repository root:

```bash
python -m finagent.quant.risk_manager
```

---

## Validation Checklist

1. `risky_weight + cash_weight` equals 1 on every row.
2. No `risk_weight_<TICKER>` is above `asset_cap`.
3. `gross_scale` stays between `min_exposure` and `max_leverage`.
4. `gross_scale` is 0 on days when `portfolio_drawdown` is at or below `drawdown_hard`, with the default limits.

---

## Known Limitations

- **Same-day information.** The scale for a day uses that day's return and drawdown, which are only known
  after the close. Results are therefore optimistic. Shifting the scale by one session would remove this bias.
- **Net turnover.** Turnover is measured on the total risky weight, so trades between assets are not charged.
- **Portfolio-level control.** There is no stop-loss or trailing stop on individual positions.

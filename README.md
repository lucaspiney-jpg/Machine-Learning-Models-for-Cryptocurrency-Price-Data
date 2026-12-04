# Machine Learning Models for Cryptocurrency Price Data

Can the last few minutes of Bitcoin trading predict the next minute, and is that worth trading once fees are included?

## What it does

1. **Data:** downloads three months of raw BTC/USDT trades from [Binance's public data site](https://data.binance.vision) (1 Aug to 31 Oct 2026, about 1.9 GB).
2. **Bars:** a Polars pipeline turns the trades into 132,480 one-minute bars (OHLC, volume, VWAP, trade count, buy/sell imbalance).
3. **Features:** log return, order-flow imbalance, relative volume and high-low range, looking back over 1, 5, 15, 30 or 60 bars.
4. **Models:** linear models in PyTorch with Xavier initialisation, fitted with L-BFGS. 15 feature/lookback combinations, split by date into 60% train, 20% validation and 20% test.
5. **Backtest:** long if the prediction is positive, short if negative, holding for one minute. Scored on win rate, annualised Sharpe, max drawdown and return at fees from 0 to 10 bps per side.

## Results

The best model on validation used **returns + order-flow imbalance over the last 15 bars**.

| Period | Win rate | Sharpe | Max drawdown | Return |
|---|---|---|---|---|
| Validation (25 Sep to 13 Oct) | 52.8% | 24.4 | -2.7% | +45.8% |
| Test (13 Oct to 31 Oct) | 50.9% | 7.4 | -6.3% | +13.6% |
| Buy and hold (test) | | | | -7.3% |

Results on the test period with fees included:

| Fee per side | Sharpe | Return |
|---|---|---|
| 0 bps | 7.4 | +13.6% |
| 1 bp | -120 | -88.7% |
| 2.5 bps | -283 | -99.6% |
| 5 bps | -450 | -100% |
| 10 bps (Binance standard) | -569 | -100% |

- **Fees destroy the strategy.** It changes position about 23,000 times in 18 days, so even a 1 bp fee outweighs the edge.
- **Trading only on strong signals doesn't help.** Requiring a bigger prediction reduces trading, but the edge shrinks too, and every threshold still loses money after fees.
- **Most lags add nothing.** The only clear effect is the previous minute's buy/sell imbalance. Longer lookbacks overfit (higher train Sharpe, worse validation).
- **The predictions are weak.** Test R² is -0.0008: the model gets the direction right slightly more often than chance, but it can't predict how big the move will be.

## Running it

```
pip install polars torch numpy matplotlib requests
```

Open `Machine Learning Models for Cryptocurrency Price Data.ipynb` and run all cells. The first run downloads the data into `data/raw` and saves the bars to `data/` (a few minutes). After that, a full run takes about 20 seconds.

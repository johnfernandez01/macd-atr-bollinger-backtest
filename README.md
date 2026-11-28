# MACD + Bollinger Squeeze + ATR Stop: Backtest Demo

A small, reproducible Python backtest of a classic technical setup on **public daily price data** (Yahoo Finance via `yfinance`, split/dividend adjusted). It is a demo of how I audit and test an indicator scanner. It is not trading advice and it is not a client project.

## The rule being tested (long-only, daily bars)

| Part | Rule |
|---|---|
| Entry signal | MACD(12,26,9) histogram crosses above 0, **and** Bollinger(20,2) width is in the lowest 25% of its last 120 days, **and** close > SMA(100) |
| Fill | Next day's open (the signal uses the close, so there is no look-ahead) |
| Exit | Close below a ratcheting stop of 2 x ATR(14), or after 20 trading days; fills at the next open |
| Costs | 5 bps per side |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python backtest.py            # uses cached CSVs in data/, downloads if missing
```

Outputs land in `output/` (`trades.csv`, `summary.csv`, `baseline.txt`) and charts in `screenshots/`.

## Result (SPY, AAPL, MSFT, JPM, XOM, NVDA, Jan 2015 to Nov 2026 data)

- 188 trades, 49% win rate, average trade +1.46%, profit factor 1.85.
- A **random-entry baseline** (same tickers, same hold lengths, 300 runs) averages +1.36%. The signal's average beat 60% of the random runs.

**Honest read:** the rule made money, but mostly because these stocks went up over the period. Its average trade is not clearly better than entering at random, so there is no evidence of edge here. Finding that out before trusting a scanner is the point of the exercise. Next steps I would take on a real engagement: more tickers, out-of-sample splits, and testing the score against forward volatility expansion.

## Files

- `backtest.py`: indicators, signal, trade simulation, summary and charts
- `data/`: cached daily OHLCV so reruns give identical numbers
- `output/`: trade log, per-ticker summary, baseline comparison
- `screenshots/AAPL-signals.png`: price with Bollinger bands, entries/exits, MACD, ATR and squeeze percentile
- `screenshots/results-summary.png`: average return by ticker and signal vs random baseline

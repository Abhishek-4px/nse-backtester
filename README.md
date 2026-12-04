# NSE backtester

A small vectorised backtester for Indian equities (NIFTY 50 plus RELIANCE, TCS, HDFCBANK, INFY, daily since 2015). About 50 lines of engine. I built it to practise the unglamorous part of backtesting: making sure the numbers can be trusted. It is not a trading system and the results are not a recommendation.

## What it gets right

- **No lookahead.** A position decided at today's close only earns tomorrow's return (`p = pos.shift(lag)` in `engine.py`). `test_engine.py` proves the check works: a "cheat" strategy that peeks at the same bar's return shows a Sharpe of 9.5 without the shift and loses money (CAGR -15.6%) with it.
- **Costs.** 5 bps commission plus 5 bps slippage per unit of turnover. A test checks higher costs lower returns.
- **Walk-forward.** Parameters (SMA fast/slow, 9-combo grid) are picked on a trailing 3 years and applied to the next unseen year; only the out-of-sample returns are stitched together.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python test_engine.py   # assert checks, prints ALL TESTS PASSED
.venv/bin/python run.py           # metrics table, equity_curve.png, results.json
```

First run downloads prices with yfinance into `data/`. If the download fails it falls back to synthetic data and prints a loud banner.

## Results (real data, saved in `results.json`)

| | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|
| NIFTY buy & hold (full period) | 9.86% | 16.15% | 0.66 | -38.4% |
| NIFTY SMA(50/200), full period | 3.12% | 11.58% | 0.32 | -42.4% |
| 4-stock equal-weight buy & hold | 14.03% | 17.76% | 0.83 | -34.9% |
| Momentum 12-1, top 2 of 4 | 9.31% | 19.67% | 0.55 | -51.0% |
| NIFTY SMA walk-forward, out-of-sample | 8.24% | 11.05% | 0.77 | -14.9% |
| NIFTY buy & hold, same out-of-sample dates | 9.91% | 16.92% | 0.64 | -38.4% |

The trend rule does not beat buy and hold on return. Out of sample it gives up about 1.7 points of CAGR, cuts max drawdown from -38% to -15% and ends with a slightly higher Sharpe (0.77 vs 0.64). That is the whole finding.

![walk-forward equity curve](equity_curve.png)

## Limits

- Four stocks and one index is a tiny sample. The momentum rank over four names is a demo, not a cross-sectional test.
- Survivorship bias: the four stocks are ones that are still large today.
- Long/flat only, no shorting, no taxes (STT and stamp duty are only approximated by the flat bps), fills at the next close.
- yfinance data is unofficial and can have gaps.
- Full-period rows use fixed untuned parameters but are still judged with hindsight. Trust the walk-forward rows more, and remember that trying many ideas and keeping the best one inflates any result.

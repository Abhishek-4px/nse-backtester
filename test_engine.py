import numpy as np, pandas as pd
from data import synthetic
from engine import backtest, metrics, sma_pos, momentum_pos, walk_forward

px = synthetic(seed=1)["^NSEI"]
ret = px.pct_change().fillna(0.0)

# 1. Lookahead: "buy if the return of THIS bar is positive" needs data that doesn't exist at decision time.
cheat = (ret > 0).astype(float)
sh = lambda lag: metrics(*backtest(ret, cheat, lag=lag))
unshifted, shifted = sh(0), sh(1)
for label, m in (("Cheat, no protection  ", unshifted), ("Cheat, engine's shift ", shifted)):
    print(f"{label}: CAGR {float(m['CAGR %']):7.1f}%   Sharpe {float(m['Sharpe']):5.2f}")
assert unshifted["CAGR %"] > 100 and unshifted["Sharpe"] > 5   # absurd -> proves the test can detect peeking
assert shifted["Sharpe"] < 1.5 and shifted["CAGR %"] < 40        # engine's shift removes the edge

# 2. Costs: same signal, higher costs -> lower return
sig = sma_pos(px, 20, 100)
c0 = metrics(*backtest(ret, sig, 0, 0))["CAGR %"]; c1 = metrics(*backtest(ret, sig, 25, 25))["CAGR %"]
assert c1 < c0, (c0, c1)

# 3. Shift sanity: a position set at t must not earn bar t's return
r = pd.Series([0.0, 0.10, 0.0]); p = pd.Series([0.0, 1.0, 1.0])
net, _, _ = backtest(r, p, 0, 0); assert net.tolist() == [0.0, 0.0, 0.0]
r2 = pd.Series([0.0, 0.0, 0.10]); assert backtest(r2, p, 0, 0)[0].iloc[2] == 0.10

# 4. Momentum weights: <=2 names, sum 1 when invested, changes only on month-ends
stocks = synthetic(seed=2).drop(columns="^NSEI")
w = momentum_pos(stocks)
assert (w.sum(axis=1).round(9).isin([0, 1])).all() and (w.gt(0).sum(axis=1) <= 2).all()
ch = w.diff().abs().sum(axis=1) > 0
assert (stocks.index[ch].to_series().groupby(stocks.index[ch].to_period("M")).count() <= 1).all()

# 5. Walk-forward OOS never overlaps the first 3 training years
(wf, _, _), picks = walk_forward(px)
assert wf.index[0] == px.index[756] and wf.index.is_unique
print("ALL TESTS PASSED")

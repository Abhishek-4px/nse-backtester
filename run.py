import json, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load
from engine import backtest, metrics, sma_pos, momentum_pos, walk_forward

px, label = load()
print(f"\nDATA: {label}\n{px.index[0].date()} -> {px.index[-1].date()}, {len(px)} days\n")
ret = px.pct_change().fillna(0.0)
nifty, stocks = px["^NSEI"], px.drop(columns="^NSEI")
sr = stocks.pct_change().fillna(0.0)
one = lambda r, p: backtest(r, p)

rows, curves = {}, {}
def add(name, res):
    rows[name] = metrics(*res); curves[name] = (1 + res[0]).cumprod()

add("NIFTY SMA(50/200), full-sample", one(ret["^NSEI"], sma_pos(nifty, 50, 200)))
add("NIFTY buy&hold (full)", backtest(ret["^NSEI"], pd.Series(1.0, index=px.index)))
add("Momentum 12-1 top2/4, full-sample", one(sr, momentum_pos(stocks)))
add("4-stock equal-wt buy&hold (full)", backtest(sr, pd.DataFrame(0.25, index=px.index, columns=stocks.columns)))
wf, picks = walk_forward(nifty)
add("NIFTY SMA walk-forward OOS", wf)
bh = ret["^NSEI"].loc[wf[0].index]
add("NIFTY buy&hold (same OOS dates)", backtest(bh, pd.Series(1.0, index=bh.index)))

t = pd.DataFrame(rows).T
print("Costs: 5 bps + 5 bps slippage per unit turnover. Sharpe rf=0.\n")
print(t.to_string())
print(f"\nWalk-forward picks (date: fast,slow): {picks}")
print(f"OOS period: {wf[0].index[0].date()} -> {wf[0].index[-1].date()}  (full-sample rows are in-sample: params were NOT tuned, but the period is hindsight)")
if label.startswith("SYN"): print("\n!!! SYNTHETIC DATA - these numbers mean nothing about Indian markets !!!")

json.dump({"data": label, "metrics": rows, "walk_forward_picks": picks}, open("results.json", "w"), indent=1)
plt.figure(figsize=(10, 5))
for n in ["NIFTY SMA walk-forward OOS", "NIFTY buy&hold (same OOS dates)"]:
    c = curves[n]; plt.plot(c / c.iloc[0], label=n)
plt.title(f"Walk-forward out-of-sample, growth of 1 | {label.split(' (')[0]} data"); plt.legend(); plt.grid(alpha=.3)
plt.savefig("equity_curve.png", dpi=120, bbox_inches="tight")

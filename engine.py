"""Vectorized backtester. position[t] is decided with data up to close t and earns the return of bar t+1."""
import numpy as np, pandas as pd

def backtest(ret, pos, cost_bps=5, slip_bps=5, lag=1):
    """ret: asset returns (Series/DataFrame); pos: target weights, same shape.
    lag=1 is the honest engine; lag=0 exists ONLY so tests can show what lookahead looks like.
    Net return = sum(pos_eff * ret) - turnover * (cost+slip)/1e4."""
    p = pos.shift(lag).fillna(0.0)
    gross = (p * ret).sum(axis=1) if p.ndim > 1 else p * ret
    turn = p.diff().abs().fillna(p.abs())          # entering from flat counts as turnover
    turn = turn.sum(axis=1) if turn.ndim > 1 else turn
    net = gross - turn * (cost_bps + slip_bps) / 1e4
    return net, turn, (p.abs().sum(axis=1) if p.ndim > 1 else p.abs())

def metrics(net, turn, exposure, ppy=252):
    eq = (1 + net).cumprod()
    yrs = len(net) / ppy
    vol = net.std() * np.sqrt(ppy)
    inm = exposure > 0
    return {
        "CAGR %": round(100 * (eq.iloc[-1] ** (1 / yrs) - 1), 2),
        "Vol %": round(100 * vol, 2),
        "Sharpe": round(net.mean() * ppy / vol, 2) if vol > 0 else 0.0,
        "MaxDD %": round(100 * (eq / eq.cummax() - 1).min(), 2),
        "Turnover/yr": round(turn.sum() / yrs, 2),
        "Hit %": round(100 * (net[inm] > 0).mean(), 1) if inm.any() else 0.0,
    }

def sma_pos(px, fast, slow):
    """Long when fast SMA > slow SMA, else flat. Uses only closes up to t."""
    return (px.rolling(fast).mean() > px.rolling(slow).mean()).astype(float)

def momentum_pos(px, top=2):
    """12-1 momentum: return from t-252 to t-21. At each month-end go equal-weight long the top N, hold to next month-end."""
    mom = px.shift(21) / px.shift(252) - 1
    w = (mom.rank(axis=1, ascending=False) <= top).astype(float) / top
    w = w.where(mom.notna().all(axis=1), 0.0)       # flat until 12 months of history exist
    me = px.index.to_series().groupby(px.index.to_period("M")).transform("max")
    return w[px.index == me.values].reindex(px.index).ffill().fillna(0.0)

GRID = [(f, s) for f in (10, 20, 50) for s in (100, 150, 200)]

def walk_forward(px, cost_bps=5, slip_bps=5, train=756, test=252):
    """Pick best-Sharpe (fast, slow) on the trailing 3y, apply to next 1y, stitch OOS returns.
    Positions use only past closes, so computing them on the full series and slicing is leak-free."""
    ret = px.pct_change().fillna(0.0)
    res = {g: backtest(ret, sma_pos(px, *g), cost_bps, slip_bps) for g in GRID}
    nets = {g: r[0] for g, r in res.items()}
    out, picks = [[], [], []], []
    for a in range(0, len(px) - train, test):
        tr, te = slice(a, a + train), slice(a + train, a + train + test)
        best = max(GRID, key=lambda g: nets[g].iloc[tr].mean() / (nets[g].iloc[tr].std() + 1e-12))
        for o, x in zip(out, res[best]): o.append(x.iloc[te])
        picks.append((str(px.index[a + train].date()), best))
    return tuple(pd.concat(o) for o in out), picks

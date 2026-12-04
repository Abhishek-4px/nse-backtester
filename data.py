"""Daily closes for NIFTY 50 + 4 stocks. Real via yfinance (cached in data/); loud synthetic fallback."""
import os, numpy as np, pandas as pd

TICKERS = ["^NSEI", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"]
START = "2015-01-01"

def synthetic(seed=0, end="2026-11-01"):
    idx = pd.bdate_range(START, end)
    rng = np.random.default_rng(seed)
    r = rng.normal(0.10 / 252, 0.22 / np.sqrt(252), (len(idx), len(TICKERS)))  # GBM log-returns
    return pd.DataFrame(100 * np.exp(r.cumsum(0)), index=idx, columns=TICKERS)

def _fetch(t):
    f = f"data/{t.replace('^', '')}.csv"
    if os.path.exists(f):
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    import yfinance as yf
    d = yf.download(t, start=START, auto_adjust=True, progress=False)["Close"]
    s = d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d
    s = s.dropna()
    if len(s) < 1000:
        raise RuntimeError(f"{t}: only {len(s)} rows")
    os.makedirs("data", exist_ok=True)
    s.rename(t).to_csv(f)
    return s

def load():
    """Returns (prices DataFrame, label)."""
    try:
        px = pd.concat({t: _fetch(t) for t in TICKERS}, axis=1).ffill().dropna()
        return px, "REAL (yfinance, split/dividend-adjusted closes)"
    except Exception as e:
        print("!" * 70, f"\n!!! DOWNLOAD FAILED ({e})\n!!! USING SYNTHETIC GBM DATA - NOT REAL MARKET DATA\n" + "!" * 70)
        return synthetic(), "SYNTHETIC (geometric Brownian motion) - NOT REAL"

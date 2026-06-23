# Algorithmic Trading Backtester

A local Streamlit dashboard for Python strategy backtesting with real OHLCV data.

## Run on Windows

```powershell
cd "C:\Users\ritik\OneDrive\Documents\New project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL Streamlit prints, usually:

```text
http://localhost:8501
```

## Data Sources

- `Auto` uses CCXT for crypto pairs like `BTCUSDT` and Yahoo Finance for symbols like `XAUUSD`.
- `CCXT` defaults to Binance and expects symbols such as `BTCUSDT`, `ETHUSDT`, or `BTC/USDT`.
- `Yahoo Finance` maps `XAUUSD` to `XAUUSD=X`. It also maps `BTCUSDT` to `BTC-USD`.

Yahoo Finance intraday data has lookback limits, so the app caps short intraday requests when needed.

## Custom Strategy

Select `Custom Strategy Hook` in the sidebar, then edit:

```text
custom_strategy.py
```

Your function must return a DataFrame with:

```python
df["signal"] = 1   # long entry
df["signal"] = -1  # short entry
df["signal"] = 0   # hold
```

The backtester handles leverage, fees, stop loss, take profit, trade logging, equity curve, and dashboard metrics.

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Literal

import pandas as pd


DataSource = Literal["Auto", "CCXT", "Yahoo Finance"]


YAHOO_SYMBOL_MAP = {
    "XAUUSD": "XAUUSD=X",
    "XAU/USD": "XAUUSD=X",
    "GOLD": "GC=F",
    "GC": "GC=F",
    "BTCUSDT": "BTC-USD",
    "BTC/USDT": "BTC-USD",
    "ETHUSDT": "ETH-USD",
    "ETH/USDT": "ETH-USD",
}


def fetch_market_data(
    asset: str,
    timeframe: str,
    source: DataSource,
    exchange_id: str,
    lookback_days: int,
) -> pd.DataFrame:
    """Fetch historical OHLCV data and return Open/High/Low/Close/Volume columns."""
    clean_asset = asset.strip().upper()
    if not clean_asset:
        raise ValueError("Asset is required.")

    resolved_source = resolve_source(clean_asset, source)
    if resolved_source == "CCXT":
        return fetch_ccxt_ohlcv(clean_asset, timeframe, exchange_id, lookback_days)
    return fetch_yfinance_ohlcv(clean_asset, timeframe, lookback_days)


def resolve_source(asset: str, source: DataSource) -> str:
    if source != "Auto":
        return source
    if "XAU" in asset or asset in {"GOLD", "GC", "GC=F"}:
        return "Yahoo Finance"
    if looks_like_crypto_pair(asset):
        return "CCXT"
    return "Yahoo Finance"


def looks_like_crypto_pair(asset: str) -> bool:
    compact = asset.replace("/", "").replace("-", "")
    quote_assets = ("USDT", "USDC", "BUSD", "USD", "BTC", "ETH")
    return any(compact.endswith(quote) and len(compact) > len(quote) for quote in quote_assets)


def fetch_yfinance_ohlcv(asset: str, timeframe: str, lookback_days: int) -> pd.DataFrame:
    import yfinance as yf

    symbol = normalize_yahoo_symbol(asset)
    yf_interval = "1h" if timeframe == "4h" else timeframe
    capped_days = cap_yfinance_lookback(yf_interval, lookback_days)
    period = f"{capped_days}d"

    raw = yf.download(
        symbol,
        period=period,
        interval=yf_interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if raw.empty:
        raise ValueError(
            f"No Yahoo Finance data returned for {asset} ({symbol}) on {timeframe}."
        )

    df = normalize_ohlcv_frame(raw)
    if timeframe == "4h":
        df = resample_ohlcv(df, "4h")
    return df


def fetch_ccxt_ohlcv(
    asset: str,
    timeframe: str,
    exchange_id: str,
    lookback_days: int,
) -> pd.DataFrame:
    import ccxt

    if not hasattr(ccxt, exchange_id):
        raise ValueError(f"CCXT exchange '{exchange_id}' is not available.")

    exchange_class = getattr(ccxt, exchange_id)
    exchange = exchange_class({"enableRateLimit": True})
    if not exchange.has.get("fetchOHLCV"):
        raise ValueError(f"{exchange_id} does not support OHLCV fetching through CCXT.")

    symbol = normalize_ccxt_symbol(asset)
    exchange.load_markets()
    if symbol not in exchange.markets:
        raise ValueError(f"{symbol} is not listed on {exchange_id}.")

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    since = now_ms - int(lookback_days) * 24 * 60 * 60 * 1000
    rows: list[list[float]] = []
    limit = 1000

    while since < now_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
        if not batch:
            break

        rows.extend(batch)
        last_ts = int(batch[-1][0])
        next_since = last_ts + 1
        if next_since <= since or len(batch) < limit:
            break

        since = next_since
        time.sleep(max(exchange.rateLimit, 50) / 1000)

    if not rows:
        raise ValueError(f"No CCXT data returned for {symbol} on {exchange_id}.")

    df = pd.DataFrame(
        rows,
        columns=["Time", "Open", "High", "Low", "Close", "Volume"],
    )
    df["Time"] = pd.to_datetime(df["Time"], unit="ms", utc=True).dt.tz_convert(None)
    df = df.set_index("Time")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def normalize_yahoo_symbol(asset: str) -> str:
    if asset in YAHOO_SYMBOL_MAP:
        return YAHOO_SYMBOL_MAP[asset]
    if asset.endswith("USDT") and len(asset) > 4:
        return f"{asset[:-4]}-USD"
    if "/" in asset:
        base, quote = asset.split("/", 1)
        if quote in {"USDT", "USD"}:
            return f"{base}-USD"
    return asset


def normalize_ccxt_symbol(asset: str) -> str:
    normalized = asset.replace("-", "/").upper()
    if "/" in normalized:
        return normalized

    quote_assets = ("USDT", "USDC", "BUSD", "USD", "BTC", "ETH")
    for quote in quote_assets:
        if normalized.endswith(quote) and len(normalized) > len(quote):
            return f"{normalized[:-len(quote)]}/{quote}"
    return normalized


def cap_yfinance_lookback(interval: str, requested_days: int) -> int:
    if interval in {"1m", "2m", "5m", "15m", "30m"}:
        return max(1, min(int(requested_days), 59))
    if interval in {"60m", "90m", "1h"}:
        return max(1, min(int(requested_days), 729))
    return max(1, int(requested_days))


def normalize_ohlcv_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)

    frame.columns = [str(col).strip().title() for col in frame.columns]
    required = ["Open", "High", "Low", "Close"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"Downloaded data is missing columns: {', '.join(missing)}")

    if "Volume" not in frame.columns:
        frame["Volume"] = 0.0

    df = frame[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert(None)

    df = df[~df.index.duplicated(keep="last")].sort_index()
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    resampled = df.resample(rule, label="right", closed="right").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    return resampled.dropna(subset=["Open", "High", "Low", "Close"])

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd


STRATEGY_OPTIONS = [
    "EMA Crossover",
    "RSI Mean Reversion",
    "Bollinger Breakout",
    "Custom Strategy Hook",
]


def generate_signals(
    price_data: pd.DataFrame,
    strategy_type: str,
    params: dict[str, Any],
) -> pd.DataFrame:
    df = price_data.copy()
    df["signal"] = 0

    if strategy_type == "EMA Crossover":
        df = ema_crossover(df, params)
    elif strategy_type == "RSI Mean Reversion":
        df = rsi_mean_reversion(df, params)
    elif strategy_type == "Bollinger Breakout":
        df = bollinger_breakout(df, params)
    elif strategy_type == "Custom Strategy Hook":
        df = custom_strategy_hook(df, params)
    else:
        raise ValueError(f"Unknown strategy type: {strategy_type}")

    df["signal"] = sanitize_signal(df["signal"])
    df["signal_label"] = np.select(
        [df["signal"] == 1, df["signal"] == -1],
        ["Long", "Short"],
        default="Hold",
    )
    return df


def ema_crossover(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    fast_len = int(params.get("ema_fast", 21))
    slow_len = int(params.get("ema_slow", 55))
    if fast_len >= slow_len:
        slow_len = fast_len + 1

    df["ema_fast"] = ema(df["Close"], fast_len)
    df["ema_slow"] = ema(df["Close"], slow_len)

    long_cross = (df["ema_fast"] > df["ema_slow"]) & (
        df["ema_fast"].shift(1) <= df["ema_slow"].shift(1)
    )
    short_cross = (df["ema_fast"] < df["ema_slow"]) & (
        df["ema_fast"].shift(1) >= df["ema_slow"].shift(1)
    )
    df.loc[long_cross, "signal"] = 1
    df.loc[short_cross, "signal"] = -1
    return df


def rsi_mean_reversion(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    length = int(params.get("rsi_length", 14))
    oversold = float(params.get("rsi_oversold", 30))
    overbought = float(params.get("rsi_overbought", 70))

    df["rsi"] = rsi(df["Close"], length)
    long_signal = (df["rsi"] > oversold) & (df["rsi"].shift(1) <= oversold)
    short_signal = (df["rsi"] < overbought) & (df["rsi"].shift(1) >= overbought)

    df.loc[long_signal, "signal"] = 1
    df.loc[short_signal, "signal"] = -1
    return df


def bollinger_breakout(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    length = int(params.get("bb_length", 20))
    std_mult = float(params.get("bb_std", 2.0))

    basis = df["Close"].rolling(length).mean()
    deviation = df["Close"].rolling(length).std(ddof=0)
    df["bb_basis"] = basis
    df["bb_upper"] = basis + deviation * std_mult
    df["bb_lower"] = basis - deviation * std_mult

    long_break = (df["Close"] > df["bb_upper"]) & (
        df["Close"].shift(1) <= df["bb_upper"].shift(1)
    )
    short_break = (df["Close"] < df["bb_lower"]) & (
        df["Close"].shift(1) >= df["bb_lower"].shift(1)
    )
    df.loc[long_break, "signal"] = 1
    df.loc[short_break, "signal"] = -1
    return df


def custom_strategy_hook(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    importlib.invalidate_caches()
    module = importlib.import_module("custom_strategy")
    module = importlib.reload(module)

    if not hasattr(module, "generate_signals"):
        raise ValueError("custom_strategy.py must define generate_signals(df, params).")

    result = module.generate_signals(df.copy(), params.copy())
    if not isinstance(result, pd.DataFrame):
        raise ValueError("Custom strategy must return a pandas DataFrame.")
    if "signal" not in result.columns:
        raise ValueError("Custom strategy output must include a 'signal' column.")
    return result


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=max(1, int(length)), adjust=False).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def sanitize_signal(signal: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(signal, errors="coerce").fillna(0)
    return numeric.clip(lower=-1, upper=1).round().astype(int)

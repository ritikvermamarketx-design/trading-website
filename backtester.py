from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    leverage: float = 1.0
    exchange_fee_pct: float = 0.04
    stop_loss_pct: float = 1.0
    take_profit_pct: float = 2.0


def run_backtest(signal_data: pd.DataFrame, config: BacktestConfig) -> dict:
    required = {"Open", "High", "Low", "Close", "signal"}
    missing = required.difference(signal_data.columns)
    if missing:
        raise ValueError(f"Backtest data missing columns: {', '.join(sorted(missing))}")

    df = signal_data.copy().sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        raise ValueError("Backtest data is empty after cleaning.")

    fee_rate = max(float(config.exchange_fee_pct), 0.0) / 100
    sl_rate = max(float(config.stop_loss_pct), 0.0) / 100
    tp_rate = max(float(config.take_profit_pct), 0.0) / 100
    leverage = max(float(config.leverage), 0.01)

    balance = float(config.initial_capital)
    position: dict | None = None
    equity_records: list[dict] = []
    trades: list[dict] = []
    trade_id = 1

    for bar_number, (timestamp, row) in enumerate(df.iterrows()):
        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])
        signal = int(row["signal"])
        closed_reason = None

        if position is not None:
            exit_price, exit_reason = evaluate_exit(position, high, low, close, signal)
            if exit_price is not None and exit_reason is not None:
                balance, trade = close_position(
                    trade_id=trade_id,
                    position=position,
                    exit_time=timestamp,
                    exit_price=exit_price,
                    exit_reason=exit_reason,
                    current_balance=balance,
                    bar_number=bar_number,
                    fee_rate=fee_rate,
                )
                trades.append(trade)
                trade_id += 1
                position = None
                closed_reason = exit_reason

        if position is None and signal in {1, -1} and balance > 0:
            if closed_reason in {"Stop Loss", "Take Profit"}:
                equity_records.append(make_equity_record(timestamp, balance, position, close))
                continue

            position = open_position(
                direction=signal,
                entry_time=timestamp,
                entry_price=close,
                current_balance=balance,
                bar_number=bar_number,
                leverage=leverage,
                fee_rate=fee_rate,
                sl_rate=sl_rate,
                tp_rate=tp_rate,
            )
            balance -= position["entry_fee"]

        equity_records.append(make_equity_record(timestamp, balance, position, close))

    if position is not None:
        final_time = df.index[-1]
        final_close = float(df.iloc[-1]["Close"])
        balance, trade = close_position(
            trade_id=trade_id,
            position=position,
            exit_time=final_time,
            exit_price=final_close,
            exit_reason="End of Test",
            current_balance=balance,
            bar_number=len(df) - 1,
            fee_rate=fee_rate,
        )
        trades.append(trade)
        equity_records.append({"Time": final_time, "Equity": balance, "Balance": balance})

    equity_curve = pd.DataFrame(equity_records)
    equity_curve = equity_curve.drop_duplicates(subset=["Time"], keep="last")
    equity_curve["Peak"] = equity_curve["Equity"].cummax()
    equity_curve["DrawdownPct"] = (
        (equity_curve["Equity"] - equity_curve["Peak"]) / equity_curve["Peak"] * 100
    ).fillna(0)

    trades_df = pd.DataFrame(trades)
    metrics = calculate_metrics(trades_df, equity_curve, float(config.initial_capital))

    return {
        "metrics": metrics,
        "trades": trades_df,
        "equity_curve": equity_curve,
        "ending_equity": float(equity_curve["Equity"].iloc[-1]),
    }


def open_position(
    direction: int,
    entry_time,
    entry_price: float,
    current_balance: float,
    bar_number: int,
    leverage: float,
    fee_rate: float,
    sl_rate: float,
    tp_rate: float,
) -> dict:
    notional = current_balance * leverage
    quantity = notional / entry_price
    entry_fee = abs(notional) * fee_rate

    if direction == 1:
        stop_price = entry_price * (1 - sl_rate)
        target_price = entry_price * (1 + tp_rate)
        side = "Long"
    else:
        stop_price = entry_price * (1 + sl_rate)
        target_price = entry_price * (1 - tp_rate)
        side = "Short"

    return {
        "side": side,
        "direction": direction,
        "entry_time": entry_time,
        "entry_price": entry_price,
        "quantity": quantity,
        "notional": notional,
        "entry_fee": entry_fee,
        "stop_price": stop_price,
        "target_price": target_price,
        "entry_balance": current_balance,
        "entry_bar": bar_number,
    }


def evaluate_exit(
    position: dict,
    high: float,
    low: float,
    close: float,
    signal: int,
) -> tuple[float | None, str | None]:
    direction = int(position["direction"])

    if direction == 1:
        if low <= position["stop_price"]:
            return float(position["stop_price"]), "Stop Loss"
        if high >= position["target_price"]:
            return float(position["target_price"]), "Take Profit"
        if signal == -1:
            return close, "Reverse Signal"
    else:
        if high >= position["stop_price"]:
            return float(position["stop_price"]), "Stop Loss"
        if low <= position["target_price"]:
            return float(position["target_price"]), "Take Profit"
        if signal == 1:
            return close, "Reverse Signal"

    return None, None


def close_position(
    trade_id: int,
    position: dict,
    exit_time,
    exit_price: float,
    exit_reason: str,
    current_balance: float,
    bar_number: int,
    fee_rate: float,
) -> tuple[float, dict]:
    direction = int(position["direction"])
    quantity = float(position["quantity"])
    entry_price = float(position["entry_price"])
    gross_pnl = direction * quantity * (exit_price - entry_price)
    exit_fee = abs(quantity * exit_price) * fee_rate
    total_fees = float(position["entry_fee"]) + exit_fee
    net_pnl = gross_pnl - total_fees
    next_balance = current_balance + gross_pnl - exit_fee
    pnl_pct = (net_pnl / float(position["entry_balance"]) * 100) if position["entry_balance"] else 0

    trade = {
        "Trade": trade_id,
        "Side": position["side"],
        "Entry Time": position["entry_time"],
        "Exit Time": exit_time,
        "Entry Price": entry_price,
        "Exit Price": exit_price,
        "Quantity": quantity,
        "Gross PNL": gross_pnl,
        "Fees": total_fees,
        "PNL": net_pnl,
        "PNL %": pnl_pct,
        "Exit Reason": exit_reason,
        "Bars Held": int(bar_number - int(position["entry_bar"])),
    }
    return next_balance, trade


def make_equity_record(timestamp, balance: float, position: dict | None, close: float) -> dict:
    equity = balance
    if position is not None:
        direction = int(position["direction"])
        quantity = float(position["quantity"])
        equity += direction * quantity * (close - float(position["entry_price"]))
    return {"Time": timestamp, "Equity": equity, "Balance": balance}


def calculate_metrics(
    trades: pd.DataFrame,
    equity_curve: pd.DataFrame,
    initial_capital: float,
) -> dict[str, float]:
    ending_equity = float(equity_curve["Equity"].iloc[-1])
    total_pnl = ending_equity - initial_capital
    return_pct = (total_pnl / initial_capital * 100) if initial_capital else 0

    if trades.empty:
        return {
            "Win Rate (%)": 0.0,
            "Total PNL ($)": total_pnl,
            "Return (%)": return_pct,
            "Total Losing Trades": 0,
            "Avg Win": 0.0,
            "Avg Loss": 0.0,
            "Largest Win": 0.0,
            "Largest Loss": 0.0,
            "Total Trades": 0,
            "Max Drawdown (%)": float(equity_curve["DrawdownPct"].min()),
        }

    wins = trades[trades["PNL"] > 0]
    losses = trades[trades["PNL"] < 0]
    win_rate = len(wins) / len(trades) * 100 if len(trades) else 0

    return {
        "Win Rate (%)": win_rate,
        "Total PNL ($)": total_pnl,
        "Return (%)": return_pct,
        "Total Losing Trades": int(len(losses)),
        "Avg Win": float(wins["PNL"].mean()) if not wins.empty else 0.0,
        "Avg Loss": float(losses["PNL"].mean()) if not losses.empty else 0.0,
        "Largest Win": float(wins["PNL"].max()) if not wins.empty else 0.0,
        "Largest Loss": float(losses["PNL"].min()) if not losses.empty else 0.0,
        "Total Trades": int(len(trades)),
        "Max Drawdown (%)": float(equity_curve["DrawdownPct"].min()),
    }

from __future__ import annotations

from io import StringIO

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtester import BacktestConfig, run_backtest
from data_provider import fetch_market_data, resolve_source
from strategies import STRATEGY_OPTIONS, generate_signals


st.set_page_config(
    page_title="Algorithmic Trading Backtester",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
        }

        .stApp {
            background: #080a0f;
            color: #eef2f7;
        }

        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            max-width: 1520px;
        }

        [data-testid="stSidebar"] {
            background: #0d1118;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #f7f8fb;
            letter-spacing: 0;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(23, 28, 38, 0.95), rgba(13, 17, 24, 0.95));
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            padding: 14px 16px;
            min-height: 92px;
        }

        .title-row {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 18px;
            margin-bottom: 10px;
        }

        .title-row h1 {
            margin: 0;
            font-size: 2.1rem;
            line-height: 1.08;
            letter-spacing: 0;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            border: 1px solid rgba(255, 255, 255, 0.10);
            background: #111722;
            color: #d8dee9;
            border-radius: 999px;
            padding: 8px 12px;
            font-size: 0.85rem;
            white-space: nowrap;
        }

        .metric-card {
            background: linear-gradient(180deg, rgba(23, 28, 38, 0.95), rgba(13, 17, 24, 0.95));
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            padding: 14px 16px;
            min-height: 104px;
        }

        .metric-label {
            color: #8f9bad;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 9px;
        }

        .metric-value {
            color: #f7f9fc;
            font-size: 1.48rem;
            line-height: 1.18;
            font-weight: 700;
            letter-spacing: 0;
            overflow-wrap: anywhere;
        }

        .metric-positive {
            color: #2dd4bf;
        }

        .metric-negative {
            color: #fb7185;
        }

        .panel {
            background: rgba(13, 17, 24, 0.72);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            padding: 16px;
        }

        .section-heading {
            font-size: 1rem;
            font-weight: 700;
            color: #f4f7fb;
            margin: 0 0 10px 0;
        }

        div.stButton > button {
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.12);
            min-height: 42px;
            font-weight: 700;
        }

        div.stDownloadButton > button {
            border-radius: 8px;
            min-height: 38px;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 8px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=600, show_spinner=False)
def load_data(
    asset: str,
    timeframe: str,
    source: str,
    exchange_id: str,
    lookback_days: int,
) -> pd.DataFrame:
    return fetch_market_data(asset, timeframe, source, exchange_id, lookback_days)


def money(value: float) -> str:
    return f"${value:,.2f}"


def pct(value: float) -> str:
    return f"{value:,.2f}%"


def plain_number(value: float) -> str:
    return f"{value:,.0f}"


def metric_card(label: str, value: str, tone: str = "neutral") -> None:
    tone_class = ""
    if tone == "positive":
        tone_class = " metric-positive"
    elif tone == "negative":
        tone_class = " metric-negative"

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value{tone_class}">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_equity_chart(equity_curve: pd.DataFrame, initial_capital: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity_curve["Time"],
            y=equity_curve["Equity"],
            mode="lines",
            line=dict(color="#2dd4bf", width=2.4),
            name="Equity",
            hovertemplate="%{x}<br>Equity: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=initial_capital,
        line_color="rgba(255,255,255,0.28)",
        line_dash="dash",
        annotation_text="Initial Capital",
        annotation_font_color="#9aa4b2",
    )
    style_chart(fig, height=390)
    fig.update_yaxes(title_text="Account Equity ($)")
    return fig


def build_price_chart(signal_data: pd.DataFrame, trades: pd.DataFrame) -> go.Figure:
    chart_df = signal_data.tail(1500)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=chart_df.index,
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            increasing_line_color="#2dd4bf",
            decreasing_line_color="#fb7185",
            increasing_fillcolor="rgba(45, 212, 191, 0.55)",
            decreasing_fillcolor="rgba(251, 113, 133, 0.55)",
            name="Price",
        )
    )

    overlay_columns = [
        ("ema_fast", "#facc15", "EMA Fast"),
        ("ema_slow", "#60a5fa", "EMA Slow"),
        ("bb_upper", "#a78bfa", "BB Upper"),
        ("bb_basis", "#94a3b8", "BB Basis"),
        ("bb_lower", "#a78bfa", "BB Lower"),
        ("custom_fast_ema", "#facc15", "Custom Fast"),
        ("custom_slow_ema", "#60a5fa", "Custom Slow"),
    ]
    for col, color, name in overlay_columns:
        if col in chart_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=chart_df.index,
                    y=chart_df[col],
                    mode="lines",
                    line=dict(color=color, width=1.3),
                    name=name,
                )
            )

    if not trades.empty:
        visible_start = chart_df.index.min()
        visible_end = chart_df.index.max()
        visible_trades = trades[
            (pd.to_datetime(trades["Entry Time"]) >= visible_start)
            & (pd.to_datetime(trades["Entry Time"]) <= visible_end)
        ]
        if not visible_trades.empty:
            longs = visible_trades[visible_trades["Side"] == "Long"]
            shorts = visible_trades[visible_trades["Side"] == "Short"]
            if not longs.empty:
                fig.add_trace(
                    go.Scatter(
                        x=longs["Entry Time"],
                        y=longs["Entry Price"],
                        mode="markers",
                        marker=dict(symbol="triangle-up", size=11, color="#22c55e"),
                        name="Long Entry",
                    )
                )
            if not shorts.empty:
                fig.add_trace(
                    go.Scatter(
                        x=shorts["Entry Time"],
                        y=shorts["Entry Price"],
                        mode="markers",
                        marker=dict(symbol="triangle-down", size=11, color="#ef4444"),
                        name="Short Entry",
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=visible_trades["Exit Time"],
                    y=visible_trades["Exit Price"],
                    mode="markers",
                    marker=dict(symbol="x", size=10, color="#e5e7eb"),
                    name="Exit",
                )
            )

    style_chart(fig, height=460)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text="Price")
    return fig


def style_chart(fig: go.Figure, height: int) -> None:
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=24, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        font=dict(color="#dbe3ef", family="Inter, Segoe UI, Arial, sans-serif"),
        hovermode="x unified",
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.12)",
        showspikes=True,
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.12)",
        showspikes=True,
    )


def make_download_csv(trades: pd.DataFrame) -> str:
    buffer = StringIO()
    trades.to_csv(buffer, index=False)
    return buffer.getvalue()


def sidebar_inputs() -> dict:
    with st.sidebar:
        st.markdown("## Configuration")
        asset = st.text_input("Asset", value="BTCUSDT", placeholder="BTCUSDT, XAUUSD")
        timeframe = st.selectbox("Timeframe", ["15m", "1h", "4h"], index=1)
        strategy_type = st.selectbox("Strategy type", STRATEGY_OPTIONS, index=0)

        st.markdown("## Market Data")
        source = st.selectbox("Data Source", ["Auto", "CCXT", "Yahoo Finance"], index=0)
        exchange_id = st.selectbox("Exchange", ["binance", "bybit", "okx", "kucoin"], index=0)
        lookback_days = st.slider("Lookback Days", min_value=7, max_value=730, value=120, step=1)

        st.markdown("## Position Settings")
        leverage = st.number_input("Leverage", min_value=0.01, max_value=200.0, value=2.0, step=0.5)
        initial_capital = st.number_input(
            "Initial Capital ($)",
            min_value=100.0,
            max_value=10_000_000.0,
            value=10_000.0,
            step=500.0,
        )
        exchange_fee_pct = st.number_input(
            "Exchange Fee (%)",
            min_value=0.0,
            max_value=5.0,
            value=0.04,
            step=0.01,
            format="%.4f",
        )
        stop_loss_pct = st.number_input(
            "Stop Loss (%)",
            min_value=0.0,
            max_value=100.0,
            value=1.0,
            step=0.1,
        )
        take_profit_pct = st.number_input(
            "Take Profit (%)",
            min_value=0.0,
            max_value=100.0,
            value=2.0,
            step=0.1,
        )

        with st.expander("Strategy Parameters", expanded=False):
            ema_fast = st.number_input("EMA Fast", min_value=1, max_value=500, value=21, step=1)
            ema_slow = st.number_input("EMA Slow", min_value=2, max_value=600, value=55, step=1)
            rsi_length = st.number_input("RSI Length", min_value=2, max_value=100, value=14, step=1)
            rsi_oversold = st.number_input("RSI Oversold", min_value=1, max_value=49, value=30, step=1)
            rsi_overbought = st.number_input(
                "RSI Overbought",
                min_value=51,
                max_value=99,
                value=70,
                step=1,
            )
            bb_length = st.number_input("BB Length", min_value=2, max_value=300, value=20, step=1)
            bb_std = st.number_input("BB Std Dev", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
            custom_fast_ema = st.number_input(
                "Custom Fast EMA",
                min_value=1,
                max_value=500,
                value=34,
                step=1,
            )
            custom_slow_ema = st.number_input(
                "Custom Slow EMA",
                min_value=2,
                max_value=600,
                value=89,
                step=1,
            )

        run_clicked = st.button("Run Backtest", type="primary", width="stretch")

    return {
        "asset": asset,
        "timeframe": timeframe,
        "strategy_type": strategy_type,
        "source": source,
        "exchange_id": exchange_id,
        "lookback_days": lookback_days,
        "config": BacktestConfig(
            initial_capital=initial_capital,
            leverage=leverage,
            exchange_fee_pct=exchange_fee_pct,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
        ),
        "strategy_params": {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "rsi_length": rsi_length,
            "rsi_oversold": rsi_oversold,
            "rsi_overbought": rsi_overbought,
            "bb_length": bb_length,
            "bb_std": bb_std,
            "custom_fast_ema": custom_fast_ema,
            "custom_slow_ema": custom_slow_ema,
        },
        "run_clicked": run_clicked,
    }


def render_trade_table(trades: pd.DataFrame) -> None:
    if trades.empty:
        st.info("No trades were generated for this configuration.")
        return

    display = trades.copy()
    money_cols = ["Entry Price", "Exit Price", "Gross PNL", "Fees", "PNL"]
    for col in money_cols:
        display[col] = display[col].astype(float).round(2)
    display["PNL %"] = display["PNL %"].astype(float).round(2)
    display["Quantity"] = display["Quantity"].astype(float).round(6)

    st.dataframe(
        display,
        width="stretch",
        height=380,
        hide_index=True,
        column_config={
            "PNL": st.column_config.NumberColumn("PNL", format="$%.2f"),
            "Gross PNL": st.column_config.NumberColumn("Gross PNL", format="$%.2f"),
            "Fees": st.column_config.NumberColumn("Fees", format="$%.2f"),
            "PNL %": st.column_config.NumberColumn("PNL %", format="%.2f%%"),
            "Entry Price": st.column_config.NumberColumn("Entry Price", format="$%.4f"),
            "Exit Price": st.column_config.NumberColumn("Exit Price", format="$%.4f"),
        },
    )


def main() -> None:
    inject_css()
    inputs = sidebar_inputs()

    if "has_run" not in st.session_state:
        st.session_state.has_run = True
    if inputs["run_clicked"]:
        st.session_state.has_run = True

    resolved_source = resolve_source(inputs["asset"].strip().upper(), inputs["source"])
    st.markdown(
        f"""
        <div class="title-row">
            <h1>Algorithmic Trading Backtester</h1>
            <div class="status-pill">{inputs["asset"].upper()} | {inputs["timeframe"]} | {resolved_source}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.has_run:
        return

    try:
        with st.spinner("Fetching market data and running backtest..."):
            market_data = load_data(
                inputs["asset"],
                inputs["timeframe"],
                inputs["source"],
                inputs["exchange_id"],
                inputs["lookback_days"],
            )
            signal_data = generate_signals(
                market_data,
                inputs["strategy_type"],
                inputs["strategy_params"],
            )
            result = run_backtest(signal_data, inputs["config"])
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    metrics = result["metrics"]
    trades = result["trades"]
    equity_curve = result["equity_curve"]

    metric_defs = [
        ("Win Rate (%)", pct(metrics["Win Rate (%)"]), "positive" if metrics["Win Rate (%)"] >= 50 else "negative"),
        ("Total PNL ($)", money(metrics["Total PNL ($)"]), "positive" if metrics["Total PNL ($)"] >= 0 else "negative"),
        ("Return (%)", pct(metrics["Return (%)"]), "positive" if metrics["Return (%)"] >= 0 else "negative"),
        ("Total Losing Trades", plain_number(metrics["Total Losing Trades"]), "negative"),
        ("Avg Win", money(metrics["Avg Win"]), "positive"),
        ("Avg Loss", money(metrics["Avg Loss"]), "negative"),
        ("Largest Win", money(metrics["Largest Win"]), "positive"),
        ("Largest Loss", money(metrics["Largest Loss"]), "negative"),
    ]

    first_row = st.columns(4)
    second_row = st.columns(4)
    for column, (label, value, tone) in zip(first_row + second_row, metric_defs):
        with column:
            metric_card(label, value, tone)

    st.write("")
    chart_col, side_col = st.columns([3.2, 1], gap="large")
    with chart_col:
        st.markdown('<div class="section-heading">Equity Curve</div>', unsafe_allow_html=True)
        st.plotly_chart(
            build_equity_chart(equity_curve, inputs["config"].initial_capital),
            width="stretch",
        )

    with side_col:
        st.markdown('<div class="section-heading">Session</div>', unsafe_allow_html=True)
        st.metric("Total Trades", int(metrics["Total Trades"]))
        st.metric("Max Drawdown", pct(metrics["Max Drawdown (%)"]))
        st.metric("Ending Equity", money(result["ending_equity"]))
        st.metric("Candles", f"{len(signal_data):,}")

    st.markdown('<div class="section-heading">Price Action</div>', unsafe_allow_html=True)
    st.plotly_chart(build_price_chart(signal_data, trades), width="stretch")

    table_left, table_right = st.columns([1, 0.22])
    with table_left:
        st.markdown('<div class="section-heading">Trade Log</div>', unsafe_allow_html=True)
    with table_right:
        if not trades.empty:
            st.download_button(
                "Download CSV",
                data=make_download_csv(trades),
                file_name=f"{inputs['asset'].lower()}_{inputs['timeframe']}_trades.csv",
                mime="text/csv",
                width="stretch",
            )
    render_trade_table(trades)


if __name__ == "__main__":
    main()

"""
GAT-LSTM EUR/USD Trading Assistant — Streamlit dashboard.

Decision-support tool powered by the v3 Dynamic-GAT-LSTM model. Loads
pre-trained artifacts from artifacts/, reads the latest OHLCV from the
MT5 CSV at data/EURUSD_daily.csv, runs one forward pass per refresh,
and displays the result across four tabs:

    1. Live Signal      — GNN / LSTM / Ensemble cards, 5-day forecast,
                          trading suggestion, signal log
    2. Chart Analysis   — candlesticks + indicators (no signal overlay)
    3. AI Insights      — gate value, adjacency heatmap, architecture,
                          feature values
    4. User Guide       — how to interpret outputs, viva-ready model
                          explanation, disclaimers

Author: Willard | UOW Malaysia KDU Penang | Supervisor: Prof J. Joshua Thomas
"""

from __future__ import annotations

import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (
    APP_ICON, APP_TITLE, CSV_CACHE_TTL_SECS, CSV_PATH, DEFAULT_LONG_THRESHOLD,
    DEFAULT_RISK_REWARD_RATIO, DEFAULT_SHORT_THRESHOLD, DISCLAIMER,
)
from src.data import DataFetchError, load_ohlcv_from_csv
from src.inference import Prediction, predict_latest
from src.risk import plan_trade
from src.signal_log import append_prediction, read_signal_log

# =============================================================================
# PAGE CONFIG + STYLING
# =============================================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bloomberg-terminal palette: charcoal background, amber/green/red data,
# monospace numerics, zero gradients, sharp edges.
_CSS = """
<style>
    /* ─── Root palette ─────────────────────────────────────────────── */
    :root {
        --bg-0:    #0a0d12;   /* page */
        --bg-1:    #12161d;   /* panels */
        --bg-2:    #1a1f28;   /* raised */
        --border:  #2a3140;
        --text:    #d8dde4;
        --muted:   #6c7689;
        --accent:  #f5a524;   /* amber — brand accent */
        --long:    #26c281;   /* green */
        --short:   #e5484d;   /* red */
        --wait:    #8a93a6;   /* neutral grey */
        --mono: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
    }

    /* ─── Base ──────────────────────────────────────────────────────── */
    .stApp { background: var(--bg-0); color: var(--text); }
    [data-testid="stSidebar"] { background: var(--bg-1); border-right: 1px solid var(--border); }
    h1, h2, h3, h4 { color: var(--text); letter-spacing: 0.02em; }
    hr { border-color: var(--border); margin: 1rem 0; }

    /* ─── Anchor bar ────────────────────────────────────────────────── */
    .anchor-bar {
        background: var(--bg-1);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        padding: 14px 20px;
        margin-bottom: 16px;
        font-family: var(--mono);
        font-size: 13px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: var(--text);
    }
    .anchor-bar .spot {
        color: var(--accent);
        font-weight: 600;
        font-size: 15px;
    }
    .anchor-bar .muted { color: var(--muted); }

    /* ─── Signal cards (GNN / LSTM / Ensemble) ──────────────────────── */
    .sig-card {
        background: var(--bg-1);
        border: 1px solid var(--border);
        padding: 22px 20px 18px 20px;
        height: 100%;
        font-family: var(--mono);
    }
    .sig-card .label {
        color: var(--muted);
        font-size: 11px;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .sig-card .label .ensemble-star {
        color: var(--accent);
        font-size: 10px;
        margin-left: 6px;
    }
    .sig-card .signal {
        font-size: 40px;
        font-weight: 700;
        letter-spacing: 0.05em;
        line-height: 1.1;
        margin-bottom: 8px;
    }
    .sig-card .prob {
        color: var(--muted);
        font-size: 13px;
        letter-spacing: 0.03em;
    }
    .sig-card .prob .val {
        color: var(--text);
        font-weight: 600;
    }
    .sig-card.long  .signal { color: var(--long); }
    .sig-card.short .signal { color: var(--short); }
    .sig-card.wait  .signal { color: var(--wait); }
    .sig-card.ensemble {
        border-left: 3px solid var(--accent);
    }
    .sig-card.muted-card {
        opacity: 0.55;
    }

    /* ─── Metric blocks ─────────────────────────────────────────────── */
    .metric-block {
        background: var(--bg-1);
        border: 1px solid var(--border);
        padding: 16px 18px;
        font-family: var(--mono);
    }
    .metric-block .mlabel {
        color: var(--muted);
        font-size: 10px;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }
    .metric-block .mval {
        color: var(--text);
        font-size: 22px;
        font-weight: 600;
        margin-top: 6px;
    }
    .metric-block .msub {
        color: var(--muted);
        font-size: 12px;
        margin-top: 4px;
    }
    .metric-block .mval.pos { color: var(--long); }
    .metric-block .mval.neg { color: var(--short); }

    /* ─── Risk badges ───────────────────────────────────────────────── */
    .risk-badge {
        display: inline-block;
        padding: 3px 10px;
        border: 1px solid;
        font-family: var(--mono);
        font-size: 11px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .risk-badge.LOW      { color: var(--long);  border-color: var(--long); }
    .risk-badge.MODERATE { color: var(--accent);border-color: var(--accent); }
    .risk-badge.HIGH     { color: var(--short); border-color: var(--short); }
    .risk-badge.EXTREME  { color: #ff4b4b; border-color: #ff4b4b; background: rgba(255,75,75,0.08); }

    /* ─── Banners ───────────────────────────────────────────────────── */
    .banner {
        padding: 12px 16px;
        margin: 10px 0;
        font-family: var(--mono);
        font-size: 13px;
        border: 1px solid;
    }
    .banner.info  { color: var(--accent); border-color: var(--accent); background: rgba(245,165,36,0.06); }
    .banner.warn  { color: var(--accent); border-color: var(--accent); background: rgba(245,165,36,0.10); }
    .banner.error { color: var(--short);  border-color: var(--short);  background: rgba(229,72,77,0.08); }

    /* ─── Disclaimer ────────────────────────────────────────────────── */
    .disclaimer {
        color: var(--muted);
        font-family: var(--mono);
        font-size: 11px;
        letter-spacing: 0.02em;
        padding: 10px 14px;
        border-top: 1px solid var(--border);
        margin-top: 20px;
        text-align: center;
    }

    /* ─── Section titles ────────────────────────────────────────────── */
    .section-title {
        font-family: var(--mono);
        color: var(--muted);
        font-size: 11px;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        margin: 24px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid var(--border);
    }

    /* ─── Streamlit widget overrides ────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--muted);
        font-family: var(--mono);
        font-size: 12px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        padding: 10px 18px;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent);
    }
    .stButton > button {
        background: var(--bg-2);
        color: var(--text);
        border: 1px solid var(--border);
        border-radius: 0;
        font-family: var(--mono);
        font-size: 12px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .stButton > button:hover {
        border-color: var(--accent);
        color: var(--accent);
    }
    code, pre { font-family: var(--mono); }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


# =============================================================================
# CACHED LOADERS
# =============================================================================

@st.cache_data(ttl=CSV_CACHE_TTL_SECS, show_spinner=False)
def _cached_load_ohlcv(csv_mtime: float) -> pd.DataFrame:
    """Wrap load_ohlcv_from_csv with Streamlit's data cache.

    The `csv_mtime` argument is part of the cache key — when the user
    appends bars to the CSV, mtime changes and the cache naturally
    invalidates. This is cleaner than a TTL alone because it reflects
    *real* changes to the data instead of fixed wall-clock timeouts.
    """
    # csv_mtime is unused inside the function body — it exists solely
    # to make the cache key mtime-dependent. The underscore hints at that.
    _ = csv_mtime
    return load_ohlcv_from_csv()


def _csv_mtime_or_zero() -> float:
    """Safe mtime fetch — returns 0 if the file doesn't exist, so the
    cache miss leads to a clean DataFetchError from the loader."""
    try:
        return CSV_PATH.stat().st_mtime
    except FileNotFoundError:
        return 0.0


@st.cache_resource(show_spinner=False)
def _warm_matplotlib_fontcache() -> None:
    """Rebuild matplotlib's font cache once per session. Without this
    the first Plotly render occasionally hangs 15-30s on a fresh venv."""
    try:
        import matplotlib.pyplot as plt  # noqa: F401
        _ = plt.figure(); plt.close()
    except Exception:
        pass


_warm_matplotlib_fontcache()


# =============================================================================
# UI HELPERS
# =============================================================================

def render_banner(kind: str, message: str) -> None:
    """kind in {'info','warn','error'}."""
    st.markdown(
        f'<div class="banner {kind}">{message}</div>',
        unsafe_allow_html=True,
    )


def render_signal_card(title: str, signal: str, prob: float,
                        is_ensemble: bool = False,
                        muted: bool = False) -> str:
    """Return the HTML for one signal card."""
    cls = signal.lower()  # long / short / wait
    extra = " ensemble" if is_ensemble else ""
    if muted:
        extra += " muted-card"
    star = '<span class="ensemble-star">★ primary</span>' if is_ensemble else ""
    return f"""
    <div class="sig-card {cls}{extra}">
        <div class="label">{title}{star}</div>
        <div class="signal">{signal}</div>
        <div class="prob">p(up) = <span class="val">{prob:.3f}</span></div>
    </div>
    """


def render_metric(label: str, value: str, subtitle: str = "",
                  sign: str | None = None) -> str:
    """sign in {'pos','neg',None} tints the value."""
    cls = f" {sign}" if sign else ""
    sub = f'<div class="msub">{subtitle}</div>' if subtitle else ""
    return f"""
    <div class="metric-block">
        <div class="mlabel">{label}</div>
        <div class="mval{cls}">{value}</div>
        {sub}
    </div>
    """


def is_stale(anchor: pd.Timestamp) -> tuple[bool, str]:
    """Return (is_stale, human-readable reason)."""
    now = pd.Timestamp.utcnow().tz_localize(None) if anchor.tz is None \
        else pd.Timestamp.now(tz=anchor.tz)
    delta = now - anchor
    hours = delta.total_seconds() / 3600
    if hours > 72:
        return True, f"Anchor is {int(hours/24)} days old — data may be stale"
    if hours > 48:
        return True, "Market closed over the weekend — Friday close shown"
    return False, ""


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown(f"### {APP_ICON} {APP_TITLE}")
    st.markdown(
        '<div style="font-family: var(--mono); font-size:11px; color: var(--muted); '
        'letter-spacing:0.1em;">v3 DYNAMIC GAT-LSTM</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown('<div class="section-title">Data Source</div>', unsafe_allow_html=True)

    # Show CSV path + mtime so the user knows whether they're looking at
    # fresh data. mtime is the only reliable proxy — don't invent one.
    csv_exists = CSV_PATH.exists()
    if csv_exists:
        mtime = datetime.fromtimestamp(CSV_PATH.stat().st_mtime, tz=timezone.utc)
        mtime_str = mtime.strftime("%Y-%m-%d %H:%M UTC")
        size_kb = CSV_PATH.stat().st_size / 1024
        csv_status_html = (
            f'<div style="font-family: var(--mono); font-size: 12px; color: var(--muted);">'
            f'MT5 CSV &nbsp;·&nbsp; <span style="color: var(--text);">{CSV_PATH.name}</span><br>'
            f'<span style="color: var(--muted); font-size: 10px;">'
            f'{size_kb:.0f} KB · last modified {mtime_str}</span>'
            f'</div>'
        )
    else:
        csv_status_html = (
            f'<div style="font-family: var(--mono); font-size: 12px; color: var(--short);">'
            f'CSV missing at {CSV_PATH}<br>'
            f'<span style="color: var(--muted); font-size: 10px;">'
            f'drop your MT5 tab-separated file at this path</span>'
            f'</div>'
        )
    st.markdown(csv_status_html, unsafe_allow_html=True)

    if st.button("↻ Reload CSV"):
        _cached_load_ohlcv.clear()
        st.rerun()

    st.markdown('<div class="section-title">Signal Thresholds</div>', unsafe_allow_html=True)
    long_thresh = st.slider(
        "LONG if p(up) >", min_value=0.50, max_value=0.70,
        value=DEFAULT_LONG_THRESHOLD, step=0.01,
    )
    short_thresh = st.slider(
        "SHORT if p(up) <", min_value=0.30, max_value=0.50,
        value=DEFAULT_SHORT_THRESHOLD, step=0.01,
    )
    if short_thresh >= long_thresh:
        st.markdown(
            '<div style="color: var(--short); font-family: var(--mono); font-size: 11px;">'
            '⚠ SHORT threshold must be below LONG threshold</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Risk Plan</div>', unsafe_allow_html=True)
    risk_reward = st.slider(
        "Reward : Risk ratio", min_value=1.0, max_value=3.0,
        value=DEFAULT_RISK_REWARD_RATIO, step=0.1,
    )

    st.markdown('<div class="section-title">Chart Lookback</div>', unsafe_allow_html=True)
    chart_lookback = st.select_slider(
        "Bars", options=[30, 60, 90, 120], value=90,
    )


# =============================================================================
# PREDICTION — one call, wrapped in error handling
# =============================================================================

prediction: Prediction | None = None
prediction_error: str | None = None

with st.spinner("Loading CSV and running inference..."):
    try:
        ohlcv = _cached_load_ohlcv(_csv_mtime_or_zero())
        prediction = predict_latest(
            long_threshold=long_thresh,
            short_threshold=short_thresh,
            ohlcv=ohlcv,
        )
        # Persist to signal log (dedup'd on anchor_date).
        try:
            append_prediction(prediction)
        except Exception as log_exc:
            # Don't block display if logging fails — just inform quietly.
            st.sidebar.markdown(
                f'<div style="color: var(--muted); font-size: 10px; font-family: var(--mono);">'
                f'Log write skipped: {log_exc}</div>',
                unsafe_allow_html=True,
            )
    except DataFetchError as exc:
        prediction_error = f"Data fetch failed: {exc}"
    except FileNotFoundError as exc:
        prediction_error = str(exc)
    except Exception as exc:
        prediction_error = f"Inference failed: {exc}\n\n```\n{traceback.format_exc()}\n```"


# =============================================================================
# TAB STRUCTURE
# =============================================================================

tab_signal, tab_chart, tab_insights, tab_guide = st.tabs([
    "▸ Live Signal",
    "▸ Chart Analysis",
    "▸ AI Insights",
    "▸ User Guide",
])


# -----------------------------------------------------------------------------
# TAB 1: LIVE SIGNAL
# -----------------------------------------------------------------------------
with tab_signal:
    if prediction_error is not None:
        render_banner("error", prediction_error)
    elif prediction is not None:
        # Anchor bar
        stale, stale_reason = is_stale(prediction.anchor_date)
        anchor_bar = (
            f'<div class="anchor-bar">'
            f'<div>EUR/USD &nbsp; <span class="muted">signal as of</span> '
            f'<strong>{prediction.anchor_date.date().isoformat()}</strong></div>'
            f'<div>SPOT &nbsp; <span class="spot">{prediction.spot_price:.5f}</span></div>'
            f'</div>'
        )
        st.markdown(anchor_bar, unsafe_allow_html=True)
        if stale:
            render_banner("warn", f"⚠ {stale_reason}")

        # ── Three signal cards ─────────────────────────────────────────
        ens = prediction.ensemble_signal
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                render_signal_card(
                    "GNN MODEL",
                    prediction.gnn_signal,
                    prediction.gnn_prob_up,
                    muted=(prediction.gnn_signal != ens),
                ),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                render_signal_card(
                    "LSTM BASELINE",
                    prediction.lstm_signal,
                    prediction.lstm_prob_up,
                    muted=(prediction.lstm_signal != ens),
                ),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                render_signal_card(
                    "ENSEMBLE",
                    prediction.ensemble_signal,
                    prediction.ensemble_prob_up,
                    is_ensemble=True,
                ),
                unsafe_allow_html=True,
            )

        # ── 5-day forecast row ─────────────────────────────────────────
        st.markdown('<div class="section-title">5-Day Forecast</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        ret_sign = "pos" if prediction.predicted_return_5d_pct > 0 else \
                   "neg" if prediction.predicted_return_5d_pct < 0 else None
        with m1:
            st.markdown(render_metric(
                "Predicted Return (5d)",
                f"{prediction.predicted_return_5d_pct:+.3f}%",
                f"{prediction.predicted_return_5d_pips:+.1f} pips",
                sign=ret_sign,
            ), unsafe_allow_html=True)
        with m2:
            st.markdown(render_metric(
                "Predicted Daily Vol (σ)",
                f"{prediction.predicted_vol_daily_pct:.3f}%",
                f"{prediction.predicted_vol_5d_pct:.2f}% over 5d · "
                f"{prediction.predicted_vol_annualised_pct:.1f}% annualised",
            ), unsafe_allow_html=True)
        with m3:
            plan = plan_trade(
                signal=prediction.ensemble_signal,
                spot=prediction.spot_price,
                predicted_vol_daily=prediction.predicted_vol_daily,
                risk_reward=risk_reward,
            )
            st.markdown(render_metric(
                "Risk Level",
                plan.risk_level,
                f'<span class="risk-badge {plan.risk_level}">{plan.annualised_vol_pct:.1f}% ann.</span>',
            ), unsafe_allow_html=True)

        # ── Trading suggestion ─────────────────────────────────────────
        st.markdown('<div class="section-title">Trading Suggestion</div>', unsafe_allow_html=True)
        if plan.tradeable:
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.markdown(render_metric(
                    "Direction", plan.signal,
                    sign=("pos" if plan.signal == "LONG" else "neg"),
                ), unsafe_allow_html=True)
            with s2:
                st.markdown(render_metric(
                    "Entry", f"{plan.entry_price:.5f}",
                    subtitle="at spot",
                ), unsafe_allow_html=True)
            with s3:
                st.markdown(render_metric(
                    "Stop Loss",
                    f"{plan.stop_loss_price:.5f}",
                    f"−{plan.sl_distance_pips:.1f} pips",
                    sign="neg",
                ), unsafe_allow_html=True)
            with s4:
                st.markdown(render_metric(
                    "Take Profit",
                    f"{plan.take_profit_price:.5f}",
                    f"+{plan.tp_distance_pips:.1f} pips  ·  R:R 1:{plan.risk_reward:.1f}",
                    sign="pos",
                ), unsafe_allow_html=True)
            st.markdown(
                '<div style="color: var(--muted); font-family: var(--mono); font-size: 11px; '
                'margin-top: 8px;">SL / TP derived from model-predicted daily σ '
                '(2σ stop, backtest-equivalent formula).</div>',
                unsafe_allow_html=True,
            )
        else:
            render_banner(
                "info",
                "Ensemble signal is WAIT — model confidence is between the LONG and SHORT "
                "thresholds. No trade suggestion generated. Consider waiting for a clearer "
                "signal, or narrow the threshold bands in the sidebar if you want "
                "lower-conviction trades.",
            )

        # ── Diagnostics ────────────────────────────────────────────────
        with st.expander("Diagnostics"):
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                st.markdown(render_metric(
                    "GAT gate σ(α)",
                    f"{prediction.gat_gate_value:.3f}",
                    f"model admits {prediction.gat_gate_value*100:.0f}% of graph signal",
                ), unsafe_allow_html=True)
            with d2:
                st.markdown(render_metric(
                    "Bars used", f"{prediction.bars_used}",
                    "after feature NaN drop",
                ), unsafe_allow_html=True)
            with d3:
                st.markdown(render_metric(
                    "Anchor date",
                    prediction.anchor_date.date().isoformat(),
                ), unsafe_allow_html=True)
            with d4:
                st.markdown(render_metric(
                    "Fetched (UTC)",
                    datetime.now(timezone.utc).strftime("%H:%M:%S"),
                    datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                ), unsafe_allow_html=True)

        # ── Signal log ─────────────────────────────────────────────────
        st.markdown('<div class="section-title">Recent Signals</div>', unsafe_allow_html=True)
        log_df = read_signal_log(tail=30)
        if log_df.empty:
            st.markdown(
                '<div style="color: var(--muted); font-family: var(--mono); font-size: 12px;">'
                'No logged signals yet — this is the first run.</div>',
                unsafe_allow_html=True,
            )
        else:
            display_cols = [
                "anchor_date", "spot_price", "ensemble_signal", "ensemble_prob",
                "gnn_signal", "lstm_signal",
                "pred_return_pct", "pred_vol_daily_pct", "gat_gate",
            ]
            st.dataframe(
                log_df[display_cols],
                use_container_width=True,
                hide_index=True,
                height=260,
            )

    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 2: CHART ANALYSIS
# -----------------------------------------------------------------------------
with tab_chart:
    if prediction_error is not None and prediction is None:
        render_banner("error", "No data — cannot render chart.")
    elif prediction is not None:
        df = prediction.raw_ohlcv.tail(chart_lookback).copy()

        # Compute extra chart-only indicators (ema_50, ema_200, BB bands, RSI, MACD)
        import ta
        df["ema_20"]  = ta.trend.ema_indicator(df["close"], window=20)
        df["ema_50"]  = ta.trend.ema_indicator(df["close"], window=50)
        df["ema_200"] = ta.trend.ema_indicator(df["close"], window=200)
        bb = ta.volatility.BollingerBands(df["close"], window=20)
        df["bb_upper"] = bb.bollinger_hband()
        df["bb_lower"] = bb.bollinger_lband()
        df["rsi_14"]   = ta.momentum.rsi(df["close"], window=14)
        macd_ind = ta.trend.MACD(df["close"])
        df["macd"]        = macd_ind.macd()
        df["macd_signal"] = macd_ind.macd_signal()
        df["macd_hist"]   = macd_ind.macd_diff()

        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.6, 0.2, 0.2],
            subplot_titles=("EUR/USD — Price Action", "RSI (14)", "MACD"),
        )

        # Candles
        fig.add_trace(go.Candlestick(
            x=df.index, open=df["open"], high=df["high"],
            low=df["low"], close=df["close"],
            name="Price",
            increasing_line_color="#26c281", decreasing_line_color="#e5484d",
            showlegend=False,
        ), row=1, col=1)

        # EMAs
        fig.add_trace(go.Scatter(x=df.index, y=df["ema_20"],
                                  line=dict(color="#f5a524", width=1.2),
                                  name="EMA 20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["ema_50"],
                                  line=dict(color="#6c7689", width=1.2),
                                  name="EMA 50"), row=1, col=1)
        if df["ema_200"].notna().any():
            fig.add_trace(go.Scatter(x=df.index, y=df["ema_200"],
                                      line=dict(color="#d8dde4", width=1.2, dash="dot"),
                                      name="EMA 200"), row=1, col=1)

        # Bollinger bands
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_upper"],
                                  line=dict(color="rgba(108,118,137,0.35)", width=1, dash="dash"),
                                  name="BB Upper", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_lower"],
                                  line=dict(color="rgba(108,118,137,0.35)", width=1, dash="dash"),
                                  fill="tonexty", fillcolor="rgba(108,118,137,0.05)",
                                  name="BB Lower", showlegend=False), row=1, col=1)

        # RSI
        fig.add_trace(go.Scatter(x=df.index, y=df["rsi_14"],
                                  line=dict(color="#f5a524", width=1.5),
                                  name="RSI", showlegend=False), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="rgba(229,72,77,0.5)", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="rgba(38,194,129,0.5)", row=2, col=1)
        fig.add_hline(y=50, line_dash="dot", line_color="rgba(108,118,137,0.4)", row=2, col=1)

        # MACD
        hist_colors = ["#26c281" if v >= 0 else "#e5484d" for v in df["macd_hist"]]
        fig.add_trace(go.Bar(x=df.index, y=df["macd_hist"],
                              marker_color=hist_colors, name="MACD Hist",
                              showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["macd"],
                                  line=dict(color="#f5a524", width=1.5),
                                  name="MACD", showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["macd_signal"],
                                  line=dict(color="#d8dde4", width=1.2, dash="dot"),
                                  name="Signal", showlegend=False), row=3, col=1)

        fig.update_layout(
            height=720,
            template="plotly_dark",
            paper_bgcolor="#0a0d12",
            plot_bgcolor="#0a0d12",
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            font=dict(family="ui-monospace, Menlo, Consolas, monospace", size=11,
                      color="#d8dde4"),
            margin=dict(l=50, r=30, t=40, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.04,
                        xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        )
        fig.update_xaxes(showgrid=True, gridcolor="rgba(108,118,137,0.15)",
                          showline=False, zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor="rgba(108,118,137,0.15)",
                          showline=False, zeroline=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            '<div style="color: var(--muted); font-family: var(--mono); font-size: 11px;">'
            'Chart indicators are for human inspection only — the model uses its own '
            '19-feature set (visible in the AI Insights tab).</div>',
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# TAB 3: AI INSIGHTS
# -----------------------------------------------------------------------------
with tab_insights:
    if prediction is None:
        render_banner("info", "Insights populate after a successful prediction.")
    else:
        st.markdown('<div class="section-title">Learned GAT Gate</div>', unsafe_allow_html=True)
        g = prediction.gat_gate_value
        st.markdown(render_metric(
            "sigmoid(α)",
            f"{g:.3f}",
            f"Model admits {g*100:.0f}% of graph signal. "
            f"Gate starts at 0.12; learning up means the graph carries useful information, "
            f"learning down means the LSTM dominates.",
        ), unsafe_allow_html=True)

        # Adjacency heatmap
        st.markdown(
            '<div class="section-title">Today\'s Dynamic Adjacency</div>',
            unsafe_allow_html=True,
        )
        adj_fig = go.Figure(data=go.Heatmap(
            z=prediction.adjacency,
            x=prediction.feature_nodes,
            y=prediction.feature_nodes,
            colorscale=[[0.0, "#12161d"], [1.0, "#f5a524"]],
            showscale=False,
            hovertemplate="%{y} ↔ %{x}<br>edge: %{z}<extra></extra>",
        ))
        adj_fig.update_layout(
            height=520,
            template="plotly_dark",
            paper_bgcolor="#0a0d12",
            plot_bgcolor="#0a0d12",
            font=dict(family="ui-monospace, Menlo, Consolas, monospace", size=10,
                      color="#d8dde4"),
            margin=dict(l=140, r=30, t=20, b=140),
            xaxis=dict(tickangle=-45, side="bottom"),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(adj_fig, use_container_width=True)
        density = (prediction.adjacency.sum() - len(prediction.feature_nodes)) / (
            len(prediction.feature_nodes) * (len(prediction.feature_nodes) - 1)
        )
        st.markdown(
            f'<div style="color: var(--muted); font-family: var(--mono); font-size: 11px;">'
            f'Edge density: {density:.1%} · Graph rebuilt each day from the last '
            f'60-bar rolling Spearman correlation, keeping top-4 neighbours per node '
            f'with |ρ| ≥ 0.15.</div>',
            unsafe_allow_html=True,
        )

        # Feature values
        st.markdown(
            '<div class="section-title">Current Feature Values (input to model)</div>',
            unsafe_allow_html=True,
        )
        last = prediction.features_df[prediction.feature_nodes].iloc[-1]
        scaled_last = prediction.features_scaled_last[-1]
        feat_df = pd.DataFrame({
            "feature": prediction.feature_nodes,
            "raw value":     [f"{v: .5f}" for v in last.values],
            "scaled (0-1)":  [f"{v: .4f}" for v in scaled_last],
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True, height=540)

        # Architecture blurb
        st.markdown(
            '<div class="section-title">Architecture</div>', unsafe_allow_html=True,
        )
        st.markdown("""
<div style="font-family: var(--mono); font-size: 12px; color: var(--text); line-height: 1.7;">
<strong style="color: var(--accent);">HybridGATLSTMDyn</strong> — 69,101 trainable params<br>
Input: <code>[B, 20, 19, 1]</code> — 20-day sequence of 19 feature nodes<br>
Adjacency: <code>[B, 19, 19]</code> — per-sample, dynamic, top-4 Spearman<br>
GAT path: <code>Linear(1→16) → GAT(16→16) → GAT(16→4)</code> → last-step → gated<br>
LSTM path: <code>LSTM(19→64, 2 layers)</code> → last hidden state<br>
Fusion: <code>concat([LSTM(64); σ(α)·GAT(76)])</code> → 140-dim combined<br>
Heads: three MLPs for direction, 5-day return, 5-day vol<br>
Baseline: <strong>SimpleLSTM</strong> — same input, direction-only head, no graph
</div>
        """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 4: USER GUIDE
# -----------------------------------------------------------------------------
with tab_guide:
    st.markdown("""
<div style="font-family: var(--mono); font-size: 13px; color: var(--text); line-height: 1.8; max-width: 820px;">

<h3 style="color: var(--accent); letter-spacing: 0.1em;">READING THE DASHBOARD</h3>

<strong>Three signal cards.</strong> The <span style="color: var(--accent);">Ensemble</span>
is the primary signal (50/50 blend of GNN and LSTM probabilities, matching the
v3 notebook's backtest). GNN and LSTM cards are shown alongside for transparency.
When the GNN or LSTM disagrees with the Ensemble, that card is dimmed — this
is a disagreement cue, not an error.

<strong>Signal thresholds.</strong> By default:
<ul>
<li>LONG if p(up) &gt; 0.55</li>
<li>SHORT if p(up) &lt; 0.45</li>
<li>WAIT otherwise (model is indecisive — don't force a trade)</li>
</ul>
The notebook's backtest ran without a WAIT zone (every bar had to be filled).
A human trader benefits from the abstention option — tighten or loosen the
bands via the sidebar.

<strong>5-day forecast.</strong> The model emits three predictions:
<ul>
<li><strong>Direction</strong> — probability the close 5 trading days from now is higher than today's close</li>
<li><strong>Return</strong> — expected log-return over the same horizon, displayed as % and pips</li>
<li><strong>Volatility</strong> — daily standard deviation of log-returns over the next 5 days</li>
</ul>

<h3 style="color: var(--accent); letter-spacing: 0.1em; margin-top: 28px;">RISK PLAN MATH</h3>

Stop-loss and take-profit come from the model's predicted σ, not from historical volatility:

<pre style="background: var(--bg-1); padding: 14px; border: 1px solid var(--border); font-size: 12px;">
SL_distance = entry × (exp(2 × σ_daily) − 1)      # 2-sigma move
TP_distance = SL_distance × R:R                   # default R:R = 1.5
</pre>

This is the same formula the notebook's backtest uses. The dashboard shows
price levels and pip distances; position sizing (dollar amounts, leverage)
is deliberately out of scope.

<h3 style="color: var(--accent); letter-spacing: 0.1em; margin-top: 28px;">WHAT THE GAT GATE MEANS</h3>

σ(α) is a learnable scalar in (0, 1) that weights the GAT path against the LSTM.
It initialises at sigmoid(−2.0) ≈ 0.12 so the model starts LSTM-dominated.
During training the optimiser is free to move it up (graph adds value) or
leave it low (graph is noise). The learned value is a diagnostic of how much
the dynamic graph contributed on this dataset.

<h3 style="color: var(--accent); letter-spacing: 0.1em; margin-top: 28px;">LIMITATIONS</h3>

<ul>
<li><strong>Single-source data.</strong> Both training and inference read from the same MT5-exported daily CSV. No cross-source drift — but your results are only as current as the CSV is. Update it before each viva session.</li>
<li><strong>EUR/USD only.</strong> The model has no knowledge of other pairs, cross-currency effects, or fundamental macro events.</li>
<li><strong>Test accuracy ~51–54%.</strong> Forex daily direction is a noisy target. The system's value is as a decision aid, not a standalone edge.</li>
<li><strong>Regime shifts.</strong> The model cannot recognise structural breaks it wasn't trained on (e.g. a new central-bank regime). Treat low-conviction periods (WAIT signals) as the model admitting it doesn't know.</li>
<li><strong>No fundamentals.</strong> The model sees price-derived indicators only — not news, not rate decisions, not geopolitics.</li>
</ul>

<h3 style="color: var(--accent); letter-spacing: 0.1em; margin-top: 28px;">ACADEMIC USE ONLY</h3>

This is a Final Year Project dashboard built for research and demonstration.
It is not a financial product, it has not been validated for live trading,
and it is not a substitute for advice from a licensed professional. Forex
trading carries substantial risk of loss.

</div>
    """, unsafe_allow_html=True)
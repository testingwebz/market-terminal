import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go
import traceback

# 1. PAGE SETUP
st.set_page_config(page_title="Pro Market Terminal", layout="wide", initial_sidebar_state="collapsed")

st.title("🏛️ Pro Market Terminal")

# Updated default tickers
user_input = st.text_input(
    "Enter ticker symbols separated by commas (e.g., AAPL, 2222.SR, CIBR, SOL-USD):",
    "CIBR, 2222.SR, SOL-USD"
)

if user_input:
    tickers = [t.strip().upper() for t in user_input.split(',') if t.strip()]

    if tickers:
        st.caption("Fetching live institutional data...")
        tabs = st.tabs(tickers)

        for i, ticker in enumerate(tickers):
            with tabs[i]:
                try:
                    # Fetching Price History & Company Info
                    stock = yf.Ticker(ticker)
                    data = stock.history(period="6mo")
                    info = stock.info

                    if data.empty:
                        st.error(f"Could not retrieve data for {ticker}. Check the symbol.")
                        continue

                    # --- ADVANCED CALCULATIONS FOR METRICS ---
                    delta = data['Close'].diff()
                    gain = delta.clip(lower=0)
                    loss = -delta.clip(upper=0)
                    avg_gain = gain.ewm(com=13, adjust=False).mean()
                    avg_loss = loss.ewm(com=13, adjust=False).mean()
                    rs = avg_gain / avg_loss
                    current_rsi = 100 - (100 / (1 + rs.iloc[-1]))

                    # Linear Regression Prediction
                    recent_data = data.tail(25).copy()
                    recent_data['Day'] = np.arange(len(recent_data))
                    model = LinearRegression()
                    model.fit(recent_data[['Day']].values, recent_data['Close'].values)
                    predicted_price = model.predict(pd.DataFrame([[25]], columns=['Day']).values).item()

                    # --- EXTRACTIONS ---
                    current_price = float(data['Close'].iloc[-1])
                    company_name = info.get('shortName', ticker)
                    summary = info.get('longBusinessSummary', 'No corporate summary available for this asset.')
                    recommendation = info.get('recommendationKey', 'none').replace('_', ' ').title()
                    inst_own = info.get('heldPercentInstitutions', 0) * 100
                    short_ratio = info.get('shortRatio', 'N/A')

                    # --- UI: HEADER & WRITE-UP ---
                    st.subheader(company_name)
                    st.write(summary)
                    st.divider()

                    # --- UI: TOP METRICS ---
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Current Price", f"${current_price:.2f}")
                    col2.metric("Wall St Consensus", recommendation)
                    col3.metric("Inst. Ownership", f"{inst_own:.1f}%" if inst_own > 0 else "N/A")
                    col4.metric("AI 1-Day Target", f"${predicted_price:.2f}")

                    st.divider()

                    # --- UI: CHARTS (TradingView + RSI Gauge) ---
                    chart_col, gauge_col = st.columns([3, 1])

                    with chart_col:
                        st.markdown("**Advanced Interactive Chart**")
                        # INJECTING THE ACTUAL TRADINGVIEW WIDGET
                        tv_widget = f"""
                        <div class="tradingview-widget-container" style="height:100%;width:100%">
                          <div id="tradingview_{ticker}" style="height:400px;width:100%"></div>
                          <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
                          <script type="text/javascript">
                          new TradingView.widget({{
                            "autosize": true,
                            "symbol": "{ticker}",
                            "interval": "D",
                            "timezone": "Etc/UTC",
                            "theme": "dark",
                            "style": "1",
                            "locale": "en",
                            "enable_publishing": false,
                            "backgroundColor": "rgba(0, 0, 0, 0)",
                            "hide_top_toolbar": false,
                            "hide_legend": false,
                            "save_image": false,
                            "container_id": "tradingview_{ticker}"
                          }});
                          </script>
                        </div>
                        """
                        # Render the HTML widget in Streamlit
                        components.html(tv_widget, height=400)

                    with gauge_col:
                        st.markdown("**Momentum (RSI)**")
                        gauge = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=current_rsi,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            gauge={
                                'axis': {'range': [0, 100]},
                                'bar': {'color': "white"},
                                'steps': [
                                    {'range': [0, 30], 'color': "rgba(0, 255, 0, 0.3)"},
                                    {'range': [30, 70], 'color': "rgba(200, 200, 200, 0.1)"},
                                    {'range': [70, 100], 'color': "rgba(255, 0, 0, 0.3)"}
                                ]
                            }
                        ))
                        gauge.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=20),
                                            paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(gauge, use_container_width=True)

                    # --- UI: DEEP DIVE EXPANDERS ---
                    with st.expander("📊 Company Fundamentals & Smart Money"):
                        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
                        f_col1.metric("Market Cap",
                                      f"${info.get('marketCap', 0) / 1e9:.2f}B" if info.get('marketCap') else "N/A")
                        f_col2.metric("Trailing P/E", f"{info.get('trailingPE', 'N/A')}")
                        f_col3.metric("Short Ratio", short_ratio)
                        f_col4.metric("52-Week High", f"${info.get('fiftyTwoWeekHigh', 'N/A')}")

                except Exception as e:
                    st.error(f"Crash Detected on {ticker}: {e}")
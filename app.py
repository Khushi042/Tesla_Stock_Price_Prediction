import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Tesla Stock Price Prediction",
    layout="wide"
)

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #0E1117;
}

/* Main Title */
.main-title {
    color: #00E5FF;
    text-align: center;
    font-size: 3rem;
    font-weight: 800;
}

/* Subtitle */
.subtitle {
    color: #B0BEC5;
    text-align: center;
    font-size: 1.2rem;
    margin-bottom: 20px;
}

/* Section Headers */
.section-header {
    color: #FFB74D;
    font-weight: bold;
}

/* Container Styling */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #2D3748 !important;
    border-radius: 15px !important;
    padding: 15px !important;
    background-color: #161B22 !important;
}

/* Metrics */
[data-testid="metric-container"] {
    background-color: #1E293B;
    border-radius: 12px;
    padding: 15px;
    border: 1px solid #334155;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #161B22;
}

/* Tables */
[data-testid="stDataFrame"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

df = pd.read_csv("TSLA.csv")
df["Date"] = pd.to_datetime(df["Date"])

st.sidebar.title("Project Information")

st.sidebar.markdown("""
### Models Used
- SimpleRNN
- LSTM

### Forecast Horizon
- 1 Day
- 5 Days
- 10 Days
""")

st.markdown("""
<h1 style='
text-align:center;
color:#00E5FF;
font-size:48px;
font-weight:800;
'>
Tesla Stock Price Prediction
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<h4 style='
text-align:center;
color:#E0E0E0;
'>
SimpleRNN & LSTM Based Time Series Forecasting
</h4>
""", unsafe_allow_html=True)

with st.container(border=True):

    st.markdown(
    "<h3 style='color:#FFB74D;'> Dataset Preview</h3>",
    unsafe_allow_html=True
)

    st.dataframe(
        df.head(),
        use_container_width=True
    )

st.markdown("<br>", unsafe_allow_html=True)

with st.container(border=True):

    st.markdown(
    "<h3 style='color:#FFB74D;'> Dataset Information</h3>",
    unsafe_allow_html=True
)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
    f"""
    <div style="
    background:#1E293B;
    padding:20px;
    border-radius:12px;
    text-align:center;
    ">
    <h2 style="color:#00E5FF;">{df.shape[0]}</h2>
    <p style="color:white;">Rows</p>
    </div>
    """,
    unsafe_allow_html=True
)

    with col2:
        st.markdown(
    f"""
    <div style="
    background:#1E293B;
    padding:20px;
    border-radius:12px;
    text-align:center;
    ">
    <h2 style="color:#00E5FF;">{df.shape[1]}</h2>
    <p style="color:white;">Columns</p>
    </div>
    """,
    unsafe_allow_html=True
        )

st.markdown("<br>", unsafe_allow_html=True)

with st.container(border=True):

    st.subheader("Tesla Closing Price Trend")

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        df["Date"],
        df["Close"],
        linewidth=2
    )

    ax.set_title("Tesla Closing Price Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Closing Price")

    st.pyplot(fig)

st.markdown("<br>", unsafe_allow_html=True)

with st.container(border=True):

    st.subheader("Trading Volume")

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        df["Date"],
        df["Volume"],
        linewidth=2
    )

    ax.set_title("Tesla Trading Volume")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")

    st.pyplot(fig)

st.markdown("<br>", unsafe_allow_html=True)

comparison_df = pd.DataFrame({
    "Model": ["SimpleRNN", "LSTM"],
    "RMSE": [16.21, 29.46],
    "MAE": [10.54, 21.14],
    "R² Score": [0.9501, 0.8353]
})

with st.container(border=True):

    st.subheader("Model Performance Comparison")

    st.dataframe(
        comparison_df,
        use_container_width=True
    )

st.markdown("<br>", unsafe_allow_html=True)

forecast_df = pd.DataFrame({
    "Forecast Period": [
        "1 Day",
        "5 Days",
        "10 Days"
    ],
    "Predicted Closing Price": [
        718.22,
        709.37,
        677.36
    ]
})

with st.container(border=True):

    st.subheader("Future Forecast Results")

    st.table(forecast_df)

st.markdown("<br>", unsafe_allow_html=True)

future_predictions = [
    718.22,
    738.26,
    723.80,
    724.50,
    709.37,
    709.20,
    688.80,
    693.10,
    678.40,
    677.36
]

with st.container(border=True):

    st.subheader("10-Day Forecast Trend")

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        range(1,11),
        future_predictions,
        marker="o",
        linewidth=2
    )

    ax.set_title("Tesla Stock Forecast for Next 10 Days")
    ax.set_xlabel("Future Days")
    ax.set_ylabel("Predicted Closing Price")

    ax.grid(True)

    st.pyplot(fig)

st.markdown("<br>", unsafe_allow_html=True)

with st.container(border=True):

    st.subheader("Conclusion")

    st.success("""
The SimpleRNN model outperformed the LSTM model on the Tesla stock dataset.

Performance Summary:
- Lower RMSE
- Lower MAE
- Higher R² Score

The forecast suggests a gradual downward trend in Tesla's stock price over the next 10 trading days.
""")
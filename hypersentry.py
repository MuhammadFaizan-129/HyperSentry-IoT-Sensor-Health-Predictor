import sys
import io

class TorchStderrFilter(io.StringIO):
    def write(self, s):
        if ("torch.classes" in s) or ("__path__._path" in s):
            return
        sys.__stderr__.write(s)
    def flush(self):
        sys.__stderr__.flush()

sys.stderr = TorchStderrFilter()

import warnings
def _filter_torch_classes_warnings(message, category, filename, lineno, file=None, line=None):
    if "torch.classes" in str(message) or "__path__._path" in str(message):
        return True
    return False
warnings.filterwarnings("ignore")
warnings.showwarning = lambda *args, **kwargs: None
warnings.filters.insert(0, ("ignore", None, Warning, None, 0, _filter_torch_classes_warnings))

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import random
from functools import lru_cache
import logging
import numpy as np
import io
from streamlit_autorefresh import st_autorefresh
from datetime import datetime
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Suppress torch.classes log messages globally
class TorchClassesFilter(logging.Filter):
    def filter(self, record):
        msg = str(record.getMessage())
        return ("torch.classes" not in msg) and ("__path__._path" not in msg)
logging.getLogger().addFilter(TorchClassesFilter())

# Simulated model with trend-based 48-hour prediction and causal AI
class GlobalModel:
    def __init__(self):
        """Initialize model with history for trend analysis and causal AI."""
        self.sensor_history = []
        self.risk_ema = 0.0  # Exponential moving average for risk
        self.alpha = 0.3  # Smoothing factor for EMA
        self.consecutive_high_risk = 0  # Counter for persistent high-risk readings
        self.high_risk_threshold = 3  # Require 3 consecutive high-risk readings for alert

        # Phase 2: Develop failure prediction models (Causal AI with pgmpy)
        self.model = DiscreteBayesianNetwork([
            ('Load', 'Temp'),
            ('Load', 'Vibration'),
            ('Temp', 'Risk'),
            ('Vibration', 'Risk'),
            ('Voltage', 'Risk'),
            ('Humidity', 'Risk')
        ])

        # Define Conditional Probability Distributions (CPDs) - discretized states: low (0), high (1)
        cpd_load = TabularCPD(variable='Load', variable_card=2, values=[[0.7], [0.3]])
        cpd_temp = TabularCPD(variable='Temp', variable_card=2, 
                              values=[[0.8, 0.4], [0.2, 0.6]],
                              evidence=['Load'], evidence_card=[2])
        cpd_vibration = TabularCPD(variable='Vibration', variable_card=2, 
                                   values=[[0.9, 0.5], [0.1, 0.5]],
                                   evidence=['Load'], evidence_card=[2])
        cpd_voltage = TabularCPD(variable='Voltage', variable_card=2, values=[[0.6], [0.4]])
        cpd_humidity = TabularCPD(variable='Humidity', variable_card=2, values=[[0.7], [0.3]])
        cpd_risk = TabularCPD(
            variable='Risk', 
            variable_card=2,
            values=[
                [0.9, 0.8, 0.7, 0.6, 0.8, 0.7, 0.6, 0.5, 0.7, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.3],  # P(Risk=0)
                [0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.7]   # P(Risk=1)
            ],
            evidence=['Temp', 'Vibration', 'Voltage', 'Humidity'],
            evidence_card=[2, 2, 2, 2]
        )

        self.model.add_cpds(cpd_load, cpd_temp, cpd_vibration, cpd_voltage, cpd_humidity, cpd_risk)
        self.model.check_model()

        # Inference engine for causal queries
        self.infer = VariableElimination(self.model)

    def predict(self, sensor_data: dict, risk_threshold: float) -> dict:
        """Predict risk 48 hours ahead based on sensor trends and causal inference."""
        self.sensor_history.append(sensor_data)
        if len(self.sensor_history) > 50:
            self.sensor_history.pop(0)

        # Phase 2: Use causal model for base risk calculation
        evidence = {
            'Load': 1 if sensor_data['load'] > 0.5 else 0,
            'Temp': 1 if sensor_data['temp'] > 60 else 0,
            'Vibration': 1 if sensor_data['vibration'] > 0.5 else 0,
            'Voltage': 1 if sensor_data['voltage'] < 3.5 else 0,
            'Humidity': 1 if sensor_data['humidity'] > 50 else 0
        }
        risk_query = self.infer.query(variables=['Risk'], evidence=evidence)
        base_risk = risk_query.values[1]  # Probability of high risk

        # Analyze trends for 48-hour prediction
        if len(self.sensor_history) >= 5:
            temp_trend = np.polyfit(range(5), [d["temp"] for d in self.sensor_history[-5:]], 1)[0]
            vib_trend = np.polyfit(range(5), [d["vibration"] for d in self.sensor_history[-5:]], 1)[0]
            if temp_trend > 0.5:
                base_risk += 0.2
            if vib_trend > 0.01:
                base_risk += 0.15
            base_risk = min(base_risk, 1.0)

        # Update EMA for smoothed risk
        self.risk_ema = self.alpha * base_risk + (1 - self.alpha) * self.risk_ema if self.risk_ema else base_risk

        # Stabilize alerts with persistence check
        if self.risk_ema >= risk_threshold:
            self.consecutive_high_risk += 1
        else:
            self.consecutive_high_risk = 0

        alert = "YES" if self.consecutive_high_risk >= self.high_risk_threshold else "NO"
        return {"risk_48h": self.risk_ema, "alert": alert}

GLOBAL_MODEL = GlobalModel()

# Phase 3: Create simulation environment
SENSORS = ["load", "temp", "vibration", "voltage", "humidity"]

@lru_cache(maxsize=100)
def simulate_sensor_data() -> dict:
    """Generate synthetic sensor readings with correlations for simulation environment."""
    load = round(random.uniform(0, 1), 2)
    temp = round(random.uniform(20, 90) + load * 20, 2)
    vibration = round(random.uniform(0, 1) + load * 0.5, 2)
    voltage = round(random.uniform(2.5, 4.5) - vibration * 0.3, 2)
    humidity = round(random.uniform(20, 80), 2)
    return {
        "load": min(load, 1.0),
        "temp": min(temp, 90),
        "vibration": min(vibration, 1.0),
        "voltage": max(voltage, 2.5),
        "humidity": humidity,
    }

NUM_DEVICES = 60

def simulate_all_devices() -> list:
    """Simulate sensor data for all devices."""
    return [
        {"device_id": i, **simulate_sensor_data()}
        for i in range(NUM_DEVICES)
    ]

def predict_all_devices(devices_data, risk_threshold):
    """Run prediction for all devices and return results."""
    results = []
    for device in devices_data:
        model = GlobalModel()
        pred = model.predict(device, risk_threshold)
        results.append({
            "Device": device["device_id"],
            "Load": device["load"],
            "Temp (°C)": device["temp"],
            "Vibration": device["vibration"],
            "Voltage (V)": device["voltage"],
            "Humidity (%)": device["humidity"],
            "Risk (48h)": pred.get("risk_48h", 0.0),
            "Alert": pred.get("alert", "NO")
        })
    return results

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Streamlit configuration
st.set_page_config(
    page_title="HyperSentry Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://x.ai',
        'Report a bug': 'https://x.ai',
        'About': "HyperSentry: AI-powered IoT failure prediction system"
    }
)

# Custom CSS for professional dashboard look with dark green primary color
st.markdown("""
    <style>
    .stApp {
        background-color: var(--background-color);
        color: var(--text-color);
        font-family: 'Arial', sans-serif;
    }
    [data-theme="light"] {
        --background-color: #f4f6f9;
        --text-color: #1a1a1a;
        --primary-color: #065f46;
        --card-bg: #ffffff;
        --shadow: 0 2px 8px rgba(0,0,0,0.08);
        --border-color: #e0e0e0;
    }
    [data-theme="dark"] {
        --background-color: #1e2125;
        --text-color: #d1d5db;
        --primary-color: #047857;
        --card-bg: #2d333b;
        --shadow: 0 2px 8px rgba(0,0,0,0.3);
        --border-color: #444c56;
    }
    .stButton > button {
        background-color: var(--primary-color);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 20px;
        font-size: 14px;
        font-weight: 500;
        transition: all 0.2s ease;
        box-shadow: var(--shadow);
    }
    .stButton > button:hover {
        background-color: #064e3b;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .dataframe {
        border: 1px solid var(--border-color);
        border-radius: 8px;
        overflow: hidden;
        background-color: var(--card-bg);
        box-shadow: var(--shadow);
    }
    .fade-in {
        animation: fadeIn 0.5s ease-in-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        padding: 10px 20px;
        border-radius: 6px;
        color: var(--text-color);
        background-color: var(--card-bg);
        margin-right: 4px;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: var(--primary-color);
        color: white;
        font-weight: 500;
        box-shadow: var(--shadow);
    }
    .welcome-box, .card {
        background-color: var(--card-bg);
        padding: 16px;
        border-radius: 8px;
        border: 1px solid var(--border-color);
        box-shadow: var(--shadow);
        margin-bottom: 16px;
    }
    .header-bar {
        background-color: var(--primary-color);
        color: white;
        padding: 12px 16px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 16px;
        box-shadow: var(--shadow);
    }
    .header-bar h1 {
        margin: 0;
        font-size: 22px;
        font-weight: 600;
    }
    .header-bar span {
        font-size: 14px;
        font-weight: 400;
        opacity: 0.9;
    }
    .metric-card {
        background-color: var(--card-bg);
        padding: 12px;
        border-radius: 8px;
        border: 1px solid var(--border-color);
        box-shadow: var(--shadow);
        text-align: center;
        margin: 8px 0;
    }
    .metric-card h4 {
        margin: 0;
        font-size: 14px;
        color: var(--text-color);
        font-weight: 500;
    }
    .metric-card p {
        margin: 4px 0 0;
        font-size: 18px;
        font-weight: 600;
        color: var(--primary-color);
    }
    h2, h3, h4 {
        color: var(--text-color);
    }
    .stSlider > div > div > div > div {
        background-color: var(--primary-color);
    }
    .stSelectbox > div > div {
        border: 1px solid var(--border-color);
        border-radius: 6px;
    }
    </style>
""", unsafe_allow_html=True)

# Header bar
st.markdown(
    """
    <div class="header-bar fade-in">
        <h1>HyperSentry Dashboard</h1>
        <span>AI-Powered IoT Failure Prediction</span>
    </div>
    """,
    unsafe_allow_html=True
)

# Welcome message with PDF info
st.markdown(
    """
    <div class="welcome-box fade-in">
        <h2>HyperSentry Overview</h2>
        <p>HyperSentry is an AI-powered IoT failure prediction system that prevents system-wide collapses from sensor failures. It provides 48-hour advance warnings with auto-remediation, integrated with HyperNym's IoTility platform. Potential savings: $220K+/year per major client.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Technical Approach section
st.markdown(
    """
    <div class="card fade-in">
        <h3>Technical Approach</h3>
        <ol>
            <li>Causal AI models to detect failure chains</li>
            <li>Digital twin simulations for risk visualization</li>
            <li>Integration with HyperNym's IoTility platform</li>
            <li>Phase 1 prototype ready in 4 weeks</li>
        </ol>
    </div>
    """,
    unsafe_allow_html=True
)

# Next Steps section
st.markdown(
    """
    <div class="card fade-in">
        <h3>Next Steps</h3>
        <ol>
            <li>Align with engineering team for data access</li>
            <li>Develop failure prediction models (Week 2)</li>
            <li>Create simulation environment (Week 3)</li>
            <li>Client demo preparation (Week 4)</li>
        </ol>
    </div>
    """,
    unsafe_allow_html=True
)

# Sidebar controls
with st.sidebar:
    st.header("Control Panel")
    poll_interval = st.slider(
        "Data Refresh Interval (seconds)", 
        0.5, 5.0, 1.0, step=0.5, 
        key="poll_interval",
        help="Set the frequency for updating sensor data."
    )
    risk_threshold = st.slider(
        "Risk Alert Threshold", 
        0.0, 1.0, 0.6, step=0.05, 
        key="risk_threshold",
        help="Set the risk level for triggering alerts if sustained."
    )
    history_length = st.slider(
        "Historical Data Points", 
        10, 100, 50, step=10, 
        key="history_length",
        help="Number of historical data points to display."
    )
    high_risk_threshold = st.slider(
        "Consecutive High-Risk Readings", 
        1, 10, 3, step=1, 
        key="high_risk_threshold",
        help="Number of consecutive high-risk readings to trigger an alert."
    )
    theme = st.selectbox(
        "Interface Theme", 
        ["Light", "Dark"], 
        index=1, 
        key="theme",
        help="Choose between light and dark interface themes."
    )
    export_format = st.selectbox(
        "Data Export Format", 
        ["CSV", "Excel"], 
        key="export_format",
        help="Select format for exporting historical data."
    )
    if st.button("Export Data", key="export_btn"):
        st.session_state["export"] = True
    if "monitoring_paused" not in st.session_state:
        st.session_state.monitoring_paused = False
    if st.button("Pause Monitoring" if not st.session_state.monitoring_paused else "Resume Monitoring", key="toggle_monitoring"):
        st.session_state.monitoring_paused = not st.session_state.monitoring_paused
    st.markdown(f'<body data-theme="{theme.lower()}"></body>', unsafe_allow_html=True)
    st.divider()
    st.header("About HyperSentry")
    st.markdown("An AI-powered IoT failure prediction system with 48-hour advance warnings, integrated with HyperNym's IoTility platform.")

# Update high_risk_threshold dynamically
GLOBAL_MODEL.high_risk_threshold = high_risk_threshold

# Initialize session state
if "sensor_history" not in st.session_state:
    st.session_state.sensor_history = []
if "risk_history" not in st.session_state:
    st.session_state.risk_history = []

# Auto-refresh setup
refresh_interval = int(poll_interval * 1000) if not st.session_state.monitoring_paused else 0
count = st_autorefresh(interval=refresh_interval, key="refresh_counter")

# Visualization functions
def create_gauge(risk: float, threshold: float) -> go.Figure:
    """Create a risk gauge with dynamic threshold for 48-hour failure prediction."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=risk,
            delta={'reference': threshold, 'increasing': {'color': "#ef4444"}, 'decreasing': {'color': "#10b981"}},
            title={"text": "48-Hour Risk", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 1], "tickwidth": 1},
                "bar": {"color": "#ef4444" if risk >= threshold else "#10b981", "thickness": 0.3},
                "steps": [
                    {"range": [0, 0.3], "color": "#10b981"},
                    {"range": [0.3, 0.6], "color": "#facc15"},
                    {"range": [0.6, 1], "color": "#ef4444"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 3},
                    "thickness": 0.75,
                    "value": threshold,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark" if theme == "Dark" else "plotly",
        margin=dict(l=20, r=20, t=40, b=20),
        height=280,
    )
    return fig

def create_multi_line_chart(history_df: pd.DataFrame) -> go.Figure:
    """Create a multi-line chart for sensor trends."""
    if history_df.empty:
        return go.Figure()
    fig = px.line(
        history_df,
        x="timestamp",
        y=SENSORS,
        title="Sensor Trends",
        template="plotly_dark" if theme == "Dark" else "plotly",
    )
    fig.update_layout(
        hovermode="x unified",
        legend_title="Sensors",
        xaxis_title="Time",
        yaxis_title="Value",
        margin=dict(l=20, r=20, t=40, b=20),
        font=dict(size=12),
    )
    return fig

def create_radar_chart(sensor_data: dict) -> go.Figure:
    """Create a radar chart for current sensor values."""
    values = [sensor_data[s] for s in SENSORS]
    normalized = [v / max_range for v, max_range in zip(values, [1, 90, 1, 4.5, 80])]
    fig = go.Figure(data=go.Scatterpolar(
        r=normalized,
        theta=[s.capitalize() for s in SENSORS],
        fill='toself',
        name='Current Sensors',
        line=dict(color="#047857" if theme == "Dark" else "#065f46"),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        title="Sensor Profile",
        template="plotly_dark" if theme == "Dark" else "plotly",
        margin=dict(l=20, r=20, t=40, b=20),
        height=280,
    )
    return fig

def create_heatmap(history_df: pd.DataFrame) -> go.Figure:
    """Create a correlation heatmap for sensor failure chain analysis."""
    if history_df.empty:
        return go.Figure()
    corr = history_df[SENSORS].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Sensor Correlation Analysis",
        color_continuous_scale="RdBu_r",
    )
    fig.update_layout(
        template="plotly_dark" if theme == "Dark" else "plotly",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig

def create_digital_twin(history_df: pd.DataFrame) -> go.Figure:
    """Create a 3D digital twin simulation for risk visualization."""
    if history_df.empty:
        return go.Figure()
    fig = px.scatter_3d(
        history_df,
        x='temp',
        y='vibration',
        z='load',
        color='risk_48h',
        size='risk_48h',
        title="3D Risk Visualization",
        template="plotly_dark" if theme == "Dark" else "plotly",
        color_continuous_scale="RdYlGn_r"
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=20),
        scene=dict(
            xaxis_title='Temperature (°C)',
            yaxis_title='Vibration',
            zaxis_title='Load'
        )
    )
    return fig

def generate_ai_insights(history_df: pd.DataFrame, risk: float, threshold: float, alert: str) -> str:
    """Generate AI-powered insights for 48-hour failure prediction."""
    if history_df.empty:
        return "Collecting data for analysis..."
    trends = []
    for sensor in SENSORS:
        if len(history_df) > 1:
            trend = np.polyfit(range(len(history_df)), history_df[sensor], 1)[0]
            if trend > 0.01:
                trends.append(f"{sensor.capitalize()} is trending upward.")
            elif trend < -0.01:
                trends.append(f"{sensor.capitalize()} is trending downward.")
    
    high_risk = alert == "YES"
    summary = f"Risk Assessment (48h): {'High' if high_risk else 'Low'} (Current: {risk:.2f}, Threshold: {threshold:.2f})\n"
    summary += "Key Trends: " + (" ".join(trends) if trends else "No significant trends observed.\n")
    if high_risk:
        summary += f"Alert Triggered: {GLOBAL_MODEL.consecutive_high_risk} consecutive high-risk readings (Threshold: {GLOBAL_MODEL.high_risk_threshold}).\n"
        summary += "Recommendation: Immediate inspection of temperature and vibration sensors is advised. Auto-remediation initiated.\n"
    else:
        summary += "Recommendation: System operating within normal parameters. Continue monitoring.\n"
    
    anomalies = [s for s in SENSORS if history_df[s].iloc[-1] > history_df[s].mean() + 2 * history_df[s].std()]
    if anomalies:
        summary += f"Anomalies Detected: {', '.join(anomalies).capitalize()}. Investigate for potential failure indicators.\n"
    
    return summary

# Business impact section from PDF
st.markdown(
    """
    <div class="card fade-in">
        <h3>Business Impact</h3>
        <ul>
            <li>40% reduction in system failures</li>
            <li>$220K+/year savings per major client</li>
            <li>Enhanced competitive advantage</li>
            <li>New revenue stream from predictive maintenance contracts</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True
)

# Main dashboard update logic
try:
    if not st.session_state.monitoring_paused:
        all_devices_data = simulate_all_devices()
        all_devices_results = predict_all_devices(all_devices_data, risk_threshold)

        sensor_data = all_devices_data[0]
        pred = all_devices_results[0]
        risk = pred.get("Risk (48h)", 0.0)
        alert = pred.get("Alert", "NO")

        if alert == "YES":
            st.warning("High Risk Detected: Auto-remediation initiated (cooling system and vibration dampeners activated).")

        record = {
            "timestamp": datetime.now(),
            **sensor_data,
            "risk_48h": risk,
            "alert": alert
        }
        st.session_state.sensor_history.append(record)
        st.session_state.risk_history.append(risk)
        
        if len(st.session_state.sensor_history) > history_length:
            st.session_state.sensor_history = st.session_state.sensor_history[-history_length:]
            st.session_state.risk_history = st.session_state.risk_history[-history_length:]

        devices_df = pd.DataFrame(all_devices_results)
        styled_devices_df = devices_df.style.map(
            lambda v: "background-color: #ef4444; color: white;" if v == "YES" else "",
            subset=["Alert"]
        ).format(
            formatter="{:.2f}",
            subset=["Load", "Temp (°C)", "Vibration", "Voltage (V)", "Humidity (%)", "Risk (48h)"]
        )

        avg_risk = np.mean(devices_df["Risk (48h)"]) if not devices_df.empty else 0.0
        history_df = pd.DataFrame(st.session_state.sensor_history) if st.session_state.sensor_history else pd.DataFrame()

    else:
        all_devices_data = simulate_all_devices()
        all_devices_results = predict_all_devices(all_devices_data, risk_threshold)
        devices_df = pd.DataFrame(all_devices_results)
        styled_devices_df = devices_df.style.map(
            lambda v: "background-color: #ef4444; color: white;" if v == "YES" else "",
            subset=["Alert"]
        ).format(
            formatter="{:.2f}",
            subset=["Load", "Temp (°C)", "Vibration", "Voltage (V)", "Humidity (%)", "Risk (48h)"]
        )
        risk = np.mean(devices_df["Risk (48h)"]) if not devices_df.empty else 0.0
        alert = "NO"
        sensor_data = all_devices_data[0] if all_devices_data else simulate_sensor_data()
        avg_risk = risk
        history_df = pd.DataFrame(st.session_state.sensor_history) if st.session_state.sensor_history else pd.DataFrame()

    # Display key metrics
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card fade-in">
                <h4>Risk Threshold</h4>
                <p>{risk_threshold:.2f}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card fade-in">
                <h4>Consecutive High-Risk Readings</h4>
                <p>{high_risk_threshold}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Layout with tabs
    with st.container():
        tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Analytics", "Insights", "Digital Twin"])
        
        with tab1:
            col1, col2 = st.columns([3, 2])
            with col1:
                st.subheader("Current Sensor Readings")
                st.dataframe(styled_devices_df, use_container_width=True)
                st.markdown(f"<div class='card fade-in'>Average Risk (All Devices): {avg_risk:.2f}</div>", unsafe_allow_html=True)
            with col2:
                st.plotly_chart(create_gauge(risk, risk_threshold), use_container_width=True)
                st.plotly_chart(create_radar_chart(sensor_data), use_container_width=True)

        with tab2:
            st.subheader("Sensor Trends & Correlations")
            st.plotly_chart(create_multi_line_chart(history_df), use_container_width=True)
            st.plotly_chart(create_heatmap(history_df), use_container_width=True)
            st.subheader("Historical Data")
            st.dataframe(history_df.drop(columns=["alert"], errors="ignore"), use_container_width=True)

        with tab3:
            st.subheader("AI-Powered Insights")
            insights = generate_ai_insights(history_df, risk, risk_threshold, alert)
            st.markdown(f"<div class='card fade-in'>{insights}</div>", unsafe_allow_html=True)
            if not history_df.empty:
                st.subheader("Statistical Summary")
                stats_df = history_df[SENSORS + ["risk_48h"]].describe().transpose()
                st.dataframe(stats_df, use_container_width=True)

        with tab4:
            st.subheader("Digital Twin Simulation")
            st.plotly_chart(create_digital_twin(history_df), use_container_width=True)

    # Handle export
    if "export" in st.session_state and st.session_state["export"]:
        try:
            if export_format == "CSV":
                csv = history_df.to_csv(index=False)
                st.download_button("Download CSV", csv, "history_data.csv", "text/csv", key="download_csv")
            elif export_format == "Excel":
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    history_df.to_excel(writer, index=False)
                st.download_button("Download Excel", output.getvalue(), "history_data.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="download_excel")
            st.session_state["export"] = False
        except Exception as e:
            logger.error(f"Export error: {str(e)}")
            st.error(f"Export failed: {str(e)}")

except Exception as e:
    logger.error(f"Dashboard update error: {str(e)}")
    st.error(f"Error updating dashboard: {str(e)}. Retrying on next refresh.")

# Stop button
if st.button("Stop Monitoring", key="stop_btn"):
    st.session_state.monitoring_paused = True
    st.info("Monitoring paused. Use the 'Resume Monitoring' button in the sidebar to restart.")
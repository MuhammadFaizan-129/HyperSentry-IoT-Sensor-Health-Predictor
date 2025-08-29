import streamlit as st
import requests, os

from hyperSentry.causal import infer_failure_chain
from hyperSentry.dashboard.widgets import show_business_metrics, show_digital_twin_preview
from hyperSentry.utils.autoremediation import perform_autoremediate

st.set_page_config(page_title="HyperSentry Dashboard", layout="wide")

st.title("HyperSentry Dashboard")

api_url = st.text_input("API URL","http://localhost:8000")

sensor_vals = {
    "temp": st.slider("Temperature",0.0,100.0,30.0),
    "vibration": st.slider("Vibration",0.0,10.0,1.0),
    "voltage": st.slider("Voltage",0.0,5.0,2.5),
    "humidity": st.slider("Humidity",0.0,100.0,50.0),
    "load": st.slider("Load",0.0,1.0,0.3),
}

if st.button("Predict Risk"):
    try:
        r = requests.post(f"{api_url}/predict", json=sensor_vals)
        res = r.json()
        st.json(res)
        chain = infer_failure_chain(sensor_vals)
        st.write("Likely failure chain:",chain)
        show_digital_twin_preview(sensor_vals)
    except Exception as e:
        st.error(str(e))

if st.button("Auto-Remediate"):
    res = perform_autoremediate("device-123",{"action":"reset"}, use_iotility=False)
    st.json(res)

show_business_metrics()

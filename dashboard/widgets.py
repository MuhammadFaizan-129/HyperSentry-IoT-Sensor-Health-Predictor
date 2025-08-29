import streamlit as st
import matplotlib.pyplot as plt
from hyperSentry.business_metrics import project_savings
from hyperSentry.digital_twin import simulate_forward

def show_business_metrics():
    st.subheader("Business Metrics Projection")
    cost = st.number_input("Annual cost per failure ($)",10000,1000000,220000,10000)
    failures = st.number_input("Failures per year",1,100,10,1)
    reduction = st.slider("Reduction %",0,100,40)
    res = project_savings(cost, failures, reduction)
    st.metric("Projected Savings ($/year)",f"{res['savings']:.2f}")

def show_digital_twin_preview(current):
    st.subheader("Digital Twin Simulation (48h)")
    res = simulate_forward(current)
    fig, ax = plt.subplots()
    ax.plot(res["mean"],label="Mean Risk")
    ax.plot(res["pct90"],label="90th Percentile Risk")
    ax.set_xlabel("Hours")
    ax.set_ylabel("Risk")
    ax.legend()
    st.pyplot(fig)

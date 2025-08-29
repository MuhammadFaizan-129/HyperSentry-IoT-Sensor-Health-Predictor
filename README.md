# HyperSentry — Causal IoT Failure Prediction (Prototype)

This is a minimalist-but-complete prototype that matches the HyperSentry blueprint:
- **Causal AI** using a learned Bayesian Network (pgmpy) and causal effect estimation with DoWhy.
- **Digital Twin Simulation** dashboard in Streamlit that visualizes sensor nodes, health, and predicted failure chains.
- **48-hour Advance Warning** classification target is `failure_in_48h` from simulated IoT time-series.
- **Auto-Remediation** logic emits a remediation command whenever prediction risk exceeds threshold.
- **Integration Readiness**: Clean FastAPI with `/predict` and `/simulate` plus a Streamlit dashboard. Easily embeddable with HyperNym IoTility.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Start API
uvicorn hyperSentry.app:app --host 0.0.0.0 --port 8000 --reload
# Start dashboard (separate terminal)
streamlit run hyperSentry/dashboard/streamlit_app.py
```

## Endpoints
- `POST /simulate` — regenerates sample IoT data and retrains the causal + predictive models.
- `POST /predict` — takes latest sensor readings and returns failure risk for the next **48 hours**, plus a causal explanation and remediation action (if applicable).

## Files
- `hyperSentry/app.py` — FastAPI app with endpoints and remediation logic.
- `hyperSentry/modeling.py` — data simulation, causal graph learning, predictive model, causal effect estimation.
- `hyperSentry/dashboard/streamlit_app.py` — digital twin dashboard.
- `hyperSentry/utils/remediation.py` — remediation command emitter.
- `requirements.txt` — dependencies.

## Notes
- This prototype trains on synthetic data to demonstrate the full system. Replace `simulate_data()` with real IoT streams and retrain.
- The causal graph is learned from data via `HillClimbSearch + BicScore` and used for causal effect estimation via DoWhy backdoor criterion where applicable.

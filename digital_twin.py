import numpy as np

def simulate_forward(current: dict, hours=48, dt_hours=1.0, n_sims=50):
    horizon = int(hours/dt_hours)
    sims = []
    for _ in range(n_sims):
        cur = current.copy()
        risk_series = []
        for _ in range(horizon):
            for k in cur:
                cur[k] += np.random.normal(0, 0.01*max(cur[k],1))
            risk = np.mean(list(cur.values()))/100.0
            risk_series.append(risk)
        sims.append(risk_series)
    sims = np.array(sims)
    mean_risk = sims.mean(axis=0).tolist()
    pct90 = np.percentile(sims,90,axis=0).tolist()
    return {"mean": mean_risk, "pct90": pct90, "raw": sims.tolist()}

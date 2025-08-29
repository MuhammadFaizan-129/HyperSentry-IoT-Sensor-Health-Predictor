from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Dict, Any
from .modeling import GLOBAL_MODEL
from .utils.remediation import emit_remediation

app = FastAPI(title="HyperSentry API", version="1.0.0", description="Causal IoT failure prediction with 48h horizon")

class PredictIn(BaseModel):
    load: float = Field(..., ge=0, le=1)
    temp: float
    vibration: float
    voltage: float
    humidity: float
    auto_remediate: bool = False

@app.post("/predict")
def predict(inp: PredictIn) -> Dict[str, Any]:
    reading = inp.model_dump()
    auto = reading.pop("auto_remediate", False)
    res = GLOBAL_MODEL.predict(reading)
    res["failure_chain"] = GLOBAL_MODEL.most_probable_fail_chain(reading)
    if auto and res["risk_48h"] >= 0.6:
        cmd = {
            "action": "THROTTLE_LOAD",
            "amount": 0.15,
            "reason": "High 48h failure risk",
            "failure_chain": res["failure_chain"]
        }
        path = emit_remediation(cmd)
        res["remediation"] = {"issued": True, "command": cmd, "log_path": path}
    else:
        res["remediation"] = {"issued": False}
    return res

class SimulateIn(BaseModel):
    n_devices: int = 50
    hours: int = 7*24

@app.post("/simulate")
def simulate(cfg: SimulateIn) -> Dict[str, Any]:
    # Re-train on new simulation
    from . import modeling as M
    M.GLOBAL_MODEL = M.HyperSentryModel()  # fresh model with simulated data
    return {"status": "ok", "message": "Simulation regenerated and model retrained."}

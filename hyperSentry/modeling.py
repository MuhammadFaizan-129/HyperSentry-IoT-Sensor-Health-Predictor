# modeling.py
import os
import pickle
import pandas as pd
from pgmpy.estimators import HillClimbSearch

# --- Flexible Bayesian model import ---
try:
    from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
except ImportError:
    from pgmpy.models import BayesianNetwork

# --- Flexible import for scoring (pgmpy API changes across versions) ---
try:
    from pgmpy.estimators import BicScore
except ImportError:
    try:
        from pgmpy.estimators import BIC as BicScore
    except ImportError:
        from pgmpy.estimators import K2Score as BicScore


class CausalBayesianModel:
    def __init__(self):
        self.model = None
        self.fitted = False

    def fit(self, data: pd.DataFrame):
        """Learn a Bayesian Network structure and fit CPDs."""
        print("🔎 Running HillClimbSearch with scoring...")
        hc = HillClimbSearch(data)
        best_model = hc.estimate(scoring_method=BicScore(data), max_iter=2000)

        self.model = BayesianNetwork(best_model.edges())
        self.model.fit(data)
        self.fitted = True
        print("✅ Bayesian Network trained with edges:", list(self.model.edges()))

    def predict(self, evidence: dict):
        """Return dict with risk of failure in 48h."""
        if not self.fitted:
            raise RuntimeError("Model not trained. Run fit() first.")
        try:
            from pgmpy.inference import VariableElimination
            infer = VariableElimination(self.model)
            q = infer.query(variables=["failure_in_48h"], evidence=evidence)
            risk = float(q.values[1]) if q is not None else 0.0
            return {"risk_48h": risk}
        except Exception as e:
            print("⚠️ Prediction error:", e)
            return {"risk_48h": 0.0}

    def most_probable_fail_chain(self, evidence: dict):
        """Return parent features most directly influencing failure_in_48h."""
        if not self.fitted:
            return []
        try:
            return [u for (u, v) in self.model.edges() if v == "failure_in_48h"]
        except Exception:
            return []

    def save(self, path="hyperSentry/model.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"💾 Model saved to {path}")

    @staticmethod
    def load(path="hyperSentry/model.pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)


# --- Global model instance ---
if os.path.exists("hyperSentry/model.pkl"):
    print("📂 Loading existing model.pkl...")
    GLOBAL_MODEL = CausalBayesianModel.load("hyperSentry/model.pkl")
else:
    print("⚠️ No model.pkl found, GLOBAL_MODEL is untrained.")
    GLOBAL_MODEL = CausalBayesianModel()

import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Load the dataset
df = pd.read_csv(
    r"C:\Users\FAIZAN\Desktop\Metis\HyperSentry_Prototype\hyperSentry\data\iot_sample_7days_60devices.csv"
)

# Discretize features for causal model (matching dashboard logic)
def discretize(row):
    return {
        "Load": 1 if row["load"] > 0.5 else 0,
        "Temp": 1 if row["temp"] > 60 else 0,
        "Vibration": 1 if row["vibration"] > 0.5 else 0,
        "Voltage": 1 if row["voltage"] < 3.5 else 0,
        "Humidity": 1 if row["humidity"] > 50 else 0,
    }

data = df.apply(discretize, axis=1, result_type="expand")

# Build Bayesian Network (matching dashboard logic)
model = DiscreteBayesianNetwork([
    ('Load', 'Temp'),
    ('Load', 'Vibration'),
    ('Temp', 'Risk'),
    ('Vibration', 'Risk'),
    ('Voltage', 'Risk'),
    ('Humidity', 'Risk')
])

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
        [0.9, 0.8, 0.7, 0.6, 0.8, 0.7, 0.6, 0.5, 0.7, 0.6, 0.5, 0.4, 0.6, 0.5, 0.4, 0.3],
        [0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6, 0.4, 0.5, 0.6, 0.7]
    ],
    evidence=['Temp', 'Vibration', 'Voltage', 'Humidity'],
    evidence_card=[2, 2, 2, 2]
)

model.add_cpds(cpd_load, cpd_temp, cpd_vibration, cpd_voltage, cpd_humidity, cpd_risk)
model.check_model()

infer = VariableElimination(model)

# Predict risk for each row (matches dashboard logic)
df["risk_48h"] = [
    infer.query(variables=["Risk"], evidence={
        "Load": row["Load"],
        "Temp": row["Temp"],
        "Vibration": row["Vibration"],
        "Voltage": row["Voltage"],
        "Humidity": row["Humidity"]
    }).values[1]
    for _, row in data.iterrows()
]

# Save model outputs for dashboard use
df.to_csv("hyperSentry_trained_output.csv", index=False)
evidence_card=[2, 2, 2, 2]


model.add_cpds(cpd_load, cpd_temp, cpd_vibration, cpd_voltage, cpd_humidity, cpd_risk)
model.check_model()

infer = VariableElimination(model)

# Example: Predict risk for each row (matches dashboard logic)
df["risk_48h"] = [
    infer.query(variables=["Risk"], evidence={
        "Load": row["Load"],
        "Temp": row["Temp"],
        "Vibration": row["Vibration"],
        "Voltage": row["Voltage"],
        "Humidity": row["Humidity"]
    }).values[1]
    for _, row in data.iterrows()
]

# Save model outputs for dashboard use
df.to_csv("hyperSentry_trained_output.csv", index=False)

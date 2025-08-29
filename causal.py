import numpy as np

def score_influences(reading: dict) -> dict:
    scores = {}
    for k, v in reading.items():
        scores[k] = abs(v) / (np.mean(list(reading.values())) + 1e-6)
    total = sum(scores.values())
    return {k: (v/total) for k,v in scores.items()}

def infer_failure_chain(reading: dict, topk=3):
    scores = score_influences(reading)
    return sorted(scores, key=scores.get, reverse=True)[:topk]

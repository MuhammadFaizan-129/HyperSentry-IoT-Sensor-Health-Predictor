def project_savings(annual_cost_per_failure, failures_per_year, reduction_pct):
    reduced_failures = failures_per_year * (reduction_pct/100.0)
    savings = annual_cost_per_failure * reduced_failures
    return {"reduced_failures": reduced_failures, "savings": savings}


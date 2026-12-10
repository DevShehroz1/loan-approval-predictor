"""Run with: python test_app.py"""
import numpy as np

from app import DEFAULTS, METRICS, MODEL, app, parse

client = app.test_client()
assert np.isfinite(MODEL.named_steps["clf"].coef_).all()
assert METRICS["accuracy"] > 0.75  # always-approve baseline is about 0.69
assert b"Approval likely" in client.post("/", data=DEFAULTS).data
assert b"Approval unlikely" in client.post("/", data={**DEFAULTS, "Credit_History": "0"}).data
for bad in ({"ApplicantIncome": "-5"}, {"LoanAmount": "nan"}, {"Loan_Amount_Term": "abc"}, {"Married": "maybe"}):
    assert parse({**DEFAULTS, **bad})[1], bad
    assert client.post("/", data={**DEFAULTS, **bad}).status_code == 200
print("All checks passed")

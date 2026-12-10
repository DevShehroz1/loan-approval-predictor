"""Flask front end. Run `python app.py`, then open http://127.0.0.1:5001"""
import pandas as pd
from flask import Flask, render_template, request

import model as ml

app = Flask(__name__)
MODEL, METRICS, IMPORTANCE = ml.train()  # 614 rows: trains in about a second at startup

# name: (label, minimum, maximum)
NUMBERS = {
    "ApplicantIncome": ("Applicant monthly income", 1, 100000),
    "CoapplicantIncome": ("Co-applicant monthly income", 0, 100000),
    "LoanAmount": ("Loan amount (thousands)", 1, 1000),
    "Loan_Amount_Term": ("Loan term (months)", 12, 480),
}
CHOICES = {
    "Credit_History": ("Credit history", [("1", "Meets lending guidelines"), ("0", "Does not meet guidelines")]),
    "Married": ("Married", [("No", "No"), ("Yes", "Yes")]),
    "Dependents": ("Dependents", [("0", "0"), ("1", "1"), ("2", "2"), ("3+", "3 or more")]),
    "Education": ("Education", [("Graduate", "Graduate"), ("Not Graduate", "Not graduate")]),
    "Self_Employed": ("Self employed", [("No", "No"), ("Yes", "Yes")]),
    "Property_Area": ("Property area", [("Urban", "Urban"), ("Semiurban", "Semi-urban"), ("Rural", "Rural")]),
}
DEFAULTS = {"ApplicantIncome": "5000", "CoapplicantIncome": "1500", "LoanAmount": "130",
            "Loan_Amount_Term": "360", "Credit_History": "1", "Married": "Yes", "Dependents": "0",
            "Education": "Graduate", "Self_Employed": "No", "Property_Area": "Semiurban"}


def parse(form):
    """Validate the submitted form. Returns (row, errors)."""
    row, errors = {}, []
    for name, (label, low, high) in NUMBERS.items():
        try:
            value = float(form.get(name, ""))
        except ValueError:
            value = None
        if value is None or not low <= value <= high:  # also rejects nan and inf
            errors.append(f"{label} must be a number from {low} to {high}.")
        else:
            row[name] = value
    for name, (label, options) in CHOICES.items():
        value = form.get(name, "")
        if value not in [key for key, _ in options]:
            errors.append(f"Choose a value for {label.lower()}.")
        else:
            row[name] = value
    if not errors:
        row["Credit_History"] = float(row["Credit_History"])
    return row, errors


@app.route("/", methods=["GET", "POST"])
def index():
    values, result, errors = DEFAULTS, None, []
    if request.method == "POST":
        values = request.form
        row, errors = parse(request.form)
        if not errors:
            frame = ml.add_features(pd.DataFrame([row]))[ml.FEATURES]
            pushes = ml.explain(MODEL, frame)[:5]
            biggest = max(abs(v) for _, v in pushes) or 1
            result = {
                "probability": round(MODEL.predict_proba(frame)[0, 1] * 100),  # label matches the shown number
                "pushes": [(label, v, abs(v) / biggest * 100) for label, v in pushes],
                "ratio": frame["Debt_To_Income"].iloc[0] * 100,
            }
    top = IMPORTANCE[0][1] or 1
    return render_template("index.html", numbers=NUMBERS, choices=CHOICES, values=values,
                           result=result, errors=errors, metrics=METRICS,
                           importance=[(label, v, v / top * 100) for label, v in IMPORTANCE[:6]])


if __name__ == "__main__":
    app.run(port=5001)

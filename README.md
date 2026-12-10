# Loan Approval Eligibility Predictor

**Live demo:** https://loan-approval-predictor-iota.vercel.app

Artificial Intelligence lab project. A Python web app that takes basic applicant details, predicts how likely a loan is to be approved, and shows which inputs drove the answer.

## Problem statement

Applicants often submit loan requests without knowing how income, debt, or credit history affects their approval odds.

## Run it

Needs Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5001

Other commands:

```bash
python model.py      # model comparison and feature importance
python test_app.py   # checks
```

## Files

| File | What it does |
|------|--------------|
| `model.py` | Loads data, preprocesses, compares models, trains Logistic Regression, explains predictions |
| `app.py` | Flask server and input validation |
| `templates/index.html` | The form and the results page |
| `test_app.py` | Checks predictions and bad input handling |
| `data/train.csv` | 614 past loan applications |

## Dataset

The public "Loan Prediction" practice dataset (originally from Analytics Vidhya), copied from [shrikant-temburwar/Loan-Prediction-Dataset](https://github.com/shrikant-temburwar/Loan-Prediction-Dataset). 614 rows: 422 approved, 192 rejected.

Preprocessing:

- Missing numbers filled with the median, missing categories with the most common value.
- Numbers standardised, categories one-hot encoded.
- Added instalment-to-income ratio: loan amount / term / household income (interest not included).
- Gender left out on purpose, since a loan decision should not depend on it.

## Results

80% of the data for training, 20% (123 applicants) held out for testing.

| Model | 5-fold CV accuracy | Test accuracy |
|-------|--------------------|---------------|
| Baseline (always approve) | 68.6% | 69.1% |
| **Logistic Regression** | **79.4%** | **86.2%** |
| Decision Tree | 76.4% | 87.8% |
| Random Forest | 79.8% | 86.2% |
| K-Nearest Neighbours | 79.6% | 85.4% |

Logistic Regression was chosen on cross-validation: it is within 0.4 points of the best model, gives a probability, and each prediction can be explained from its coefficients.

Confusion matrix of the final model on the test set:

| | Predicted rejected | Predicted approved |
|---|---|---|
| **Actually rejected** | 22 | 16 |
| **Actually approved** | 1 | 84 |

## Feature importance

Credit history is by far the strongest input: shuffling it drops test accuracy by about 22 points. No other input drops it by more than 1 point.

## Limitations

- Small, old dataset with no stated currency or bank. Not usable for real lending.
- The model is generous: it approved 16 of the 38 applicants who were actually rejected.
- It depends heavily on credit history.
- The data only shows past decisions, so any bias in them is learned too.

## Future scope

Larger local bank data, interest rate and existing debts as inputs, fairness testing across groups, and online deployment.

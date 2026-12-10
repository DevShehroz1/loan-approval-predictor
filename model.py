"""Load the data, compare classifiers, train the final model.

Run `python model.py` to print the comparison table used in the report and viva.
"""
import warnings
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# NumPy 2.0 on macOS reports false overflow warnings in matrix multiply; results are finite (see test_app.py).
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

DATA = Path(__file__).parent / "data" / "train.csv"

# Gender is in the dataset but left out on purpose: a loan decision should not depend on it.
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
           "Credit_History", "Debt_To_Income"]
CATEGORICAL = ["Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
FEATURES = NUMERIC + CATEGORICAL

LABELS = {
    "ApplicantIncome": "Applicant income",
    "CoapplicantIncome": "Co-applicant income",
    "LoanAmount": "Loan amount",
    "Loan_Amount_Term": "Loan term",
    "Credit_History": "Credit history",
    "Debt_To_Income": "Instalment-to-income ratio",
    "Married": "Marital status",
    "Dependents": "Dependents",
    "Education": "Education",
    "Self_Employed": "Self employment",
    "Property_Area": "Property area",
}


def add_features(df):
    """Monthly instalment (without interest) divided by total monthly income."""
    df = df.copy()
    instalment = df["LoanAmount"] * 1000 / df["Loan_Amount_Term"]  # LoanAmount is in thousands
    df["Debt_To_Income"] = instalment / (df["ApplicantIncome"] + df["CoapplicantIncome"])
    return df


def load_data():
    df = add_features(pd.read_csv(DATA))
    return df[FEATURES], (df["Loan_Status"] == "Y").astype(int)


def make_pipeline(classifier):
    # Missing values are filled inside the pipeline, so test folds never leak into training.
    numeric = Pipeline([("fill", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))])
    prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    return Pipeline([("prep", prep), ("clf", classifier)])


CANDIDATES = {
    "Baseline (always approve)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
    "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=15),
}


def split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def train():
    """Return the fitted model, test metrics and global feature importance."""
    X_train, X_test, y_train, y_test = split()
    model = make_pipeline(CANDIDATES["Logistic Regression"]).fit(X_train, y_train)
    predicted = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "test_size": len(y_test),
    }
    # How much test accuracy drops when one input column is shuffled.
    result = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=42)
    importance = sorted(
        ((LABELS[name], max(float(value), 0.0)) for name, value in zip(FEATURES, result.importances_mean)),
        key=lambda item: item[1], reverse=True)
    return model, metrics, importance


def explain(model, row):
    """Each input's push on this applicant's log-odds, relative to an average training applicant."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    values = prep.transform(row)[0]
    X_train = split()[0]
    average = prep.transform(X_train).mean(axis=0)
    pushes = {}
    for name, coef, value, avg in zip(prep.get_feature_names_out(), clf.coef_[0], values, average):
        column = name.split("__", 1)[1]
        feature = next(f for f in FEATURES if column == f or column.startswith(f + "_"))
        pushes[feature] = pushes.get(feature, 0.0) + float(coef * (value - avg))
    return sorted(((LABELS[f], v) for f, v in pushes.items()), key=lambda item: abs(item[1]), reverse=True)


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"{'Model':28}{'5-fold CV accuracy':>20}{'Test accuracy':>16}")
    for name, classifier in CANDIDATES.items():
        pipe = make_pipeline(classifier)
        cv = cross_val_score(pipe, X_train, y_train, cv=folds).mean()
        test = pipe.fit(X_train, y_train).score(X_test, y_test)
        print(f"{name:28}{cv:>19.1%}{test:>16.1%}")
    _, metrics, importance = train()
    print("\nFinal model metrics:", metrics)
    print("\nFeature importance (accuracy drop when shuffled):")
    for name, value in importance:
        print(f"  {name:28}{value:.4f}")

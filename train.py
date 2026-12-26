"""Train two classifiers and export a portable, offline churn report."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
CHECKSUM = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


def load():
    path = ROOT / "telco.csv"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Dataset differs from the tested IBM snapshot. Check telco.csv.")
    if not path.exists():
        path.write_bytes(raw)
    df = pd.read_csv(path)
    assert df.customerID.is_unique and set(df.Churn) == {"Yes", "No"}
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce")
    return df


def main():
    data = load()
    y = data.Churn.eq("Yes").astype(int)
    X = data.drop(columns=["customerID", "Churn"])
    train, test = train_test_split(data.index, test_size=.2, stratify=y, random_state=31)
    assert not set(train).intersection(test)
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    scores, importance = {}, {}
    for name, estimator in [
        ("Logistic regression", LogisticRegression(max_iter=1500)),
        ("Random forest", RandomForestClassifier(n_estimators=180, min_samples_leaf=5, random_state=31)),
    ]:
        transform = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("other", OneHotEncoder(handle_unknown="ignore"), X.columns.difference(numeric).tolist()),
        ])
        model = make_pipeline(transform, estimator)
        model.fit(X.loc[train], y.loc[train])
        p = model.predict_proba(X.loc[test])[:, 1]
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        scores[name] = p.tolist()
        result = permutation_importance(
            model, X.loc[test], y.loc[test], n_repeats=5,
            scoring="roc_auc", random_state=31
        )
        importance[name] = dict(zip(X.columns, result.importances_mean.tolist()))
        print(name, "ROC AUC", round(roc_auc_score(y.loc[test], p), 3))
    report = dict(importance=importance,
                  fee=X.loc[test, "MonthlyCharges"].tolist(),
                  tenure=X.loc[test, "tenure"].tolist(),
                  service=X.loc[test, "InternetService"].tolist(),
                  total=len(data), actual=y.loc[test].tolist(),
                  contract=X.loc[test, "Contract"].tolist(), scores=scores)
    template = (ROOT / "template.html").read_text(encoding="utf-8")
    assert template.count("__REPORT__") == 1
    (ROOT / "index.html").write_text(template.replace("__REPORT__", json.dumps(report, allow_nan=False)), encoding="utf-8")
    print(f"Training: {len(train)} | Test: {len(test)} | Open index.html")


if __name__ == "__main__":
    main()

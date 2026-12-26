# Retention Intelligence · P31

Explore how a churn model changes the size, cost and potential value of an outreach campaign. Open **index.html** in a browser to use the saved dashboard offline.

## A five-minute experiment

1. In Overview, start with logistic regression and all contracts. At 0.50 the reference run detected 187 of 374 departures and flagged 118 customers who stayed.
2. Lower the cutoff to 0.35. Compare the number of additional departures detected with the increase in false alarms.
3. Choose a segment to inspect its held-out records in Explorer. Change models on the same record. The displayed row number is an index in the test split.
4. In Campaign, vary the assumed retention rate and outreach cost. The result equals the monthly charges of true positives times the assumed retention rate, minus the number of all flagged records times contact cost. This assumes one extra month of billing. It excludes service costs and does not measure intervention effects.
5. Export CSV downloads all test rows matching the contract filter, regardless of the Explorer subgroup. No original customer identifiers are included.

## Rebuild on Windows

From PowerShell in the project directory, with your virtual environment activated, run

~~~powershell
python -m pip install -r requirements.txt
python train.py
Start-Process .\index.html
~~~

The first run downloads the [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data) and checks its SHA-256 digest. Later runs reuse telco.csv. Keep that file local. Edit template.html for UI changes and regenerate index.html. Only index.html is needed for static hosting.

## Evaluation

The same stratified split (seed 31) gives 5,634 training rows and 1,409 test rows. The models exclude customer ID and the target. Preprocessing learns numeric medians, scaling and one-hot encoding on training data. The reference run uses scikit-learn 1.8.0.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 78.4% | 61.3% | 50.0% | 55.1% | 0.826 |
| Random forest | 78.4% | 62.3% | 47.3% | 53.8% | 0.829 |

Threshold metrics use 0.50 and all contracts. ROC AUC uses all thresholds. The small gap cannot establish a reliable winner. Permutation importance averages five shuffles per input on the full test split. Correlated features may share importance. These retrospective associations cannot establish causes or future campaign outcomes. Any selected cutoff needs evaluation on fresh data.

Muhammad Huzaifa · Educational portfolio project

[![Live Demo](https://img.shields.io/badge/Live_Demo-Visit_Dashboard-064E3B?style=for-the-badge&logo=vercel&logoColor=white)](https://customer-churn-prediction-five-eta.vercel.app/)

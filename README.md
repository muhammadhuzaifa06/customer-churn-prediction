# Retention • P31

Open index.html in a browser for the offline dashboard. Compare both models, filter by contract and reduce the threshold to see how many more customers are flagged. The filters use held-out predictions. They do not retrain the models.

## Rebuild in PowerShell

From the folder containing train.py with your virtual environment active, run

~~~powershell
python -m pip install -r requirements.txt
python train.py
Start-Process .\index.html
~~~

The first run downloads the [IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data) and verifies its SHA-256 checksum. Keep the cached telco.csv local. The generated dashboard includes test labels, contract types and model scores without customer IDs. Publish only index.html for a static demo.

## Evaluation

A stratified split with seed 31 gives 5,634 training and 1,409 test records. Test rows are excluded from model fitting. Missing numeric totals use training medians. Numeric fields are standardised and remaining inputs one-hot encoded. The customer ID and target are excluded from features.

On this split, logistic regression scored 0.826 ROC AUC and random forest scored 0.829 (scikit-learn 1.8.0). Versions may affect results. The small difference does not demonstrate superiority. Accuracy can be misleading when most customers stay. Use precision and recall to examine the trade-off. Choosing a cutoff on the test set requires fresh validation. This sample does not measure actual retention outcomes from interventions.

Built by Muhammad Huzaifa.

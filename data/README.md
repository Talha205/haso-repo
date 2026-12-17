# Datasets

Neither dataset is redistributed in this repository. Download both into this
folder before running the experiments.

## Bank — UCI Bank Marketing

* Source: https://archive.ics.uci.edu/dataset/222/bank-marketing
* Download `bank-additional.zip`, extract, and place
  **`bank-additional-full.csv`** here (semicolon-separated, 41,188 rows).

## Telco — IBM Telco Customer Churn

* Source: https://github.com/IBM/telco-customer-churn-on-icp4d
* Place **`WA_Fn-UseC_-Telco-Customer-Churn.csv`** here (7,043 rows).

Both loaders assert the expected row counts, so a wrong or truncated file
fails immediately rather than producing quiet nonsense.

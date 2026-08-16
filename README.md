# Telecom Customer Churn — Analysis

An end-to-end churn analysis on IBM's public Telco Customer Churn dataset (7,043
customers, 26.5% churn rate): data cleaning → EDA → feature engineering →
customer segmentation → churn prediction, with a business-oriented report and
presentation script.

**Headline finding:** raw engineered features + Logistic Regression beat both a
PCA-compressed feature set and three tree-based models, catching 70% of actual
churners at 56% precision (F1 0.622) on data no modeling decision ever touched.

## Repo structure

```
notebooks/            01-05, .ipynb only
  01_data_cleaning     profile raw data, fix structural issues, freeze the train/val/test split
  02_EDA               churn drivers, fit on the training split only
  03_feature_engineering  build + stress-test engineered features (VIF, correlation, PCA check)
  04_customer_segmentation  unsupervised clusters (KMeans) + supervised risk buckets (decision tree)
  05_churn_prediction  raw-vs-PCA benchmark, model selection, final test evaluation
src/
  cleaning.py          row-wise cleaning logic shared by notebook 01 and 05 (no train/serve drift)
  config.py            paths, random seed, CV folds
data/
  raw/telco_churn.csv  original download
  clean_dataset.csv    notebook 01 output (NaN preserved, nothing imputed)
  splits.csv           frozen train/val/test assignment + CV fold, seeded
  feature_dataset.csv  notebook 03 output
  customer_segments.csv  notebook 04 output
Churn_Analysis_Report.pdf    8-page business report
Churn_Analysis_Slides.pdf    9-slide deck, same narrative as the report, chart-first
presentation_script.md       timed speaker notes for a 10-15 min walkthrough
```

## Methodology

- **Split, frozen once** (notebook 01): 80% train / 10% val / 10% test, stratified
  on churn. `train` feeds 5-fold cross-validation; `val` picks a winner between
  close CV candidates and tunes a decision threshold; `test` is touched exactly
  once, for the numbers reported at the end.
- **Row-wise cleaning only** goes into `clean_dataset.csv` — anything that needs a
  statistic computed across rows (imputation, scaling, encoding) lives inside a
  scikit-learn pipeline fit on `train`, never baked into a shared CSV.
- **Notebook 05** compares two feature strategies (raw engineered features vs.
  PCA-compressed) across 4 models via cross-validation, carries the top 2 from
  each into a final one-time comparison on `test`, using precision/recall/F1.

## Running it

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Notebooks must run in order (01 → 05) since each one reads the previous
notebook's output from `data/`.

## Limitations

Covered in full in `Churn_Analysis_Report.pdf` — in short: this is a public
benchmark dataset (numbers are illustrative, not production-validated), a single
snapshot with no time dimension, and the model is a prioritization tool for
outreach, not a verdict on any individual customer.

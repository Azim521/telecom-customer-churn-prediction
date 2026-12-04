# Telecom Customer Churn Prediction

An interactive Streamlit showcase for the CSD302 Machine Learning course project. The app walks through the IBM Telco Customer Churn dataset, exploratory analysis, preprocessing, model comparison, evaluation, and a live customer churn prediction.

## 🚀 Live Demo

[**Click here to launch the Streamlit App**](https://telecom-customer-churn-prediction-azim.streamlit.app)

## Features
- Dataset overview and churn distribution
- EDA charts for contract type, tenure, and monthly charges
- Data cleaning and preprocessing explanation
- Logistic Regression vs Random Forest cross-validation comparison
- Held-out test metrics, confusion matrix, and ROC curve
- Interactive prediction using the tuned Logistic Regression pipeline
- Model limitations and responsible-use considerations

## Run locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The training script uses the same split, preprocessing, stratified 5-fold CV, and Logistic Regression grid search described in the project notebook. It saves `telecom_churn_logistic_model.joblib`.

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Open Streamlit Community Cloud and create a new app.
3. Select this repository, branch, and `app.py` as the entry point.
4. Deploy. The model is loaded from the included joblib file, or trained automatically if it is absent.

## Dataset
Place `Telco-Customer-Churn.csv` in the project root. The included dataset is the IBM Telco Customer Churn dataset. In the notebook, 11 blank `TotalCharges` records were validated as tenure = 0 and Churn = No, then filled with 0.

## Project artifacts
- `CSD302_Telecom_Churn_Project_Checked (1).ipynb` — full analysis notebook (add this to the repo)
- `CSD302_Telecom_Customer_Churn_Report.docx` — project report (add this to the repo)
- `app.py` — interactive demo
- `train_model.py` — reproducible training pipeline

## Important
The app is an academic demonstration. Predictions are probabilistic and should not be used as the sole basis for customer decisions. Evaluate fairness and model performance before any real deployment.

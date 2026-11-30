# 6-minute demonstration guide

1. **Overview (0:00–0:35):** State the churn prediction problem, objective, dataset, and classification target.
2. **Explore the data (0:35–1:20):** Show 7,043 customers, 26.54% churn, and one EDA chart. Mention month-to-month contract churn.
3. **Workflow (1:20–2:15):** Explain cleaning of 11 blank `TotalCharges` values (validated tenure=0, Churn=No), removal of customerID, 80/20 stratified split, scaling, and one-hot encoding.
4. **Model comparison (2:15–3:10):** Briefly compare Logistic Regression and Random Forest using five-fold stratified CV. Explain that Random Forest had higher accuracy, but Logistic Regression had better churn recall/F1/ROC-AUC and was selected based on the project's objective.
5. **Evaluation (3:10–4:10):** Show held-out metrics and confusion matrix. Emphasize recall for churn and explain false positives/false negatives.
6. **Live prediction (4:10–5:35):** Run the month-to-month profile, then the long-term-contract profile. Interpret probability as a model estimate.
7. **Responsible use (5:35–6:00):** Mention limitations, fairness checks, and human review.

If short on time, keep Overview → Workflow → Model Evaluation → Live Prediction → Responsible Use.

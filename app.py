from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "telecom_churn_logistic_model.joblib"

st.set_page_config(page_title="Telecom Churn | CSD302", page_icon="📡", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.08); padding: 13px 16px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"].astype("string").str.strip(), errors="coerce")
    data["TotalCharges"] = data["TotalCharges"].fillna(0)
    return data

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        from train_model import train
        train()
    return joblib.load(MODEL_PATH)

df = load_data()
model = load_model()
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

st.markdown('<div style="color:#8494ad;font-size:.8rem;letter-spacing:.12em">CSD302 · MACHINE LEARNING COURSE PROJECT</div>', unsafe_allow_html=True)
st.title("📡 Telecom Customer Churn Prediction")
st.caption("An interactive walkthrough of the dataset, machine-learning workflow, model evaluation, and live prediction.")

page = st.sidebar.radio("PROJECT WALKTHROUGH", ["Overview", "Explore the Data", "ML Workflow", "Model Evaluation", "Live Prediction", "Insights & Responsible Use"])
st.sidebar.divider()
st.sidebar.markdown("**Model selected**  \nTuned Logistic Regression")
st.sidebar.caption("Trained on the IBM Telco Customer Churn dataset. The notebook contains the full code and analysis.")

if page == "Overview":
    st.subheader("Project at a glance")
    st.write("Telecom customer churn is when a customer stops using a company's service. This project uses customer account and service information to estimate whether a customer is likely to churn.")
    a,b,c,d = st.columns(4)
    a.metric("Customer records", f"{len(df):,}")
    b.metric("Input features", f"{X.shape[1]}")
    c.metric("Observed churn", f"{(y == 'Yes').mean():.1%}")
    d.markdown("""
    <div style="
        background: rgba(128,128,128,.08);
        padding: 13px 16px;
        border-radius: 12px;
        height: 100px;
    ">
        <div style="font-size:14px; margin-bottom:8px;">
            Selected model
        </div>
        <div style="font-size:20px; font-weight:400;">
            Logistic Regression
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("#### What this project demonstrates")
    cols = st.columns(3)
    cols[0].markdown("**01 · Data**\n\nCleaning, quality checks, and exploratory data analysis.")
    cols[1].markdown("**02 · Machine learning**\n\nPreprocessing, stratified split, model comparison, and hyperparameter tuning.")
    cols[2].markdown("**03 · Evaluation**\n\nTest-set metrics, confusion matrix, ROC-AUC, and an interactive prediction.")

elif page == "Explore the Data":
    st.subheader("Dataset & exploratory data analysis")
    left,right = st.columns([1,1])
    with left:
        st.markdown("**Dataset preview**")
        st.dataframe(df.drop(columns="customerID").head(8), use_container_width=True, hide_index=True)
        st.caption("Source: IBM Telco Customer Churn dataset. CustomerID is excluded from model inputs because it is an identifier.")
    with right:
        counts = y.value_counts().rename_axis("Churn").reset_index(name="Customers")
        fig = px.bar(counts, x="Churn", y="Customers", color="Churn", text="Customers", title="Target distribution")
        fig.update_layout(showlegend=False, margin=dict(l=10,r=10,t=45,b=10))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Key relationships")
    tab1,tab2,tab3 = st.tabs(["Contract", "Tenure", "Monthly charges"])
    with tab1:
        contract = pd.crosstab(df["Contract"], df["Churn"], normalize="index").reset_index().melt(id_vars="Contract", var_name="Churn", value_name="Share")
        fig = px.bar(contract, x="Contract", y="Share", color="Churn", barmode="stack", title="Churn share by contract type", labels={"Share":"Share of customers"})
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        fig = px.box(df, x="Churn", y="tenure", color="Churn", title="Tenure by churn status", points=False)
        st.plotly_chart(fig, use_container_width=True)
    with tab3:
        fig = px.box(df, x="Churn", y="MonthlyCharges", color="Churn", title="Monthly charges by churn status", points=False)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**EDA observations:** month-to-month contracts, shorter tenure, and customers without online security or technical support show higher churn rates in this dataset. These are associations, not proof of causation.")

elif page == "ML Workflow":
    st.subheader("Machine-learning workflow")
    steps = [
        ("1", "Data cleaning", "Converted TotalCharges to numeric. The 11 blank values were validated as tenure = 0 and Churn = No, then filled with 0."),
        ("2", "Feature selection", "Removed customerID; used Churn as the target and remaining customer attributes as input features."),
        ("3", "Train-test split", "80% training / 20% testing, stratified by churn, random_state = 42."),
        ("4", "Preprocessing", "StandardScaler for numerical columns and OneHotEncoder for categorical columns. Fitted on training data only."),
        ("5", "Model comparison", "Compared Logistic Regression and Random Forest using 5-fold StratifiedKFold cross-validation."),
        ("6", "Tuning", "GridSearchCV tuned Logistic Regression's C over 0.01, 0.1, 1, 10, and 100 using churn-class F1."),
    ]
    for n,title,desc in steps:
        with st.container(border=True):
            st.markdown(f"**{n} · {title}**")
            st.write(desc)
    st.markdown("#### Cross-validation comparison")
    comparison = pd.DataFrame({
        "Metric": ["Accuracy", "Churn precision", "Churn recall", "Churn F1", "ROC-AUC"],
        "Logistic Regression": [0.7485,0.5169,0.8013,0.6283,0.8460],
        "Random Forest": [0.7859,0.6286,0.4729,0.5394,0.8203],
    })
    st.dataframe(comparison.style.format({"Logistic Regression":"{:.4f}","Random Forest":"{:.4f}"}), use_container_width=True, hide_index=True)
    st.caption("Values shown are the notebook's 5-fold CV means. Precision, recall, and F1 treat Churn = Yes as the positive class.")
    st.success("Selected: tuned Logistic Regression (C = 0.1; mean CV churn F1 = 0.6295).")

elif page == "Model Evaluation":
    st.subheader("Final evaluation on the held-out test set")
    y_pred = model.predict(X)
    proba = model.predict_proba(X)[:, list(model.classes_).index("Yes")]
    # Report the held-out split matching the notebook's fixed random_state.
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    pred = model.predict(X_test)
    p_yes = model.predict_proba(X_test)[:, list(model.classes_).index("Yes")]
    acc = accuracy_score(y_test,pred)
    prec = precision_score(y_test,pred,pos_label="Yes",zero_division=0)
    rec = recall_score(y_test,pred,pos_label="Yes",zero_division=0)
    f1 = f1_score(y_test,pred,pos_label="Yes",zero_division=0)
    auc = roc_auc_score((y_test=="Yes").astype(int),p_yes)
    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Accuracy",f"{acc:.2%}")
    k2.metric("Precision · churn",f"{prec:.2%}")
    k3.metric("Recall · churn",f"{rec:.2%}")
    k4.metric("F1 · churn",f"{f1:.2%}")
    k5.metric("ROC-AUC",f"{auc:.3f}")
    cm = confusion_matrix(y_test,pred,labels=["No","Yes"])
    fig = px.imshow(cm, text_auto=True, x=["Predicted No","Predicted Yes"], y=["Actual No","Actual Yes"], color_continuous_scale="Blues", title="Confusion matrix")
    fig.update_layout(coloraxis_showscale=False)
    left,right = st.columns([1,1])
    left.plotly_chart(fig,use_container_width=True)
    fpr,tpr,_ = roc_curve((y_test=="Yes").astype(int),p_yes)
    roc_df = pd.DataFrame({"False positive rate":fpr,"True positive rate":tpr})
    right.plotly_chart(px.line(roc_df,x="False positive rate",y="True positive rate",title=f"ROC curve · AUC {auc:.3f}"),use_container_width=True)
    st.warning("Recall is the share of actual churners identified by the model. Precision indicates how many predicted churners actually churned. False positives are customers flagged as at-risk who did not churn.")

elif page == "Live Prediction":
    st.subheader("Try the trained model")
    st.write("Choose a sample profile or enter a customer profile. The app applies the same saved preprocessing and Logistic Regression pipeline used for the project.")
    sample_choice = st.selectbox("Load a demo profile", ["High-risk example · month-to-month", "Lower-risk example · long-term contract", "Enter profile manually"])
    samples = {
        "High-risk example · month-to-month": {"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":3,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":89.0,"TotalCharges":267.0},
        "Lower-risk example · long-term contract": {"gender":"Male","SeniorCitizen":0,"Partner":"Yes","Dependents":"Yes","tenure":60,"PhoneService":"Yes","MultipleLines":"Yes","InternetService":"DSL","OnlineSecurity":"Yes","OnlineBackup":"Yes","DeviceProtection":"Yes","TechSupport":"Yes","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Two year","PaperlessBilling":"No","PaymentMethod":"Bank transfer (automatic)","MonthlyCharges":75.0,"TotalCharges":4500.0},
    }
    defaults = samples.get(sample_choice, {"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":75.0,"TotalCharges":900.0})
    with st.form("predict_customer"):
        c1,c2,c3 = st.columns(3)
        with c1:
            gender=st.selectbox("Gender",["Female","Male"],index=["Female","Male"].index(defaults["gender"]))
            senior=st.selectbox("Senior citizen",[0,1],index=int(defaults["SeniorCitizen"]),format_func=lambda x:"Yes" if x else "No")
            partner=st.selectbox("Has partner",["Yes","No"],index=["Yes","No"].index(defaults["Partner"]))
            dependents=st.selectbox("Has dependents",["Yes","No"],index=["Yes","No"].index(defaults["Dependents"]))
            tenure=st.slider("Tenure (months)",0,72,int(defaults["tenure"]))
            phone=st.selectbox("Phone service",["Yes","No"],index=["Yes","No"].index(defaults["PhoneService"]))
            multiple=st.selectbox("Multiple lines",["No","Yes","No phone service"],index=["No","Yes","No phone service"].index(defaults["MultipleLines"]))
        with c2:
            internet=st.selectbox("Internet service",["DSL","Fiber optic","No"],index=["DSL","Fiber optic","No"].index(defaults["InternetService"]))
            security=st.selectbox("Online security",["Yes","No","No internet service"],index=["Yes","No","No internet service"].index(defaults["OnlineSecurity"]))
            backup=st.selectbox("Online backup",["Yes","No","No internet service"],index=["Yes","No","No internet service"].index(defaults["OnlineBackup"]))
            device=st.selectbox("Device protection",["Yes","No","No internet service"],index=["Yes","No","No internet service"].index(defaults["DeviceProtection"]))
            tech=st.selectbox("Tech support",["Yes","No","No internet service"],index=["Yes","No","No internet service"].index(defaults["TechSupport"]))
            tv=st.selectbox("Streaming TV",["Yes","No","No internet service"],index=["Yes","No","No internet service"].index(defaults["StreamingTV"]))
        with c3:
            movies=st.selectbox("Streaming movies",["Yes","No","No internet service"],index=["Yes","No","No internet service"].index(defaults["StreamingMovies"]))
            contract=st.selectbox("Contract",["Month-to-month","One year","Two year"],index=["Month-to-month","One year","Two year"].index(defaults["Contract"]))
            paper=st.selectbox("Paperless billing",["Yes","No"],index=["Yes","No"].index(defaults["PaperlessBilling"]))
            payment=st.selectbox("Payment method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"],index=["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"].index(defaults["PaymentMethod"]))
            monthly=st.number_input("Monthly charges ($)",min_value=0.0,max_value=200.0,value=float(defaults["MonthlyCharges"]),step=1.0)
            total=st.number_input("Total charges ($)",min_value=0.0,max_value=10000.0,value=float(defaults["TotalCharges"]),step=10.0)
        submitted=st.form_submit_button("Predict churn",type="primary",use_container_width=True)
    if submitted:
        customer=pd.DataFrame([{"gender":gender,"SeniorCitizen":senior,"Partner":partner,"Dependents":dependents,"tenure":tenure,"PhoneService":phone,"MultipleLines":multiple,"InternetService":internet,"OnlineSecurity":security,"OnlineBackup":backup,"DeviceProtection":device,"TechSupport":tech,"StreamingTV":tv,"StreamingMovies":movies,"Contract":contract,"PaperlessBilling":paper,"PaymentMethod":payment,"MonthlyCharges":monthly,"TotalCharges":total}])
        prediction=model.predict(customer)[0]
        probability=float(model.predict_proba(customer)[0,list(model.classes_).index("Yes")])
        r1,r2=st.columns([1,2])
        with r1:
            st.metric("Predicted class", "Likely to churn" if prediction=="Yes" else "Likely to stay")
            st.metric("Estimated churn probability",f"{probability:.1%}")
        with r2:
            st.progress(probability)
            st.write("This probability is a model estimate, not certainty. It should be used to support customer-retention review rather than make an automatic decision.")

elif page == "Insights & Responsible Use":
    st.subheader("What the model and EDA suggest")
    st.markdown("- Month-to-month customers show a higher churn rate than customers on longer contracts.\n- Customers with shorter tenure tend to churn more frequently.\n- Lack of online security and technical support is associated with higher churn in this dataset.")
    st.markdown("#### Limitations")
    st.markdown("- Churn and non-churn classes are imbalanced.\n- The model uses a fixed 0.5 classification threshold.\n- Results may not generalize to every telecom provider or future customer population.\n- Model associations do not establish causality.")
    st.markdown("#### Ethical considerations")
    st.markdown("Customer data should be used only for a legitimate purpose. Performance should be checked across relevant customer groups, and predictions should not be used to unfairly restrict services or offers. Human review should remain part of any real retention decision.")
    st.success("Conclusion: the tuned Logistic Regression model provides a useful baseline for identifying customers who may be at risk of churn, with strong churn recall on the held-out test set.")

st.divider()
st.caption("CSD302 · Telecom Customer Churn Prediction · Academic demonstration | Dataset: IBM Telco Customer Churn")

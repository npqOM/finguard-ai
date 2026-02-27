import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(page_title="FinGuard AI", layout="wide")

# ==========================
# SESSION STATE
# ==========================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user" not in st.session_state:
    st.session_state.user = None

# ==========================
# BASIC STYLING
# ==========================
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
}
.main-title {
    font-size:42px;
    font-weight:700;
}
.subtitle {
    color:gray;
}
[data-testid="stMetricValue"] {
    font-size:28px;
    font-weight:700;
}
</style>
""", unsafe_allow_html=True)

# ==========================
# HEADER
# ==========================
st.markdown('<div class="main-title">FinGuard AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Fraud Detection & Credit Intelligence Platform</div>', unsafe_allow_html=True)
st.divider()


# ==========================
# AUTH SYSTEM
# ==========================
if not st.session_state.logged_in:

    tab1, tab2 = st.tabs(["Sign In", "Sign Up"])

    with tab1:
        st.subheader("Sign In")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")

        if st.button("Login"):
            if email and password:
                st.session_state.logged_in = True
                st.session_state.user = email
                st.rerun()
            else:
                st.error("Enter valid credentials")

    with tab2:
        st.subheader("Create Account")
        new_email = st.text_input("New Email")
        new_password = st.text_input("New Password", type="password")

        if st.button("Register"):
            if new_email and new_password:
                st.success("Account created. Please sign in.")
            else:
                st.error("Fill all fields")


# ==========================
# MAIN APPLICATION
# ==========================
else:

    st.sidebar.write(f"Logged in as: {st.session_state.user}")

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Module",
        ["Executive Dashboard", "Live AI Scoring"]
    )

    uploaded_file = st.sidebar.file_uploader("Upload Transaction CSV", type=["csv"])

    # ==========================
    # LOAD DATA
    # ==========================
    @st.cache_data
    def load_default():
        return pd.read_csv("synthetic_fraud_dataset.csv")

    if uploaded_file:
        data = pd.read_csv(uploaded_file)
    else:
        data = load_default()

    # ==========================
    # VALIDATION
    # ==========================
    if "IsFraud" not in data.columns:
        st.error("Uploaded file must contain 'IsFraud' column.")
        st.stop()

    # ==========================
    # MODEL TRAINING
    # ==========================
    X = data.drop("IsFraud", axis=1)
    y = data["IsFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, y_prob)

    # ==========================
    # EXECUTIVE DASHBOARD
    # ==========================
    if page == "Executive Dashboard":

        st.subheader("Portfolio Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Transactions", f"{len(data):,}")
        col2.metric("Fraud Rate", f"{y.mean()*100:.2f}%")
        col3.metric("Model ROC-AUC", f"{roc:.3f}")

        st.divider()

        # ==========================
        # CREDIT SCORE SECTION
        # ==========================
        st.subheader("Credit Risk Assessment")

        behavior_risk = (
            0.4 * data.get("SpendDeviation", pd.Series([0])).mean() +
            0.3 * data.get("TransactionVelocity", pd.Series([0])).mean() +
            0.2 * data.get("MerchantRiskScore", pd.Series([0])).mean() +
            0.1 * y.mean()
        )

        credit_score = int(900 - (behavior_risk * 400))
        credit_score = max(300, min(900, credit_score))

        if credit_score < 600:
            band = "Subprime"
        elif credit_score < 750:
            band = "Prime"
        else:
            band = "Super Prime"

        colA, colB = st.columns([2, 1])

        with colA:
            st.markdown(
                f"""
                <div style="font-size:72px; font-weight:700; line-height:1;">
                    {credit_score}
                </div>
                <div style="font-size:20px; font-weight:600; color:#555;">
                    {band}
                </div>
                <div style="font-size:13px; color:#888;">
                    Score Range: 300 – 900
                </div>
                """,
                unsafe_allow_html=True
            )

        with colB:
            st.metric("Spend Deviation", f"{data.get('SpendDeviation', pd.Series([0])).mean():.2f}")
            st.metric("Transaction Velocity", f"{data.get('TransactionVelocity', pd.Series([0])).mean():.2f}")
            st.metric("Merchant Risk", f"{data.get('MerchantRiskScore', pd.Series([0])).mean():.2f}")

    # ==========================
    # LIVE AI SCORING
    # ==========================
    elif page == "Live AI Scoring":

        st.subheader("Real-Time Fraud Evaluation")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.write("Enter Transaction Details")

            inputs = []
            for col in X.columns:
                value = st.number_input(col, float(data[col].mean()))
                inputs.append(value)

            evaluate = st.button("Run AI Evaluation", type="primary")

        with col2:
            st.write("Risk Engine Output")

            if evaluate:
                scaled = scaler.transform([inputs])
                prob = model.predict_proba(scaled)[0][1]

                st.metric("Fraud Probability", f"{prob:.3f}")

                if prob > 0.7:
                    st.error("High Risk – Escalate to Risk Ops")
                elif prob > 0.4:
                    st.warning("Medium Risk – Monitor Closely")
                else:
                    st.success("Low Risk – Approved")
            else:
                st.info("Awaiting evaluation")
                
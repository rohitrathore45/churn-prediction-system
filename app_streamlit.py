import streamlit as st
import requests

# 🔗 Change this after deployment
API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Churn Predictor", page_icon="📊", layout="centered")

# -------------------------------
# Title
# -------------------------------
st.title("📊 Customer Churn Predictor")
st.markdown("Predict whether a customer is likely to churn and understand why.")

st.divider()

# -------------------------------
# INPUT SECTION
# -------------------------------
st.subheader("🧾 Customer Details")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    MonthlyCharges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
    Contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col2:
    TotalCharges = st.number_input("Total Charges ($)", 0.0, 10000.0, 1000.0)
    TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

st.divider()

if st.button("🔍 Predict Churn"):

    input_data = {
        "tenure": tenure,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
        "Contract": Contract,
        "TechSupport": TechSupport,
        "OnlineSecurity": OnlineSecurity,
        "InternetService": InternetService,
        "PaymentMethod": PaymentMethod
    }

    try:
        response = requests.post(API_URL, json=input_data)

        if response.status_code == 200:
            result = response.json()

            prob = result["churn_probability"]
            risk = result["risk"]

            st.subheader("📊 Prediction Result")

            if risk == "High":
                st.error(f"⚠️ High Risk ({prob})")
            elif risk == "Medium":
                st.warning(f"Medium Risk ({prob})")
            else:
                st.success(f"Low Risk ({prob})")

            st.progress(prob)

            st.markdown("### Top Reasons:")
            for reason in result["top_reasons"]:
                st.write(f"• {reason}")

        else:
            st.error("API Error")

    except Exception as e:
        st.error(f"API not reachable: {e}")
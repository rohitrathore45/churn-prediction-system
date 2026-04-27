import joblib
import numpy as np
import shap


# Encoding mappings
mappings = {
    "InternetService": {"DSL": 0, "Fiber optic": 1, "No": 2},
    "OnlineSecurity": {"No": 0, "Yes": 1, "No internet service": 2},
    "TechSupport": {"No": 0, "Yes": 1, "No internet service": 2},
    "Contract": {"Month-to-month": 0, "One year": 1, "Two year": 2},
    "PaymentMethod": {
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3
    }
}


# Feature order 
feature_order = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "TechSupport",
    "OnlineSecurity",
    "InternetService",
    "PaymentMethod"
]


# Human-readable explanations
readable_names = {
    "tenure": "Low tenure",
    "MonthlyCharges": "High monthly charges",
    "TotalCharges": "High total charges",
    "Contract": "Month-to-month contract",
    "TechSupport": "No tech support",
    "OnlineSecurity": "No online security",
    "InternetService": "Fiber optic usage"
}


# Preprocessing
def preprocess_input(data):
    processed = []

    for key in feature_order:
        if key not in data:
            raise ValueError(f"Missing field: {key}")

        value = data[key]

        if key in mappings:
            try:
                processed.append(mappings[key][value])
            except KeyError:
                raise ValueError(f"Invalid value '{value}' for field '{key}'")
        else:
            processed.append(value)

    return processed


# Load model & scaler
model = joblib.load("model/churn_model.pkl")
scaler = joblib.load("model/scaler.pkl")


# SHAP Explainer
background = np.zeros((1, len(feature_order)))
explainer = shap.Explainer(model, background)


# Prediction function
def predict_churn(data):
    processed = preprocess_input(data)

    data_array = np.array(processed).reshape(1, -1)
    scaled_data = scaler.transform(data_array)

    # Prediction
    prob = model.predict_proba(scaled_data)[0][1]

    # SHAP
    shap_values = explainer(scaled_data)
    values = shap_values.values

    if len(values.shape) == 3:
        values = values[0, :, 1]
    else:
        values = values[0]

    feature_importance = np.abs(values)

    top_indices = feature_importance.argsort()[-2:][::-1]

    top_features = [
        readable_names.get(feature_order[i], feature_order[i])
        for i in top_indices
    ]

    return prob, top_features
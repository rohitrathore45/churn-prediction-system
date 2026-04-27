# 📊 Customer Churn Prediction AI

An end-to-end Machine Learning system that predicts customer churn and explains the reasons behind predictions using SHAP. Built with a FastAPI backend and a Streamlit frontend.

## 📸 Demo

<p align="center">
  <img src="https://github.com/user-attachments/assets/ab588647-1b40-466c-a445-2f6f2d57dc0e" width="700"/>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/50d9ed84-2d99-4383-904e-a0c49f0bd1b0" width="700"/>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/a93b5ede-5c24-41b8-a45b-6c465e08cd4a" width="700"/>
</p>

---

## 🚀 Features

* 🔮 Predict customer churn probability
* ⚠️ Risk classification (Low / Medium / High)
* 🧠 Explainable AI using SHAP (top reasons for churn)
* ⚡ FastAPI backend for real-time predictions
* 🎨 Streamlit frontend for interactive usage
* 🎯 Reduced feature model for better usability

---

## 🧠 Model Overview

* **Algorithm:** Logistic Regression
* **Techniques Used:**

  * Feature Encoding
  * StandardScaler (Normalization)
  * SMOTE (Handling class imbalance)
  * SHAP (Explainability)

---

## 📉 Feature Selection

Reduced from **19 → 8 features** using SHAP importance to improve usability without sacrificing performance.

### ✅ Selected Features

* tenure
* MonthlyCharges
* TotalCharges
* Contract
* TechSupport
* OnlineSecurity
* InternetService
* PaymentMethod

---

## 🏗️ Project Structure

```
.
├── app/
│   ├── main.py          # FastAPI endpoints
│   ├── model.py         # Model + preprocessing + SHAP logic
│
├── model/
│   ├── churn_model.pkl  # Trained ML model
│   ├── scaler.pkl       # Scaler for preprocessing
│
├── data/
│   └── telco.csv        # Dataset
│
├── notebooks/
│   └── churn.ipynb      # Training notebook
│
├── app_streamlit.py     # Streamlit frontend
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/customer-churn-prediction-ai.git
cd customer-churn-prediction-ai

python -m venv venv
venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

---

## ▶️ Run Backend (FastAPI)

```bash
python -m uvicorn app.main:app --reload
```

👉 Open:

```
http://127.0.0.1:8000/docs
```

---

## 🎨 Run Frontend (Streamlit)

```bash
streamlit run app_streamlit.py
```

👉 Open:

```
http://localhost:8501
```

---

## 🧪 Example Input

```json
{
  "tenure": 2,
  "MonthlyCharges": 100,
  "TotalCharges": 200,
  "Contract": "Month-to-month",
  "TechSupport": "No",
  "OnlineSecurity": "No",
  "InternetService": "Fiber optic",
  "PaymentMethod": "Electronic check"
}
```

---

## 📈 Example Output

```json
{
  "churn_probability": 0.84,
  "risk": "High",
  "top_reasons": ["Low tenure", "High monthly charges"]
}
```

---

## 💡 Key Learnings

* Handling imbalanced datasets using SMOTE
* Feature selection using SHAP
* Building production-ready ML APIs with FastAPI
* Integrating ML models with frontend (Streamlit)
* Designing end-to-end ML systems

---

## 🚀 Future Improvements

* Deploy API (Render / AWS)
* Improve UI/UX
* Add authentication
* Store prediction history
* Add batch prediction (CSV upload)

---

## 👨‍💻 Author

Rohit Rathore

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!

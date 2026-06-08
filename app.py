import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="PS5 Purchase Predictor",
    layout="centered"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------
st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00FFAA;
}

.stButton>button {
    background-color: #00FFAA;
    color: black;
    border-radius: 10px;
    font-weight: bold;
}

.css-1d391kg {
    background-color: #161B22;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# RULE BASED PREDICTION
# ---------------------------------------------------
def rule_based_prediction(row):
    score = 0

    if 18 <= row['age'] <= 35:
        score += 2

    if row['gender'] == 'male':
        score += 1

    if row['interest_in_gaming'] >= 8:
        score += 2

    if row['owns_console'] == 'yes':
        score += 2

    if row['past_purchases'] > 2:
        score += 1

    return 1 if score >= 6 else 0

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------
st.title("🎮 PS5 Purchase Prediction App")

st.markdown("""
Predict whether a customer is likely to purchase a PlayStation 5
using Machine Learning and Rule-Based models.
""")

# ---------------------------------------------------
# SIDEBAR INPUTS
# ---------------------------------------------------
st.sidebar.header("🧍 Customer Information")

age = st.sidebar.slider("Age", 15, 60, 25)

gender = st.sidebar.radio(
    "Gender",
    ("male", "female")
)

income = st.sidebar.slider(
    "Annual Income ($)",
    20000,
    150000,
    50000,
    step=5000
)

interest_in_gaming = st.sidebar.slider(
    "Gaming Interest (1-10)",
    1,
    10,
    7
)

owns_console = st.sidebar.radio(
    "Owns Gaming Console?",
    ("yes", "no")
)

past_purchases = st.sidebar.slider(
    "Previous Game Purchases",
    0,
    20,
    2
)

device_type = st.sidebar.selectbox(
    "Preferred Device",
    ("console", "pc", "mobile")
)

# ---------------------------------------------------
# USER DATAFRAME
# ---------------------------------------------------
user_data = pd.DataFrame({
    'age': [age],
    'gender': [gender],
    'income': [income],
    'interest_in_gaming': [interest_in_gaming],
    'owns_console': [owns_console],
    'past_purchases': [past_purchases],
    'device_type': [device_type]
})

# ---------------------------------------------------
# MODEL SELECTION
# ---------------------------------------------------
st.sidebar.markdown("## 🔍 Select Model")

model_option = st.sidebar.radio(
    "Choose a model:",
    ["Rule-Based", "Logistic Regression", "Random Forest"]
)

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------
DATA_PATH = "ps5_customers.csv"

if not os.path.exists(DATA_PATH):
    st.error("Dataset file 'ps5_customers.csv' not found.")
    st.stop()

df = pd.read_csv(DATA_PATH)

X = df.drop("likely_to_buy", axis=1)
y = df["likely_to_buy"]

# ---------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------
numeric_features = [
    'age',
    'income',
    'interest_in_gaming',
    'past_purchases'
]

categorical_features = [
    'gender',
    'owns_console',
    'device_type'
]

preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(drop='first'), categorical_features)
])

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# MODEL PATHS
# ---------------------------------------------------
LOGISTIC_MODEL_PATH = "logistic_model.pkl"
RF_MODEL_PATH = "rf_model.pkl"

# ---------------------------------------------------
# TRAIN MODELS IF NOT EXISTS
# ---------------------------------------------------
if not os.path.exists(LOGISTIC_MODEL_PATH) or not os.path.exists(RF_MODEL_PATH):

    st.warning("Training models for the first time...")

    # Logistic Regression Pipeline
    logistic_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', LogisticRegression(max_iter=1000))
    ])

    # Random Forest Pipeline
    rf_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    # Train
    logistic_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    # Save models
    joblib.dump(logistic_pipe, LOGISTIC_MODEL_PATH)
    joblib.dump(rf_pipe, RF_MODEL_PATH)

# ---------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------
logistic_model = joblib.load(LOGISTIC_MODEL_PATH)
rf_model = joblib.load(RF_MODEL_PATH)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------
probability = None

if model_option == "Rule-Based":

    prediction = rule_based_prediction(user_data.iloc[0])
    model_used = "🧾 Rule-Based System"

elif model_option == "Logistic Regression":

    prediction = logistic_model.predict(user_data)[0]

    probability = logistic_model.predict_proba(user_data)[0][1]

    model_used = "📈 Logistic Regression"

else:

    prediction = rf_model.predict(user_data)[0]

    probability = rf_model.predict_proba(user_data)[0][1]

    model_used = "🌲 Random Forest"

# ---------------------------------------------------
# DISPLAY PREDICTION
# ---------------------------------------------------
st.subheader(f"🧠 Prediction using {model_used}")

if prediction == 1:
    st.success("✅ This customer is LIKELY to buy a PS5.")
else:
    st.error("❌ This customer is UNLIKELY to buy a PS5.")

# ---------------------------------------------------
# PROBABILITY SCORE
# ---------------------------------------------------
if probability is not None:
    st.info(f"🎯 Purchase Probability: {probability:.2%}")

# ---------------------------------------------------
# DOWNLOAD CUSTOMER DATA
# ---------------------------------------------------
csv = user_data.to_csv(index=False)

st.download_button(
    label="📥 Download Customer Report",
    data=csv,
    file_name="customer_prediction.csv",
    mime="text/csv"
)

# ---------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------
st.markdown("---")
st.markdown("## 📊 Model Performance")

if st.checkbox("Show Model Comparison"):

    # Predictions
    y_pred_lr = logistic_model.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)

    # Metrics DataFrame
    metrics = pd.DataFrame({

        "Model": [
            "Logistic Regression",
            "Random Forest"
        ],

        "Accuracy": [
            accuracy_score(y_test, y_pred_lr),
            accuracy_score(y_test, y_pred_rf)
        ],

        "Precision": [
            precision_score(y_test, y_pred_lr),
            precision_score(y_test, y_pred_rf)
        ],

        "Recall": [
            recall_score(y_test, y_pred_lr),
            recall_score(y_test, y_pred_rf)
        ],

        "F1 Score": [
            f1_score(y_test, y_pred_lr),
            f1_score(y_test, y_pred_rf)
        ]

    })

    st.dataframe(metrics.set_index("Model"))

    st.bar_chart(metrics.set_index("Model"))

    # ---------------------------------------------------
    # CONFUSION MATRIX
    # ---------------------------------------------------
    st.markdown("## 🔥 Confusion Matrix")

    selected_cm = st.selectbox(
        "Choose Model",
        ["Logistic Regression", "Random Forest"]
    )

    if selected_cm == "Logistic Regression":
        cm = confusion_matrix(y_test, y_pred_lr)
    else:
        cm = confusion_matrix(y_test, y_pred_rf)

    fig, ax = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    st.pyplot(fig)

    # ---------------------------------------------------
    # FEATURE IMPORTANCE
    # ---------------------------------------------------
    st.markdown("## 🌟 Random Forest Feature Importance")

    feature_names = rf_model.named_steps[
        'preprocessor'
    ].get_feature_names_out()

    importances = rf_model.named_steps[
        'model'
    ].feature_importances_

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })

    importance_df = importance_df.sort_values(
        by='Importance',
        ascending=False
    )

    st.dataframe(importance_df)

    st.bar_chart(
        importance_df.set_index('Feature')
    )

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("---")

st.caption(
    "Built with ❤️ using Streamlit | "
    "Machine Learning Project: PS5 Purchase Predictor"
)
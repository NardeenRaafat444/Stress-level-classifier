from pathlib import Path

import joblib
import streamlit as st
import pandas as pd

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="Stress Level Classifier",
    page_icon="🧠",
    layout="centered"
)

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_stress_level_pipeline.joblib"

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# -----------------------------
# Sidebar navigation
# -----------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Predict Stress Level", "Project Info", "Model Results"]
)

# -----------------------------
# Check model file
# -----------------------------
if not MODEL_PATH.exists():
    st.error("Model file not found.")
    st.write("Please run the Phase 2 notebook first and save the best model.")
    st.stop()

model = load_model()

# -----------------------------
# Page 1: Prediction
# -----------------------------
if page == "Predict Stress Level":
    st.title("🧠 Stress Level Classifier")

    st.write(
        "This tool predicts whether a written text response shows "
        "**Low**, **Medium**, or **High** stress."
    )

    st.info(
        "This is a machine-learning course project. "
        "It is not a medical diagnosis tool."
    )

    example_text = (
        "I am worried about my exams, but I made a plan and I think I can manage it."
    )

    user_text = st.text_area(
        "Enter a journal entry, survey answer, or short text response:",
        value=example_text,
        height=180
    )

    predict_button = st.button("Predict Stress Level")

    if predict_button:
        if user_text.strip() == "":
            st.warning("Please enter some text first.")
        else:
            prediction = model.predict([user_text])[0]

            st.subheader("Prediction Result")

            if prediction == "Low":
                st.success(f"Predicted Stress Level: {prediction}")
            elif prediction == "Medium":
                st.warning(f"Predicted Stress Level: {prediction}")
            else:
                st.error(f"Predicted Stress Level: {prediction}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([user_text])[0]
                class_names = model.classes_

                probability_df = pd.DataFrame({
                    "Stress Level": class_names,
                    "Probability": probabilities
                })

                probability_df = probability_df.sort_values(
                    by="Probability",
                    ascending=False
                )

                st.write("Prediction confidence:")

                for _, row in probability_df.iterrows():
                    st.progress(
                        float(row["Probability"]),
                        text=f"{row['Stress Level']}: {row['Probability']:.2%}"
                    )

# -----------------------------
# Page 2: Project Info
# -----------------------------
elif page == "Project Info":
    st.title("Project Information")

    st.write("""
    ## Project Idea

    This project is a supervised machine-learning text classification system.

    The input is a written text response, such as a journal entry or survey answer.

    The output is one of three stress levels:

    - Low
    - Medium
    - High
    """)

    st.write("""
    ## Dataset

    The final dataset was created in Phase 1.

    It contains 5,523 text entries:

    - Low: 1,841
    - Medium: 1,841
    - High: 1,841

    The dataset was balanced so the model would not be biased toward one class.
    """)

    st.write("""
    ## Machine Learning Workflow

    1. Load the final balanced dataset
    2. Check missing values and duplicates
    3. Split data into training and testing
    4. Convert text into TF-IDF numerical features
    5. Train five models
    6. Compare model performance
    7. Save the best model
    8. Use the best model in this interface
    """)

# -----------------------------
# Page 3: Model Results
# -----------------------------
elif page == "Model Results":
    st.title("Model Results")

    st.write("""
    Five machine-learning models were trained and compared:

    1. Multinomial Naive Bayes
    2. Logistic Regression
    3. Linear SVM
    4. K-Nearest Neighbors
    5. Decision Tree
    """)

    results_data = {
        "Model": [
            "Logistic Regression",
            "Linear SVM",
            "Multinomial Naive Bayes",
            "K-Nearest Neighbors",
            "Decision Tree"
        ],
        "Accuracy": [
            0.777376,
            0.7557,
            0.717647,
            0.71,
            0.70
        ],
        "Macro F1": [
            0.778676,
            0.76,
            0.718450,
            0.71,
            0.70
        ]
    }

    results_df = pd.DataFrame(results_data)

    st.dataframe(results_df, use_container_width=True)

    st.write("""
    ## Best Model

    The best model was **Logistic Regression**.

    It achieved the highest Macro F1-score, which means it had the best balance across
    Low, Medium, and High stress classes.
    """)

    st.bar_chart(
        results_df.set_index("Model")["Macro F1"]
    )
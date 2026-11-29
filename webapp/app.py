import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

MODEL_PATH = Path(__file__).parent / "models" / "heart_disease_logistic_regression.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("❤️ Heart Disease Prediction")
st.caption("Educational machine-learning demonstration")

st.warning(
    "This application is for educational purposes only. It is not a medical "
    "device and cannot diagnose, rule out, or predict an individual's medical "
    "condition. Do not use its output for medical decisions."
)

st.write(
    "Enter values for the 13 input features used by the trained model. "
    "Use the coding notes beside categorical fields."
)

with st.form("prediction_form"):
    st.subheader("Patient information")

    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Sex (dataset code)", [0, 1], format_func=lambda x: "0 — female" if x == 0 else "1 — male")
        cp = st.selectbox(
            "Chest pain type (cp)",
            [0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 — typical angina",
                1: "1 — atypical angina",
                2: "2 — non-anginal pain",
                3: "3 — asymptomatic"
            }[x]
        )
        trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=50, max_value=250, value=120)
        chol = st.number_input("Serum cholesterol (mg/dl)", min_value=50, max_value=700, value=200)
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl (fbs)", [0, 1], format_func=lambda x: "0 — false" if x == 0 else "1 — true")
        restecg = st.selectbox(
            "Resting ECG result (restecg)", [0, 1, 2],
            format_func=lambda x: {
                0: "0 — normal",
                1: "1 — ST-T wave abnormality",
                2: "2 — left ventricular hypertrophy"
            }[x]
        )
    with c2:
        thalach = st.number_input("Maximum heart rate achieved (thalach)", min_value=40, max_value=250, value=150)
        exang = st.selectbox("Exercise-induced angina (exang)", [0, 1], format_func=lambda x: "0 — no" if x == 0 else "1 — yes")
        oldpeak = st.number_input("ST depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox(
            "Slope of peak exercise ST segment (slope)", [0, 1, 2],
            format_func=lambda x: {
                0: "0 — upsloping",
                1: "1 — flat",
                2: "2 — downsloping"
            }[x]
        )
        ca = st.selectbox("Number of major vessels (ca)", [0, 1, 2, 3, 4])
        thal = st.selectbox(
            "Thalassemia result (thal)", [0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 — unknown / not recorded",
                1: "1 — normal",
                2: "2 — fixed defect",
                3: "3 — reversible defect"
            }[x]
        )

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    try:
        model = load_model()
        prediction = int(model.predict(input_data)[0])

        st.subheader("Model output")
        if prediction == 1:
            st.error("The model classified this input as class 1.")
        else:
            st.success("The model classified this input as class 0.")

        st.caption(
            "Class labels reflect the dataset's target encoding (0 = no disease, "
            "1 = disease). This is not a diagnosis. Consult a qualified healthcare "
            "professional for medical assessment."
        )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            st.write("Model class scores")
            score_df = pd.DataFrame({
                "Dataset class": [str(c) for c in model.classes_],
                "Model score": probabilities
            })
            st.dataframe(score_df, hide_index=True, use_container_width=True)
            st.caption(
                "These are model-estimated class probabilities, not calibrated "
                "clinical risk estimates."
            )

    except Exception as exc:
        st.error(
            "The model could not make a prediction. Check that the uploaded "
            "model is the complete preprocessing-and-model pipeline and that "
            "the installed scikit-learn version matches the version used to save it."
        )
        st.exception(exc)

st.divider()
st.caption("Built with Python, Streamlit, pandas, scikit-learn and joblib.")

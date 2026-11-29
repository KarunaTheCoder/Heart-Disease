# Heart Disease Prediction Web App

A Streamlit interface for the trained Logistic Regression model from the Heart Disease Prediction project.

## Project structure

```text
heart-disease-webapp/
├── app.py
├── requirements.txt
└── models/
    └── heart_disease_logistic_regression.pkl
```

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place the trusted model file at:

   `models/heart_disease_logistic_regression.pkl`

4. Start the app:

   ```bash
   streamlit run app.py
   ```

## Important model compatibility note

The supplied pickle was saved with scikit-learn 1.6.1. The app pins that version because pickle-based scikit-learn models are version-sensitive. If loading fails, reproduce the model environment used during training and re-export the model from that environment.

Only load pickle/joblib files from a source you trust. Deserializing an untrusted pickle can execute arbitrary code.

## Medical disclaimer

This is an educational machine-learning demonstration, not a medical device. Its output is not a diagnosis or a clinical risk estimate. Do not use it for medical decisions.

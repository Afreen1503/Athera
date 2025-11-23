import streamlit as st
import pickle
import numpy as np

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# ---------- CUSTOM CSS ----------
st.markdown(
    """
    <style>
        /* Page background */
        .stApp {
            background: radial-gradient(circle at top, #1f2937 0, #020617 55%, #000000 100%);
            color: #e5e7eb;
            font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Remove default padding */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1100px;
        }

        /* Title */
        .app-title {
            text-align: center;
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: 0.03em;
        }

        .app-subtitle {
            text-align: center;
            font-size: 1rem;
            color: #9ca3af;
            margin-bottom: 1.8rem;
        }

        /* Glass card */
        .glass-card {
            background: rgba(15, 23, 42, 0.92);
            border-radius: 1.5rem;
            padding: 1.8rem 1.8rem 1.4rem 1.8rem;
            box-shadow:
                0 18px 45px rgba(0, 0, 0, 0.65),
                0 0 0 1px rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.35);
        }

        /* Field labels */
        label, .stRadio > label {
            font-weight: 500 !important;
            color: #e5e7eb !important;
        }

        /* Inputs */
        .stNumberInput > div > div > input,
        .stSelectbox > div > div {
            border-radius: 0.8rem !important;
        }

        /* Predict button */
        .stButton > button {
            width: 100%;
            border-radius: 999px;
            padding: 0.7rem 1rem;
            font-size: 1rem;
            font-weight: 600;
            border: none;
            background: linear-gradient(135deg, #f97373, #fb7185);
            color: white;
            transition: all 0.15s ease-in-out;
            box-shadow: 0 10px 25px rgba(248, 113, 113, 0.35);
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 30px rgba(248, 113, 113, 0.5);
        }

        /* Result card */
        .result-card {
            margin-top: 1.2rem;
            padding: 1rem 1.4rem;
            border-radius: 1rem;
            font-size: 1rem;
            font-weight: 600;
        }
        .result-ok {
            background: rgba(22, 163, 74, 0.14);
            border: 1px solid rgba(22, 163, 74, 0.7);
            color: #bbf7d0;
        }
        .result-bad {
            background: rgba(220, 38, 38, 0.16);
            border: 1px solid rgba(248, 113, 113, 0.85);
            color: #fecaca;
        }

        /* Footer */
        .footer {
            text-align: center;
            margin-top: 1.7rem;
            font-size: 0.8rem;
            color: #6b7280;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------- LOAD MODEL + SCALER ----------
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("atherra.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return model, scaler

model, scaler = load_artifacts()

# ---------- HEADER ----------
st.markdown(
    "<div class='app-title'>❤️ Heart Disease Prediction App</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='app-subtitle'>AI-powered risk prediction using clinical parameters</div>",
    unsafe_allow_html=True,
)

# ---------- MAIN CARD ----------
with st.container():
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        age = st.number_input("Age", min_value=1, max_value=120, value=52)
        sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
        cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", value=120)
        chol = st.number_input("Cholesterol Level (mg/dl)", value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = Yes, 0 = No)", [0, 1])

    with col_right:
        restecg = st.selectbox("Resting ECG (0–2)", [0, 1, 2])
        thalach = st.number_input("Maximum Heart Rate Achieved", value=150)
        exang = st.selectbox("Exercise-Induced Angina (1 = Yes, 0 = No)", [0, 1])
        oldpeak = st.number_input("ST Depression (Oldpeak)", value=1.0)
        slope = st.selectbox("Slope of Peak Exercise ST Segment (0–2)", [0, 1, 2])
        ca = st.selectbox("Number of Major Vessels (0–4)", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thalassemia (1 = Normal, 2 = Fixed, 3 = Reversible)", [1, 2, 3])

    st.markdown("---")

    # ---------- PREDICT BUTTON ----------
    predict_clicked = st.button("🔍 Predict Heart Disease Risk")

    # ---------- PREDICTION ----------
    if predict_clicked:
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                                restecg, thalach, exang, oldpeak,
                                slope, ca, thal]])

        scaled = scaler.transform(input_data)
        pred = int(model.predict(scaled)[0])

        if pred == 1:
            st.markdown(
                "<div class='result-card result-bad'>⚠️ High chance of Heart Disease detected. "
                "Please consult a healthcare professional for further evaluation.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='result-card result-ok'>✅ No major heart disease risk predicted. "
                "Maintain a healthy lifestyle and regular check-ups.</div>",
                unsafe_allow_html=True,
            )

    st.markdown("</div>", unsafe_allow_html=True)  # close glass-card

# ---------- SIDEBAR ----------
st.sidebar.header("📊 Model Details")
st.sidebar.write("- Algorithm: **Random Forest Classifier**")
st.sidebar.write("- Dataset: UCI / Kaggle Heart Disease")
st.sidebar.write("- Accuracy (test set): **≈ 98.5%**")
st.sidebar.write("- Inputs: 13 clinical features")

st.sidebar.header("📌 How to Read the Output")
st.sidebar.write("• **High chance** → Model predicts presence of heart disease (1).")
st.sidebar.write("• **No major risk** → Model predicts absence of heart disease (0).")
st.sidebar.write("This is a *support tool*, not a medical diagnosis.")

# ---------- FOOTER ----------
st.markdown(
    "<div class='footer'>Made with ❤️ by Afreen Fathima · Department of CSE</div>",
    unsafe_allow_html=True,
)

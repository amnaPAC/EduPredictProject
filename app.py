import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path

# ---------------------------------------------------------
# EduPredict - Student Academic Outcome Prediction
# Uses the saved ANN model, StandardScaler and LabelEncoder.
# Keep these three files in the same GitHub repository:
# edupredict_model1.keras, scaler.pkl, label_encoder.pkl
# ---------------------------------------------------------

st.set_page_config(
    page_title="EduPredict | Student Outcome Prediction",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        background: linear-gradient(110deg, #101b65, #2456a6);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin: 0;}
    .hero p {color: #e7edff; margin-bottom: 0;}
    .result {
        padding: 1.2rem;
        border-radius: 12px;
        background: white;
        border: 1px solid #e1e7f0;
        text-align: center;
    }
    .small-note {color: #64748b; font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "edupredict_model1.keras"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"

FEATURES = [
    "Marital Status",
    "Application order",
    "Daytime/evening attendance",
    "Previous qualification (grade)",
    "Admission grade",
    "Educational special needs",
    "Scholarship holder",
    "Course",
    "Previous qualification",
    "Father's qualification",
    "Displaced",
    "Debtor",
    "Gender",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)"
]

@st.cache_resource
def load_artifacts():
    missing = [p.name for p in (MODEL_PATH, SCALER_PATH, ENCODER_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing project file(s): " + ", ".join(missing) +
            ". Upload all three model files to the same GitHub repository as app.py."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, scaler, encoder

st.markdown("""
<div class="hero">
  <h1>🎓 EduPredict</h1>
  <p>Student Academic Outcome Prediction using an Artificial Neural Network</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter the student's personal, admission and first-semester academic "
    "information to estimate the likely academic outcome."
)
st.info(
    "EduPredict provides an estimated outcome — Dropout, Enrolled or Graduate. "
    "It is a decision-support prediction, not a guarantee of a student's future result."
)

# User-friendly labels mapped to the original numeric values used by the model.
def select_code(label, options, key):
    selected_label = st.selectbox(label, list(options.keys()), key=key)
    return options[selected_label]

yes_no = {"No": 0, "Yes": 1}

marital_options = {
    "Single": 1,
    "Married": 2,
    "Widowed": 3,
    "Divorced": 4,
    "Living with partner": 5,
    "Legally separated": 6
}

application_options = {
    "First choice": 0,
    "Second choice": 1,
    "Third choice": 2,
    "Fourth choice": 3,
    "Fifth choice": 4,
    "Sixth choice": 5,
    "Seventh choice": 6,
    "Eighth choice": 7,
    "Ninth choice": 8,
    "Tenth choice": 9
}

attendance_options = {
    "Daytime classes": 1,
    "Evening classes": 0
}

course_options = {
    "Biofuel Production Technologies": 33,
    "Animation and Multimedia Design": 171,
    "Social Service (Evening)": 8014,
    "Agronomy": 9003,
    "Communication Design": 9070,
    "Veterinary Nursing": 9085,
    "Informatics Engineering": 9119,
    "Equiniculture": 9130,
    "Management": 9147,
    "Social Service": 9238,
    "Tourism": 9254,
    "Nursing": 9500,
    "Oral Hygiene": 9556,
    "Advertising and Marketing Management": 9670,
    "Journalism and Communication": 9773,
    "Basic Education": 9853,
    "Management (Evening)": 9991
}

previous_qualification_options = {
    "Secondary education": 1,
    "Higher education - bachelor's degree": 2,
    "Higher education - degree": 3,
    "Higher education - master's degree": 4,
    "Higher education - doctorate": 5,
    "Higher education - incomplete": 6,
    "12th year - not completed": 9,
    "11th year - not completed": 10,
    "Other 11th year qualification": 12,
    "10th year": 14,
    "10th year - not completed": 15,
    "Basic education - 3rd cycle": 19,
    "Basic education - 2nd cycle": 38,
    "Technological specialization course": 39,
    "Higher education - 1st cycle": 40,
    "Professional higher technical course": 42,
    "Higher education - master's degree (2nd cycle)": 43
}

father_qualification_options = {
    "Secondary education": 1,
    "Higher education - bachelor's degree": 2,
    "Higher education - degree": 3,
    "Higher education - master's degree": 4,
    "Higher education - doctorate": 5,
    "Higher education - incomplete": 6,
    "12th year - not completed": 9,
    "11th year - not completed": 10,
    "7th year (old system)": 11,
    "Other 11th year qualification": 12,
    "10th year": 14,
    "General commerce course": 18,
    "Basic education - 3rd cycle": 19,
    "Complementary high school course": 20,
    "Technical-professional course": 22,
    "Complementary high school - not completed": 25,
    "7th year": 26,
    "General high school - 2nd cycle": 27,
    "9th year - not completed": 29,
    "8th year": 30,
    "Administration and commerce course": 31,
    "Unknown education": 34,
    "Cannot read or write": 35,
    "Can read (below 4th year)": 36,
    "Basic education - 1st cycle": 37,
    "Basic education - 2nd cycle": 38,
    "Technological specialization course": 39,
    "Higher education - 1st cycle": 40,
    "Specialized higher studies": 41,
    "Professional higher technical course": 42,
    "Higher education - master's degree (2nd cycle)": 43,
    "Higher education - doctorate": 44
}

st.subheader("1. Personal and admission information")
c1, c2, c3 = st.columns(3)

with c1:
    marital_status = select_code("Marital status", marital_options, "marital")
    application_order = select_code("Application preference", application_options, "application")
    attendance = select_code("Attendance type", attendance_options, "attendance")
    gender = select_code("Gender", {"Female": 0, "Male": 1}, "gender")

with c2:
    special_needs = select_code("Educational special needs", yes_no, "special")
    scholarship = select_code("Scholarship holder", yes_no, "scholarship")
    displaced = select_code("Displaced student", yes_no, "displaced")
    debtor = select_code("Debtor", yes_no, "debtor")

with c3:
    course = select_code("Study program", course_options, "course")
    previous_qualification = select_code(
        "Previous qualification", previous_qualification_options, "previous_qualification"
    )
    father_qualification = select_code(
        "Father's qualification", father_qualification_options, "father_qualification"
    )

st.subheader("2. Grades and student age")
g1, g2, g3 = st.columns(3)
with g1:
    previous_grade = st.number_input(
        "Previous qualification grade", min_value=0.0, max_value=200.0,
        value=130.0, step=1.0
    )
with g2:
    admission_grade = st.number_input(
        "Admission grade", min_value=0.0, max_value=200.0,
        value=130.0, step=1.0
    )
with g3:
    age = st.number_input(
        "Age at enrollment", min_value=16, max_value=100,
        value=20, step=1
    )

st.subheader("3. First-semester academic information")
s1, s2, s3 = st.columns(3)
with s1:
    credited = st.number_input("Curricular units credited", min_value=0, max_value=100, value=0, step=1)
    enrolled = st.number_input("Curricular units enrolled", min_value=0, max_value=100, value=6, step=1)
with s2:
    evaluations = st.number_input("Curricular units evaluated", min_value=0, max_value=100, value=6, step=1)
    approved = st.number_input("Curricular units approved", min_value=0, max_value=100, value=4, step=1)
with s3:
    semester_grade = st.number_input(
        "First-semester grade", min_value=0.0, max_value=20.0,
        value=12.0, step=0.5
    )
    without_evaluations = st.number_input(
        "Curricular units without evaluations", min_value=0, max_value=100,
        value=0, step=1
    )

st.divider()

if st.button("Predict Student Outcome", type="primary", use_container_width=True):
    try:
        model, scaler, encoder = load_artifacts()

        input_values = [
            marital_status,
            application_order,
            attendance,
            previous_grade,
            admission_grade,
            special_needs,
            scholarship,
            course,
            previous_qualification,
            father_qualification,
            displaced,
            debtor,
            gender,
            age,
            credited,
            enrolled,
            evaluations,
            approved,
            semester_grade,
            without_evaluations
        ]

        input_df = pd.DataFrame([input_values], columns=FEATURES)
        scaled_input = scaler.transform(input_df)
        probabilities = model.predict(scaled_input, verbose=0)[0]

        predicted_index = int(np.argmax(probabilities))
        predicted_label = encoder.inverse_transform([predicted_index])[0]

        st.subheader("Prediction result")
        st.markdown(
            f'<div class="result"><h2>{predicted_label}</h2>'
            f'<p>Predicted academic outcome</p></div>',
            unsafe_allow_html=True
        )

        st.write("### Prediction probabilities")
        probability_data = pd.DataFrame({
            "Outcome": encoder.classes_,
            "Probability": probabilities
        })
        probability_data["Probability (%)"] = (
            probability_data["Probability"] * 100
        ).round(2)
        st.bar_chart(probability_data.set_index("Outcome")["Probability (%)"])
        st.dataframe(
            probability_data[["Outcome", "Probability (%)"]],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "The probabilities are model estimates based on the information entered. "
            "They should be interpreted as guidance, not certainty."
        )

    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")
        st.info(
            "Check that app.py and all three saved model files are in the same "
            "GitHub repository, and that the model files match this 20-feature model."
        )

with st.expander("About EduPredict"):
    st.write(
        "EduPredict is an academic outcome prediction prototype developed using "
        "an Artificial Neural Network (ANN). It uses 20 personal, admission and "
        "first-semester features to estimate one of three outcomes: Dropout, "
        "Enrolled or Graduate."
    )
    st.write(
        "This tool is intended for educational demonstration and early-support "
        "exploration. It should not be used as the sole basis for academic decisions."
    )

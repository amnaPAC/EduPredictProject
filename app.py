
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path

# ---------------------------------------------------------
# EduPredict - Student Academic Outcome Prediction
# ---------------------------------------------------------

st.set_page_config(
    page_title="EduPredict | Student Outcome Prediction",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------------------------------
# CUSTOM DESIGN
# ---------------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #E9EDFF 0%, #F7F8FF 55%, #EEF1FF 100%);
    color: #14265F;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1350px;
}

.hero {
    background: linear-gradient(110deg, #192F78, #405BC1, #788BEA);
    padding: 30px 34px;
    border-radius: 20px;
    margin-bottom: 24px;
    box-shadow: 0 5px 18px rgba(32, 52, 130, 0.16);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 42px;
    margin: 0;
    font-weight: 800;
}

.hero p {
    color: #E8ECFF !important;
    font-size: 17px;
    margin-top: 8px;
}

h1, h2, h3, h4 {
    color: #172D70 !important;
}

p, label, .stMarkdown, .stCaption {
    color: #26396F;
}

div[data-testid="stSelectbox"],
div[data-testid="stNumberInput"] {
    background: transparent;
}

div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #C5CEFA !important;
    border-radius: 10px !important;
    min-height: 43px;
}

div[data-baseweb="select"] span {
    color: #172D70 !important;
    font-weight: 600;
}

div[data-testid="stNumberInput"] input {
    background: #FFFFFF !important;
    color: #172D70 !important;
    border: 1px solid #C5CEFA !important;
    border-radius: 10px !important;
    font-weight: 600;
}

input {
    color: #172D70 !important;
}

div[data-testid="stAlert"] {
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid #D5DCFF;
}

div.stButton > button {
    background: linear-gradient(100deg, #304DB0, #192F87);
    color: #FFFFFF !important;
    border: none;
    border-radius: 12px;
    padding: 13px;
    font-size: 17px;
    font-weight: 700;
    box-shadow: 0 4px 12px rgba(40, 60, 150, 0.18);
}

div.stButton > button:hover {
    background: #172D70;
    color: #FFFFFF !important;
    border: none;
}

.result-card {
    background: #FFFFFF;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #CCD4FF;
    text-align: center;
    box-shadow: 0 4px 15px rgba(35, 55, 130, 0.09);
}

.result-card h2 {
    font-size: 34px;
    margin: 0;
    color: #243F9A !important;
}

.result-card p {
    color: #53658F !important;
}

div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #D5DCFF;
    border-radius: 12px;
}

div[data-testid="stExpander"] summary p {
    color: #172D70 !important;
    font-weight: 600;
}

hr {
    border-color: #CBD3FF;
}


/* Force light dropdown styling */

.stApp {
    color-scheme: light;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #C5CEFA !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #172D70 !important;
}

div[data-baseweb="popover"] {
    background-color: #FFFFFF !important;
}

div[data-baseweb="popover"] li {
    background-color: #FFFFFF !important;
    color: #172D70 !important;
}

div[data-testid="stNumberInput"] button {
    background-color: #FFFFFF !important;
    color: #172D70 !important;
    border-color: #C5CEFA !important;
}


/* Fix prediction button text visibility */

div[data-testid="stButton"] button {
    background: linear-gradient(100deg, #304DB0, #192F87) !important;
    color: #FFFFFF !important;
    border: none !important;
}

div[data-testid="stButton"] button p,
div[data-testid="stButton"] button span,
div[data-testid="stButton"] button div {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

div[data-testid="stButton"] button:hover {
    background: #172D70 !important;
    color: #FFFFFF !important;
}


</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# MODEL FILES
# ---------------------------------------------------------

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

    missing = [
        p.name for p in
        (MODEL_PATH, SCALER_PATH, ENCODER_PATH)
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing files: " + ", ".join(missing)
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)

    return model, scaler, encoder


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🎓 EduPredict</h1>
    <p>Student Academic Outcome Prediction using an Artificial Neural Network</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter the student's personal, admission and academic "
    "information to estimate the likely academic outcome."
)

st.info(
    "EduPredict estimates one of three outcomes: "
    "Dropout, Enrolled or Graduate. "
    "The prediction is an estimate, not a guarantee."
)


# ---------------------------------------------------------
# DROPDOWN HELPER
# ---------------------------------------------------------

def select_code(label, options, key):

    selected = st.selectbox(
        label,
        list(options.keys()),
        key=key
    )

    return options[selected]


yes_no = {
    "No": 0,
    "Yes": 1
}


# ---------------------------------------------------------
# GRADE OPTIONS
# Letter grades are converted to representative
# numerical values expected by the trained model.
# ---------------------------------------------------------

previous_grade_options = {
    "A+ (Excellent)": 190,
    "A (Very Good)": 170,
    "B+ (Good)": 150,
    "B (Above Average)": 130,
    "C (Average)": 110,
    "D (Below Average)": 90,
    "F (Fail)": 40
}

semester_grade_options = {
    "A+ (Excellent)": 19.0,
    "A (Very Good)": 17.0,
    "B+ (Good)": 15.0,
    "B (Above Average)": 13.0,
    "C (Average)": 11.0,
    "D (Below Average)": 9.0,
    "F (Fail)": 4.0
}


# ---------------------------------------------------------
# PERSONAL AND ADMISSION OPTIONS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# SECTION 1: PERSONAL AND ADMISSION INFORMATION
# ---------------------------------------------------------

st.subheader("1. Personal and Admission Information")

c1, c2, c3 = st.columns(3)

with c1:

    marital_status = select_code(
        "Marital status",
        marital_options,
        "marital"
    )

    application_order = select_code(
        "Application preference",
        application_options,
        "application"
    )

    attendance = select_code(
        "Attendance type",
        attendance_options,
        "attendance"
    )

    gender = select_code(
        "Gender",
        {"Female": 0, "Male": 1},
        "gender"
    )

with c2:

    special_needs = select_code(
        "Educational special needs",
        yes_no,
        "special"
    )

    scholarship = select_code(
        "Scholarship holder",
        yes_no,
        "scholarship"
    )

    displaced = select_code(
        "Displaced student",
        yes_no,
        "displaced"
    )

    debtor = select_code(
        "Debtor",
        yes_no,
        "debtor"
    )

with c3:

    course = select_code(
        "Study program",
        course_options,
        "course"
    )

    previous_qualification = select_code(
        "Previous qualification",
        previous_qualification_options,
        "previous_qualification"
    )

    father_qualification = select_code(
        "Father's qualification",
        father_qualification_options,
        "father_qualification"
    )


# ---------------------------------------------------------
# SECTION 2: GRADES AND AGE
# ---------------------------------------------------------

st.divider()

st.subheader("2. Grades and Student Age")

st.caption(
    ""
)

g1, g2, g3 = st.columns(3)

with g1:

    previous_grade = select_code(
        "Previous qualification grade",
        previous_grade_options,
        "previous_grade"
    )

with g2:

    admission_grade = select_code(
        "Admission grade",
        previous_grade_options,
        "admission_grade"
    )

with g3:

    age = st.number_input(
        "Age at enrollment",
        min_value=16,
        max_value=100,
        value=20,
        step=1
    )


# ---------------------------------------------------------
# SECTION 3: FIRST SEMESTER INFORMATION
# ---------------------------------------------------------

st.divider()

st.subheader("3. First-Semester Academic Information")

st.caption(
    "Enter the student's first-semester academic performance."
)

s1, s2, s3 = st.columns(3)

with s1:

    st.markdown(
    """
    <div style="font-size: 14px; font-weight: 600;">
        Subjects credited
    </div>
    <div style="font-size: 11px; color: #68738A; margin-bottom: 5px;">
        Subjects already credited to the student.
    </div>
    """,
    unsafe_allow_html=True
)

credited = st.number_input(
    " ",
    min_value=0,
    max_value=100,
    value=0,
    step=1,
    label_visibility="collapsed"
)

    st.caption("Total subjects the student has registered for.")
    enrolled = st.number_input(
        "Subjects enrolled",
        min_value=0,
        max_value=100,
        value=6,
        step=1
    )

with s2:

    st.caption("Subjects in which the student's performance has been checked.")
    evaluations = st.number_input(
        "Subjects evaluated",
        min_value=0,
        max_value=100,
        value=6,
        step=1
    )

    st.caption("Subjects the student has successfully passed.")
    approved = st.number_input(
        "Subjects approved",
        min_value=0,
        max_value=100,
        value=4,
        step=1
    )

with s3:

    st.caption("Overall grade the student received in the first semester.")
    semester_grade = select_code(
        "First-semester grade",
        semester_grade_options,
        "semester_grade"
    )

    st.caption("Subjects for which the student's performance has not been evaluated.")
    without_evaluations = st.number_input(
        "Subjects without evaluations",
        min_value=0,
        max_value=100,
        value=0,
        step=1
    )


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

st.divider()

if st.button(
    "🎓 Predict Student Outcome",
    type="primary",
    use_container_width=True
):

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

        input_df = pd.DataFrame(
            [input_values],
            columns=FEATURES
        )

        scaled_input = scaler.transform(input_df)

        probabilities = model.predict(
            scaled_input,
            verbose=0
        )[0]

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_label = encoder.inverse_transform(
            [predicted_index]
        )[0]

        # Result

        st.divider()

        st.subheader("Prediction Result")

        st.markdown(
            f"""
            <div class="result-card">
                <h2>{predicted_label}</h2>
                <p>Predicted Academic Outcome</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Probabilities

        st.subheader("Prediction Probabilities")

        probability_data = pd.DataFrame({
            "Outcome": encoder.classes_,
            "Probability": probabilities
        })

        probability_data["Probability (%)"] = (
            probability_data["Probability"] * 100
        ).round(2)

        st.bar_chart(
            probability_data.set_index("Outcome")[
                "Probability (%)"
            ]
        )

        st.dataframe(
            probability_data[
                ["Outcome", "Probability (%)"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Probabilities are model estimates based on the "
            "information entered. They are not guaranteed results."
        )

    except Exception as error:

        st.error(
            f"Prediction could not be completed: {error}"
        )

        st.info(
            "Check that app.py and all three saved model files "
            "are available in the same GitHub repository."
        )


# ---------------------------------------------------------
# ABOUT EDUPREDICT
# ---------------------------------------------------------

with st.expander("ℹ️ About EduPredict"):

    st.write(
        "EduPredict is a student academic outcome prediction "
        "prototype developed using an Artificial Neural Network (ANN)."
    )

    st.write(
        "It uses 20 personal, admission and first-semester "
        "features to estimate three possible outcomes: "
        "Dropout, Enrolled or Graduate."
    )

    st.write(
        "This project is designed for educational demonstration "
        "and early academic support exploration."
    )

    st.caption(
        "Developed as an Artificial Neural Network and Deep Learning project."
    )

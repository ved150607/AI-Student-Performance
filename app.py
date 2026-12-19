
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Page Configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# Custom Title
st.title("🎓 Student Performance Prediction System")
st.write(
    "An AI and Machine Learning based application "
    "to predict student academic performance."
)

st.divider()

# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv("dataset.csv")

data = load_data()

# Train Machine Learning Model
X = data[[
    "study_hours",
    "attendance",
    "previous_marks"
]]

y = data["final_marks"]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Dashboard
st.subheader("📊 Student Performance Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(data))
col2.metric(
    "Average Marks",
    f"{data['final_marks'].mean():.2f}"
)
col3.metric(
    "Average Attendance",
    f"{data['attendance'].mean():.1f}%"
)

st.divider()

# Student Input Section
st.subheader("📝 Enter Student Details")

with st.form("student_form"):

    student_name = st.text_input(
        "Student Name"
    )

    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.number_input(
            "Daily Study Hours",
            min_value=0.0,
            max_value=12.0,
            value=5.0,
            step=0.5
        )

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0,
            max_value=100,
            value=75
        )

    with col2:
        previous_marks = st.number_input(
            "Previous Exam Marks",
            min_value=0,
            max_value=100,
            value=60
        )

    submit = st.form_submit_button(
        "🔮 Predict Student Performance"
    )

# Prediction
if submit:

    if not student_name.strip():
        st.warning("Please enter student name.")

    else:
        input_data = pd.DataFrame(
            [[study_hours, attendance, previous_marks]],
            columns=[
                "study_hours",
                "attendance",
                "previous_marks"
            ]
        )

        prediction = model.predict(input_data)[0]

        prediction = max(0, min(100, prediction))

        st.divider()

        st.subheader("📈 Prediction Result")

        st.success(
            f"Prediction completed for {student_name}!"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Marks",
            f"{prediction:.2f}/100"
        )

        if prediction >= 75:
            category = "Excellent"
            message = "Strong predicted academic performance."

        elif prediction >= 60:
            category = "Good"
            message = "Good predicted academic performance."

        elif prediction >= 40:
            category = "Average"
            message = "There is room for improvement."

        else:
            category = "Needs Improvement"
            message = "More academic support may be helpful."

        col2.metric(
            "Performance Category",
            category
        )

        st.info(message)

        st.progress(int(prediction))

        st.caption(
            "Note: This is an educational demonstration "
            "based on a small sample dataset. Predictions "
            "are estimates, not guaranteed exam results."
        )

# Dataset Display
st.divider()

st.subheader("📚 Student Dataset")

st.dataframe(
    data,
    use_container_width=True
)

# Footer
st.divider()

st.caption(
    "Student Performance Prediction System | "
    "Python | Machine Learning | Streamlit"
)

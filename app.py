import streamlit as st
import pandas as pd
import joblib

model = joblib.load('student_shortlisted_model.pkl')

st.title("Student Shortlist/Not Shortlisted Prediction")

st.write("Enter student details below:")

aptitude_score = st.number_input("Aptitude Score", min_value=0, max_value=100, step=1)
communication_score = st.number_input("Communication Score", min_value=0, max_value=100, step=1)

if st.button("Predict Shortlist/Not Shortlisted"):
    input_data = pd.DataFrame({
        'Aptitude_Score': [aptitude_score],
        'Communication_Score': [communication_score]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success("Prediction: Shortlisted")
    else:
        st.error("Prediction: Unshortlisted")

    st.write(
        "Estimated probability of shortlisting:",
        f"{probability[1] * 100:.2f}%"
    )

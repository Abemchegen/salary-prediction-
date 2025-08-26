import streamlit as st
import numpy as np
import pickle

# Load your model and tfidf
model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

# Title
st.title('💼 Salary Predictor App')

# Inputs
age = st.number_input('Enter your Age:', min_value=15, max_value=100, value=25)
gender_input = st.selectbox('Select Gender:', ['Male', 'Female'])
education_input = st.selectbox('Select Education Level:', ["High School", "Bachelor's", "Master's", "PhD"])
years_experience = st.number_input('Years of Experience:', min_value=0.0, max_value=50.0, value=2.0)
job_title_input = st.text_input('Enter your Job Title:')

if st.button('Predict Salary'):
    # Preprocess
    gender = 0 if gender_input.lower() == 'male' else 1

    education_mapping = {
        "High School": 0,
        "Bachelor's": 1,
        "Master's": 2,
        "PhD": 3
    }
    education_level = education_mapping.get(education_input, 1)

    # TF-IDF on job title
    job_title_features = tfidf.transform([job_title_input])
    job_title_array = job_title_features.toarray()

    # Combine all features
    input_features = np.hstack([[age, gender, education_level, years_experience], job_title_array[0]])

    # Predict
    predicted_salary = model.predict([input_features])[0]

    st.success(f"💵 Estimated Salary: ${predicted_salary:,.2f}")

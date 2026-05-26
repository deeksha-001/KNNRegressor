import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Insurance Cost Prediction",
    page_icon="💰",
    layout="wide"
)

model = joblib.load("knn_model.pkl")

scaler = joblib.load("scaler.pkl")

training_columns = joblib.load(
    "training_columns.pkl"
)

st.title("💰 Insurance Cost Prediction using KNN")

st.write(
    "Enter details below to estimate medical insurance charges."
)

col1, col2 = st.columns(2)

with col1:

    age = st.slider(
        "Age",
        18,
        100,
        30
    )

    bmi = st.slider(
        "BMI",
        10.0,
        50.0,
        25.0
    )

    children = st.slider(
        "Children",
        0,
        10,
        0
    )

with col2:

    sex = st.selectbox(
        "Sex",
        ["male", "female"]
    )

    smoker = st.selectbox(
        "Smoker",
        ["yes", "no"]
    )

    region = st.selectbox(
        "Region",
        [
            "northeast",
            "northwest",
            "southeast",
            "southwest"
        ]
    )

input_data = pd.DataFrame({

    "age": [age],

    "bmi": [bmi],

    "children": [children],

    f"sex_{sex}": [1],

    f"smoker_{smoker}": [1],

    f"region_{region}": [1]

})

for col in training_columns:

    if col not in input_data.columns:

        input_data[col] = 0

input_data = input_data[training_columns]

input_scaled = scaler.transform(input_data)

if st.button("Predict Insurance Cost"):

    prediction = model.predict(
        input_scaled
    )

    st.success(
        f"Estimated Insurance Cost: ${prediction[0]:,.2f}"
    )
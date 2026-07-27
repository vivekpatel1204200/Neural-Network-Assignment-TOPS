# task 4 - real time single song prediction with confidence
import streamlit as st
import numpy as np
import joblib

model = joblib.load('genre_model.pkl')

st.title("Real-Time Genre Prediction")

feature1 = st.number_input("Tempo score")
feature2 = st.number_input("Energy score")
feature3 = st.number_input("Danceability score")
feature4 = st.number_input("Acousticness score")
feature5 = st.number_input("Valence score")

if st.button("Predict"):
    features = np.array([[feature1, feature2, feature3, feature4, feature5]])
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features).max()
    st.success(f"Predicted genre: {prediction} (confidence: {proba:.2f})")

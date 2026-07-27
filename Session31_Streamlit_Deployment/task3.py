# task 3 - streamlit csv upload interface
import streamlit as st
import pandas as pd
import joblib

model = joblib.load('genre_model.pkl')

st.title("Music Genre Predictor")

uploaded_file = st.file_uploader("Upload CSV with audio features", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    predictions = model.predict(df)
    df['predicted_genre'] = predictions
    st.write(df)

import streamlit as st
import numpy as np
import pickle
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = keras.models.load_model("sentiment_model.keras")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

maxlen = 200  # same as training

st.title("🎬 Movie Review Sentiment Analysis")

review = st.text_area("Enter your review:")

if st.button("Predict"):

    seq = tokenizer.texts_to_sequences([review])
    padded = pad_sequences(seq, maxlen=maxlen)

    prediction = model.predict(padded)[0][0]

    st.write("Probability:", prediction)

    if prediction > 0.5:
        st.success("👍 Positive Review")
    else:
        st.error("👎 Negative Review")

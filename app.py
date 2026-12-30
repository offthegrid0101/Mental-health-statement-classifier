import pandas as pd
import streamlit as st

from predict import predict

HELP = ("If you are thinking about harming yourself, please get help now: "
        "Tele-MANAS 14416 (India, free), emergency 112, or someone you trust.")

st.title("Mental Health Statement Classifier")
st.caption("Student NLP project. Not a diagnosis, and it is often wrong.")
st.info(HELP)

text = st.text_area("Enter a statement")
if st.button("Classify") and text.strip():
    label, scores = predict(text)
    if label is None:
        st.warning("Not enough known words to classify this.")
    else:
        st.subheader(f"Closest group: {label}")
        st.bar_chart(pd.Series(scores, name="cosine similarity"))

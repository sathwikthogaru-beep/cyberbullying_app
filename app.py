import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords')
# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

st.title("Cyberbullying Detection App")

text = st.text_area("Enter Comment")

if st.button("Predict"):
    processed = preprocess(text)
    vec = vectorizer.transform([processed])
    prediction = model.predict(vec)[0]
    probability = model.predict_proba(vec)[0][prediction]

    if prediction == 1:
        st.error(f"Cyberbullying Detected ({probability*100:.2f}%)")
    else:
        st.success(f"Safe Comment ({probability*100:.2f}%)")
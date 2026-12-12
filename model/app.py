
import streamlit as st
import joblib
import re
import nltk

from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

 #NLTK resources 
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

#  trained model and vectorizer
model = joblib.load("model/best_spam_model.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# Text preprocessing function
def preprocess_text(text):

    text = text.lower()

    text = BeautifulSoup(
        text, "html.parser"
    ).get_text(separator=" ")

    text = re.sub(
        r"http\S+|www\S+", "", text
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        "", text
    )

    text = re.sub(
        r"\d+", "", text
    )

    text = re.sub(
        r"[^a-zA-Z\s]", " ", text
    )

    words = word_tokenize(text)

    words = [
        word for word in words
        if word not in stop_words and len(word) > 2
    ]

    words = [
        stemmer.stem(word) for word in words
    ]

    return " ".join(words)


# Streamlit page configuration
st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="centered"
)

# Application title
st.title("📧 Email Spam Detection System")

st.write(
    "Enter an email message below to check "
    "whether it is Spam or Ham."
)

st.divider()

# Email input
email_text = st.text_area(
    "Enter Email Content",
    height=200,
    placeholder="Paste your email message here..."
)



# Load all five trained models
all_models = {
    "Naive Bayes": joblib.load("model/naive_bayes.pkl"),
    "Logistic Regression": joblib.load("model/logistic_regression.pkl"),
    "Decision Tree": joblib.load("model/decision_tree.pkl"),
    "Random Forest": joblib.load("model/random_forest.pkl"),
    "SVM": joblib.load("model/svm.pkl")
}

# Prediction button
if st.button("Check Email", type="primary"):

    if not email_text.strip():
        st.warning("Please enter an email message.")

    else:
        cleaned_text = preprocess_text(email_text)

        if not cleaned_text.strip():
            st.warning("No meaningful text found after preprocessing.")

        else:
            email_vector = tfidf.transform([cleaned_text])

            # Best model prediction
            prediction = model.predict(email_vector)[0]

            st.write("Cleaned email:", cleaned_text)
            st.write("Best Model Prediction:", prediction)

            if prediction == "spam":
                st.error("🚨 SPAM EMAIL DETECTED!")
                st.write("This email has been classified as Spam.")
            else:
                st.success("✅ LEGITIMATE EMAIL (HAM)")
                st.write("This email has been classified as Ham.")

            # Compare all five algorithms
            st.divider()
            st.subheader("Comparison of ML Algorithms")

            for name, current_model in all_models.items():
                result = current_model.predict(email_vector)[0]
                st.write(f"**{name}:** {result}")

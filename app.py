import streamlit as st
import pickle

# Load models
lr_model = pickle.load(open("logistic_model.pkl", "rb"))
knn_model = pickle.load(open("knn_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page Title
st.title("📧 Email Spam Detection Dashboard")

st.write("This dashboard predicts whether an email is Spam or Not Spam using:")
st.write("• Logistic Regression")
st.write("• K-Nearest Neighbors")

# Text Input
email_text = st.text_area("Enter Email Text Here:")

# Predict Button
if st.button("Predict"):

    if email_text != "":
        
        # Convert text to TF-IDF
        transformed_text = vectorizer.transform([email_text])
        
        # Predictions
        lr_prediction = lr_model.predict(transformed_text)
        knn_prediction = knn_model.predict(transformed_text)
        
        # Logistic Result
        if lr_prediction[0] == 1:
            st.error("Logistic Regression: 🚨 Spam Email")
        else:
            st.success("Logistic Regression: ✅ Not Spam")
        
        # KNN Result
        if knn_prediction[0] == 1:
            st.error("KNN: 🚨 Spam Email")
        else:
            st.success("KNN: ✅ Not Spam")
    
    else:
        st.warning("Please enter email text.")
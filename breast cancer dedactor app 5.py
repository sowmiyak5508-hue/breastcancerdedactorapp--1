import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# --- Set background image ---
def set_bg(image_file):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("{image_file}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Replace with your image URL or local file path
set_bg("background1.jpg")

# --- Load model ---
with open("breast_cancer_model.pkl", "rb") as f:
    model = pickle.load(f)

# --- Input features ---
st.title("Breast Cancer Detector")

mean_radius = st.number_input("Mean Radius", min_value=0.0, max_value=1000.0, value=10.0)
mean_texture = st.number_input("Mean Texture", min_value=0.0, max_value=1000.0, value=10.0)
perimeter = st.number_input("Perimeter", min_value=0.0, max_value=10000.0, value=50.0)
area = st.number_input("Area", min_value=0.0, max_value=10000.0, value=200.0)
mean_smoothness = st.number_input("Mean Smoothness", min_value=0.0, max_value=10.0, value=0.1)

user_input = np.array([[mean_radius, mean_texture, perimeter, area, mean_smoothness]])

# If your model used scaling, uncomment and load scaler
# with open("scaler.pkl", "rb") as f:
#     scaler = pickle.load(f)
# user_input = scaler.transform(user_input)

# --- Prediction ---
prediction = model.predict(user_input)
if prediction[0] == 0:  # adjust if your model uses 1 for malignant
    result = "Malignant"
    color = "red"
else:
    result = "Benign"
    color = "green"

st.markdown(f"<h2 style='color:{color};'>Prediction: {result}</h2>", unsafe_allow_html=True)

# --- Bar graph ---
features = ['Mean Radius', 'Mean Texture', 'Perimeter', 'Area', 'Mean Smoothness']
values = [mean_radius, mean_texture, perimeter, area, mean_smoothness]

plt.figure(figsize=(8,5))
sns.barplot(x=features, y=values, palette="viridis")
plt.title(f'Patient Data - Prediction: {result}')
plt.ylabel('Value')
plt.xticks(rotation=30)
st.pyplot(plt)
import streamlit as st
import numpy as np
from utils import sig, map_feature  # Provided helper functions

# Set page title and layout
st.set_page_config(page_title="Logistic Regression Classifier", layout="centered")
st.title("🎓 Logistic Regression Classifier")
st.markdown("Predict admission to university or microchip quality based on two test scores.")

# Load trained models (make sure the .npy files are in the same directory)
@st.cache_resource
def load_models():
    w_admission = np.load('w_admission.npy')
    b_admission = np.load('b_admission.npy')
    w_microchips = np.load('w_microchips.npy')
    b_microchips = np.load('b_microchips.npy')
    return (w_admission, b_admission), (w_microchips, b_microchips)

try:
    (w_admission, b_admission), (w_microchips, b_microchips) = load_models()
except FileNotFoundError:
    st.error("Model files not found. Please ensure 'w_admission.npy', 'b_admission.npy', "
             "'w_microchips.npy', and 'b_microchips.npy' are in the same directory.")
    st.stop()

# Sidebar for dataset selection
dataset = st.sidebar.radio("Choose dataset:", ("Admission (exam scores)", "Microchip (test scores)"))

# Input fields
if dataset == "Admission (exam scores)":
    st.header("Admission Prediction")
    st.markdown("Enter the applicant's scores on two exams:")
    score1 = st.number_input("Exam 1 score", min_value=0.0, max_value=100.0, value=50.0, step=0.5)
    score2 = st.number_input("Exam 2 score", min_value=0.0, max_value=100.0, value=50.0, step=0.5)
    w = w_admission
    b = b_admission
    X_input = np.array([score1, score2])
else:
    st.header("Microchip Quality Prediction")
    st.markdown("Enter the microchip's test results (values can be negative or positive):")
    test1 = st.number_input("Test 1 score", min_value=-2.0, max_value=2.0, value=0.0, step=0.1)
    test2 = st.number_input("Test 2 score", min_value=-2.0, max_value=2.0, value=0.0, step=0.1)
    w = w_microchips
    b = b_microchips
    X_input = np.array([test1, test2])

# Predict button
if st.button("Predict", type="primary"):
    # Prepare input features
    if dataset == "Admission (exam scores)":
        z = np.dot(X_input, w) + b
    else:
        # For microchip, we need to map the two features to polynomial features
        X_mapped = map_feature(X_input[0], X_input[1])  # returns a 1D array of length 27
        z = np.dot(X_mapped, w) + b

    # Compute probability using sigmoid
    prob_array = sig(z)
    # Convert to scalar if needed (in case it's a numpy array)
    prob = prob_array.item() if isinstance(prob_array, np.ndarray) else prob_array
    pred = 1 if prob >= 0.5 else 0

    # Display result
    if dataset == "Admission (exam scores)":
        result_text = "Admitted" if pred == 1 else "Not Admitted"
        st.success(f"**Prediction:** {result_text}")
        st.info(f"**Admission probability:** {prob:.4f}")
    else:
        result_text = "Accepted" if pred == 1 else "Rejected"
        st.success(f"**Prediction:** {result_text}")
        st.info(f"**Acceptance probability:** {prob:.4f}")

# Optional: Show model accuracy from training (approximate)
st.sidebar.markdown("---")
st.sidebar.markdown("### Model info")
if dataset == "Admission (exam scores)":
    st.sidebar.info("Admission model trained on 100 examples\nAccuracy ~ 92%")
else:
    st.sidebar.info("Microchip model trained on 118 examples with regularization\nAccuracy ~ 82%")

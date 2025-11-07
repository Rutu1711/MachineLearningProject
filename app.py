import streamlit as st
import pandas as pd
import pickle as pk

# --- Load model and scaler ---
model = pk.load(open('model.pkl', 'rb'))
scaler = pk.load(open('scaler.pkl', 'rb'))

# --- Page Configuration ---
st.set_page_config(
    page_title="Loan Prediction App",
    page_icon="💰",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- Header Section ---
st.title("💰 Loan Approval Prediction App")
st.markdown(
    """
    Welcome to the **Loan Prediction System**!  
    Fill in the details below and click **Predict** to see if your loan will be approved.
    """
)

st.divider()

# --- Input Section ---
col1, col2 = st.columns(2)

with col1:
    no_of_dep = st.slider("👨‍👩‍👧 Number of Dependents", 0, 5, 0)
    grad = st.selectbox("🎓 Education", ["Select", "Graduated", "Not Graduated"])
    self_employed = st.selectbox("💼 Self-Employment Status", ["Select", "Yes", "No"])
    cibil_score = st.slider("📊 CIBIL Score", 300, 900, 700)

with col2:
    annual_income = st.number_input("💵 Annual Income (₹)", 0, 10000000, 500000, step=10000)
    loan_amount = st.number_input("🏦 Loan Amount (₹)", 0, 10000000, 100000, step=10000)
    loan_duration = st.slider("⏳ Loan Duration (Years)", 0, 20, 5)
    assets = st.number_input("💰 Total Assets (₹)", 0, 10000000, 200000, step=10000)

st.divider()

# --- Encode Inputs ---
if grad == "Graduated":
    grad_s = 0
elif grad == "Not Graduated":
    grad_s = 1
else:
    grad_s = None

if self_employed == "Yes":
    emp_s = 1
elif self_employed == "No":
    emp_s = 0
else:
    emp_s = None

# --- Validation ---
if st.button("🔮 Predict Loan Approval"):
    if grad_s is None or emp_s is None:
        st.warning("⚠️ Please select valid options for **Education** and **Self-Employment Status**.")
    else:
        # Prepare data
        predict_data = pd.DataFrame([[
            no_of_dep, grad_s, emp_s, annual_income, loan_amount,
            loan_duration, cibil_score, assets
        ]], columns=[
            'no_of_dependents', 'education', 'self_employed', 'income_annum',
            'loan_amount', 'loan_term', 'cibil_score', 'Assets'
        ])

        # Scale and predict
        scaled_data = scaler.transform(predict_data)
        prediction = model.predict(scaled_data)

        # --- Result Section ---
        st.divider()
        if prediction[0] == 1:
            st.success("✅ **Congratulations! Your loan is likely to be approved.**")
        else:
            st.error("❌ **Sorry, your loan application may be rejected.**")

# --- Footer ---
st.markdown(
    """
    ---
    💡 *Tip:* Try adjusting your income, assets, or CIBIL score to improve approval chances.  
    """
)

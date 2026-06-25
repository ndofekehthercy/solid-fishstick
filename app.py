import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set Page Configuration
st.set_page_config(page_title="Telecom Retention System", layout="wide")

# --- 1. LOAD MODELS & PREPROCESSOR ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('calibrated_xgb_model.pkl')
        preprocessor = joblib.load('data_preprocessor.pkl')
        return model, preprocessor
    except FileNotFoundError:
        st.error("Model files not found. Please run models.py first.")
        st.stop()

model, preprocessor = load_assets()

# --- 2. SIDEBAR: FINANCIAL PARAMETERS (The Prescriptive Layer) ---
st.sidebar.header("Economic Parameters (FCFA)")
st.sidebar.markdown("Adjust these values based on current telecommunications economics to calculate the Expected Monetary Value (EMV).")

clv = st.sidebar.number_input("Customer Lifetime Value (CLV in FCFA)", min_value=10000, value=150000, step=10000)
cost_offer = st.sidebar.number_input("Cost of Retention Offer (e.g., Data Bonus)", min_value=1000, value=5000, step=1000)
success_rate = st.sidebar.slider("Estimated Offer Acceptance Rate (%)", min_value=1, max_value=100, value=60) / 100

# --- 3. MAIN DASHBOARD: CUSTOMER INPUT ---
st.title("Prescriptive Retention Dashboard")
st.markdown("Enter subscriber details below to calculate churn risk and generate profit-optimized retention recommendations for the local market.")

# Display Dictionaries for UI Translation
contract_ui = {"Month-to-month": "Prepaid (Pay-As-You-Go)", "One year": "Postpaid (1 Year)", "Two year": "Corporate Postpaid (2 Years)"}
basic_ui = {"Yes": "Active", "No": "Inactive", "No internet service": "No Data Bundle"}
phone_ui = {"Yes": "Active", "No": "Inactive", "No phone service": "Data-Only SIM"}

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Account Basics")
    tenure = st.number_input("Network Tenure (Months on Network)", min_value=0, max_value=100, value=14)
    monthly_charges = st.number_input("Average Monthly Spend (Translated to USD scale for AI)", min_value=10.0, max_value=200.0, value=75.0)
    contract = st.selectbox("Subscription Type", options=list(contract_ui.keys()), format_func=lambda x: contract_ui[x])

with col2:
    st.subheader("Value-Added Services")
    tech_support = st.selectbox("Premium Tech Support", options=list(basic_ui.keys()), format_func=lambda x: basic_ui[x])
    online_security = st.selectbox("Cyber Security Add-on", options=list(basic_ui.keys()), format_func=lambda x: basic_ui[x])
    device_protection = st.selectbox("Phone/Device Insurance", options=list(basic_ui.keys()), format_func=lambda x: basic_ui[x])

with col3:
    st.subheader("Media & Data Services")
    multiple_lines = st.selectbox("Multiple SIMs / Lines", options=list(phone_ui.keys()), format_func=lambda x: phone_ui[x])
    streaming_tv = st.selectbox("Mobile TV / Canal+ Bundle", options=list(basic_ui.keys()), format_func=lambda x: basic_ui[x])
    streaming_movies = st.selectbox("VOD / Streaming Bundle", options=list(basic_ui.keys()), format_func=lambda x: basic_ui[x])
    online_backup = st.selectbox("Cloud Backup (MoMo Drive)", options=list(basic_ui.keys()), format_func=lambda x: basic_ui[x])

# --- 4. DATA ENGINEERING FOR INFERENCE ---
def prepare_input():
    # Base dictionary mapping to original IBM dataset column names
    data = {
        'tenure': tenure, 
        'MonthlyCharges': monthly_charges, 
        'TotalCharges': tenure * monthly_charges, 
        'Contract': contract,
        'TechSupport': tech_support, 
        'OnlineSecurity': online_security, 
        'DeviceProtection': device_protection, 
        'MultipleLines': multiple_lines,
        'StreamingTV': streaming_tv, 
        'StreamingMovies': streaming_movies, 
        'OnlineBackup': online_backup,
        
        # Filling dummy values for backend preprocessor compatibility
        'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No',
        'PhoneService': 'Yes' if multiple_lines != 'No phone service' else 'No',
        'InternetService': 'Fiber optic' if tech_support != 'No internet service' else 'No',
        'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check'
    }
    df_input = pd.DataFrame([data])
    
    # Feature Engineering logic matches training script
    bins = [0, 12, 24, 48, 60, np.inf]
    labels = ['New', 'Developing', 'Established', 'Loyal', 'Long-Term']
    t_val = df_input['tenure'].iloc[0]
    if t_val == 0: t_val = 1 
    df_input['TenureGroup'] = pd.cut([t_val], bins=bins, labels=labels, right=True)[0]
    
    services = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
    service_count = sum(1 for s in services if df_input[s].iloc[0] == 'Yes')
    df_input['ChargePerService'] = df_input['MonthlyCharges'] / (service_count + 1)
    df_input['ContractTenureGroup'] = df_input['Contract'].astype(str) + "_" + df_input['TenureGroup'].astype(str)
    
    return df_input

# --- 5. PREDICTION & PRESCRIPTIVE MATH ---
if st.button("Analyze Subscriber & Generate Prescription", type="primary"):
    df_single = prepare_input()
    
    # Transform and Predict
    X_processed = preprocessor.transform(df_single)
    churn_prob = model.predict_proba(X_processed)[0][1]
    
    st.markdown("---")
    
    # EMV Calculation in FCFA
    expected_savings = (churn_prob * success_rate * clv)
    emv = expected_savings - cost_offer
    
    # Display Results
    res_col1, res_col2, res_col3 = st.columns(3)
    res_col1.metric("Calibrated Churn Risk", f"{churn_prob*100:.1f}%")
    res_col2.metric("Expected Savings (Gross)", f"{expected_savings:,.0f} FCFA")
    res_col3.metric("Net EMV (Intervention Profit)", f"{emv:,.0f} FCFA", delta=f"{emv:,.0f} FCFA")
    
    # Prescriptive Logic Rule
    st.subheader("System Prescription:")
    if emv > 0:
        st.success(f"✅ **INTERVENE.** The expected financial return of retaining this subscriber justifies the {cost_offer:,.0f} FCFA cost of the retention bonus (e.g., free data or MoMo top-up).")
        
        # Localized Algorithmic Recourse
        st.info("💡 **Algorithmic Recourse (Targeted Actions):**")
        if contract == "Month-to-month":
            st.write("- Transitioning this subscriber from **Prepaid** to a **Postpaid (1 Year)** package will significantly stabilize their risk profile.")
        if tech_support == "No":
            st.write("- Bundling **Premium Tech Support** with their next recharge targets a major historical driver of network abandonment.")
    else:
        st.error(f"⛔ **DO NOT INTERVENE.** The cost of the retention bonus ({cost_offer:,.0f} FCFA) exceeds the mathematically expected value of saving this subscriber.")
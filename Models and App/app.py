import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# BLACK AND WHITE PREMIUM CSS
# ============================================
st.markdown("""
<style>
    /* BLACK AND WHITE THEME */
    .stApp {
        background: #000000;
        color: #ffffff;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Sidebar */
    .stSidebar {
        background: #111111;
        border-right: 1px solid #333333;
        padding: 1rem;
    }
    
    .stSidebar .stNumberInput > label {
        color: #ffffff;
    }
    
    .stSidebar .stRadio > div {
        color: #ffffff;
    }
    
    /* Title */
    .title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
        text-align: center;
        padding: 0.5rem 0;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid #333333;
    }
    
    /* Cards */
    .result-card {
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: 700;
        margin: 0.5rem 0;
        border: 1px solid #333333;
    }
    
    .diabetes {
        background: #1a0000;
        color: #ff4444;
        border: 1px solid #ff4444;
    }
    
    .no-diabetes {
        background: #001a00;
        color: #44ff44;
        border: 1px solid #44ff44;
    }
    
    /* Buttons */
    .stButton > button {
        background: #ffffff;
        color: #000000;
        border-radius: 6px;
        border: none;
        padding: 0.4rem 1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: #cccccc;
        transform: translateY(-1px);
    }
    
    /* Input fields */
    .stNumberInput > div > div > input {
        background: #222222;
        color: #ffffff;
        border: 1px solid #333333;
        border-radius: 4px;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff;
    }
    
    /* Metrics */
    .stMetric {
        background: #111111;
        padding: 0.5rem;
        border-radius: 8px;
        border: 1px solid #333333;
    }
    
    /* Plot background */
    .stPlot {
        background: #111111;
        border-radius: 8px;
        border: 1px solid #333333;
    }
    
    /* Compact layout */
    .block-container {
        padding-top: 0.5rem;
        padding-bottom: 0.5rem;
        max-width: 1200px;
    }
    
    /* Make sidebar inputs smaller */
    .stNumberInput {
        margin-bottom: 0.2rem;
    }
    
    .stNumberInput > label {
        font-size: 0.8rem;
        margin-bottom: 0.1rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# YOUR ORIGINAL CODE
# ============================================

@st.cache_resource
def load_models():
    models = {}
    model_names = ['Logistic_Regression', 'Decision_Tree', 'SVM', 'Neural_Network']
    for name in model_names:
        models[name] = joblib.load(f'{name}.pkl')
    scaler = joblib.load('scaler.pkl')
    return models, scaler

models, scaler = load_models()

def predict_with_best_model(patient_data):
    patient_scaled = scaler.transform([patient_data])
    best_confidence = -1
    best_prediction = None
    best_model_name = None
    for name, model in models.items():
        prediction = model.predict(patient_scaled)[0]
        if hasattr(model, 'predict_proba'):
            confidence = model.predict_proba(patient_scaled)[0][prediction]
        else:
            confidence = 0.5
        if confidence > best_confidence:
            best_confidence = confidence
            best_prediction = prediction
            best_model_name = name
    return best_prediction, best_model_name, best_confidence

def predict_with_selected_model(patient_data, model_name):
    patient_scaled = scaler.transform([patient_data])
    model = models[model_name]
    prediction = model.predict(patient_scaled)[0]
    if hasattr(model, 'predict_proba'):
        confidence = model.predict_proba(patient_scaled)[0][prediction]
    else:
        confidence = 0.5
    return prediction, model_name, confidence

st.markdown('<div class="title">🩺 Diabetes Prediction App</div>', unsafe_allow_html=True)

st.sidebar.header("⚙️ Model Selection")
mode = st.sidebar.radio(
    "Choose Prediction Model:",
    ["Auto", "Manual"]
)

if mode == "Manual":
    selected_model = st.sidebar.selectbox(
        "Select a model:",
        list(models.keys())
    )

st.sidebar.header("📋 Patient Data")
with st.sidebar:
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Preg", 0, 20, 0)
        glucose = st.number_input("Glucose", 0, 200, 100)
        blood_pressure = st.number_input("BP", 0, 150, 70)
        skin_thickness = st.number_input("Skin", 0, 100, 20)
    with col2:
        insulin = st.number_input("Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 0.0, 60.0, 25.0)
        dpf = st.number_input("DPF", 0.0, 2.5, 0.5)
        age = st.number_input("Age", 0, 120, 30)

    predict_button = st.button("🔍 Predict")

# ============================================
# FIX: Store results in session state
# ============================================
if 'prediction' not in st.session_state:
    st.session_state.prediction = None
    st.session_state.model_used = None
    st.session_state.confidence = None
    st.session_state.patient_data = None
    st.session_state.importance = None
    st.session_state.importance_df = None

if predict_button:
    patient_data = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]
    
    if mode == "Auto":
        prediction, model_used, confidence = predict_with_best_model(patient_data)
    else:
        prediction, model_used, confidence = predict_with_selected_model(patient_data, selected_model)
    
    # Store in session state
    st.session_state.prediction = prediction
    st.session_state.model_used = model_used
    st.session_state.confidence = confidence
    st.session_state.patient_data = patient_data
    
    # Get feature importance
    dt_model = models['Decision_Tree']
    feature_names = ['Preg', 'Glucose', 'BP', 'Skin', 'Insulin', 'BMI', 'DPF', 'Age']
    importance = dt_model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False)
    
    st.session_state.importance = importance
    st.session_state.importance_df = importance_df

# ============================================
# DISPLAY RESULTS (always visible if stored)
# ============================================
if st.session_state.prediction is not None:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Result")
        if st.session_state.prediction == 1:
            st.markdown(f'<div class="result-card diabetes">⚠️ DIABETES DETECTED</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-card no-diabetes">✅ NO DIABETES</div>', unsafe_allow_html=True)
        
        st.write(f"**Model:** {st.session_state.model_used}  |  **Confidence:** {st.session_state.confidence:.2%}")
        
        st.subheader("🔍 Risk Factors")
        for i, row in st.session_state.importance_df.head(3).iterrows():
            st.write(f"- **{row['Feature']}**: {row['Importance']:.2%}")
        
        fig, ax = plt.subplots(figsize=(5, 2.5))
        fig.patch.set_facecolor('#111111')
        ax.set_facecolor('#111111')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        sns.barplot(x='Importance', y='Feature', data=st.session_state.importance_df.head(5), ax=ax)
        ax.set_title('Feature Importance')
        st.pyplot(fig)
    
    with col2:
        st.subheader("📄 Report")
        if st.button("📥 Download CSV"):
            report_data = {
                'Feature': ['Preg', 'Glucose', 'BP', 'Skin', 'Insulin', 'BMI', 'DPF', 'Age'],
                'Value': st.session_state.patient_data,
                'Risk Importance': st.session_state.importance
            }
            report_df = pd.DataFrame(report_data)
            report_df.loc[len(report_df)] = ['Prediction', 'DIABETES' if st.session_state.prediction == 1 else 'NO DIABETES', '']
            report_df.loc[len(report_df)] = ['Confidence', f'{st.session_state.confidence:.2%}', '']
            report_df.loc[len(report_df)] = ['Model Used', st.session_state.model_used, '']
            csv = report_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="diabetes_report.csv",
                mime="text/csv"
            )
        
        st.subheader("💡 Recommendations")
        if st.session_state.prediction == 1:
            st.warning("Consult doctor. Monitor glucose. Healthy diet. Exercise.")
        else:
            st.success("Keep it up. Regular check-ups.")
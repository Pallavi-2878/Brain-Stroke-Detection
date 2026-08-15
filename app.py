import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sqlite3
import joblib
import os
import datetime
import time

# Page configuration
st.set_page_config(
    page_title="StrokeGuard - Stroke Risk Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Detect current theme to dynamically inject variables
theme_type = "dark"
try:
    if st.context.theme and st.context.theme.type == "light":
        theme_type = "light"
except Exception:
    pass

if theme_type == "light":
    sidebar_bg = "linear-gradient(180deg, #F8FAFC 0%, #E2E8F0 100%)"
    sidebar_border = "1px solid rgba(0, 114, 255, 0.15)"
    sidebar_text = "#0f2537"
    card_bg = "linear-gradient(135deg, #ffffff 0%, #f4f7fc 100%)"
    card_border = "1px solid rgba(0, 114, 255, 0.15)"
    card_shadow = "0 10px 30px rgba(0, 114, 255, 0.05)"
    card_title = "#0072ff"
    card_val = "#0f2537"
else:
    sidebar_bg = "linear-gradient(180deg, #0e1e38 0%, #050b18 100%)"
    sidebar_border = "1px solid rgba(0, 242, 254, 0.15)"
    sidebar_text = "#e2e8f0"
    card_bg = "linear-gradient(135deg, rgba(14, 30, 56, 0.8) 0%, rgba(5, 11, 24, 0.9) 100%)"
    card_border = "1px solid rgba(0, 242, 254, 0.2)"
    card_shadow = "0 8px 32px 0 rgba(0, 114, 255, 0.08)"
    card_title = "#00f2fe"
    card_val = "#ffffff"

st.markdown(f"""
    <style>
        /* Professional Blue/Cyan/White Med-Tech Styling */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600&display=swap');
        
        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
            color: var(--text-color);
        }}
        h1, h2, h3, h4, h5, h6 {{
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            color: var(--text-color);
            letter-spacing: -0.01em;
        }}
        
        /* Main background and containers overrides */
        .main {{
            background-color: var(--background-color);
        }}
        
        /* Modern Sidebar */
        section[data-testid="stSidebar"] {{
            background: {sidebar_bg} !important;
            border-right: {sidebar_border} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p, 
        section[data-testid="stSidebar"] h1, 
        section[data-testid="stSidebar"] h2, 
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {{
            color: {sidebar_text} !important;
        }}
        
        /* Metric cards styling */
        .metric-card {{
            background: {card_bg};
            border: {card_border};
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: {card_shadow};
        }}
        
        .metric-card:hover {{
            transform: translateY(-4px);
            border-color: #00f2fe;
            box-shadow: 0 12px 30px rgba(0, 242, 254, 0.2);
        }}
        .metric-card h3 {{
            font-size: 12.5px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {card_title} !important;
            margin-bottom: 10px;
            font-weight: 700;
        }}
        .metric-card .value {{
            font-family: 'Outfit', sans-serif;
            font-size: 32px;
            font-weight: 800;
            color: {card_val};
        }}
        
        /* Advice block styling */
        .advice-block {{
            border-left: 5px solid #0072ff;
            padding: 16px 20px;
            background-color: rgba(0, 114, 255, 0.06);
            border-radius: 0 12px 12px 0;
            margin: 16px 0;
            color: var(--text-color);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03);
        }}
        .advice-block.high {{
            border-color: #ef4444;
            background-color: rgba(239, 68, 68, 0.06);
        }}
        .advice-block.medium {{
            border-color: #f39c12;
            background-color: rgba(243, 156, 18, 0.06);
        }}
        .advice-block.low {{
            border-color: #10b981;
            background-color: rgba(16, 185, 129, 0.06);
        }}
        
        /* Buttons styling */
        div.stButton > button {{
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            background: linear-gradient(135deg, #00f2fe 0%, #0072ff 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 12px 28px !important;
            box-shadow: 0 6px 20px rgba(0, 114, 255, 0.25) !important;
            transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            font-size: 13px !important;
        }}
        div.stButton > button:hover {{
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 25px rgba(0, 242, 254, 0.35) !important;
        }}
        div.stButton > button:active {{
            transform: translateY(0px) !important;
        }}
        
        /* Info alert disclaimer */
        .disclaimer-box {{
            font-size: 11px;
            color: var(--text-color);
            opacity: 0.85;
            background-color: rgba(0, 114, 255, 0.04);
            border: 1px solid rgba(0, 114, 255, 0.12);
            padding: 12px;
            border-radius: 10px;
            margin-top: 24px;
        }}
        
        /* Border Radius & Styling for inputs */
        input, select, textarea {{
            border-radius: 8px !important;
        }}
    </style>
""", unsafe_allow_html=True)

# File Paths
MODEL_PATH = os.path.join(os.path.dirname(__file__), "backend", "stroke_model.joblib")
DB_PATH = os.path.join(os.path.dirname(__file__), "stroke_history.db")
DATASET_URL = "https://raw.githubusercontent.com/georgemelrose/Patient-Level-Stroke-Prediction-Models/main/healthcare-dataset-stroke-data.csv"

# -------------------------------------------------------------
# Database helper functions (SQLite)
# -------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS stroke_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            gender TEXT,
            age REAL,
            hypertension INTEGER,
            heart_disease INTEGER,
            ever_married TEXT,
            work_type TEXT,
            Residence_type TEXT,
            avg_glucose_level REAL,
            bmi REAL,
            smoking_status TEXT,
            risk_probability REAL,
            risk_label TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_prediction(gender, age, hypertension, heart_disease, ever_married, work_type, 
                    Residence_type, avg_glucose_level, bmi, smoking_status, probability, label):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    cursor.execute("""
        INSERT INTO stroke_predictions (
            timestamp, gender, age, hypertension, heart_disease, ever_married, 
            work_type, Residence_type, avg_glucose_level, bmi, smoking_status, 
            risk_probability, risk_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (timestamp, gender, age, int(hypertension), int(heart_disease), ever_married,
          work_type, Residence_type, float(avg_glucose_level), float(bmi), smoking_status,
          float(probability), label))
    conn.commit()
    conn.close()

def get_predictions_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT timestamp, age, gender, risk_label, risk_probability FROM stroke_predictions ORDER BY id DESC", conn)
    conn.close()
    return df

def clear_predictions_history():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM stroke_predictions")
    conn.commit()
    conn.close()

# -------------------------------------------------------------
# Data Loader
# -------------------------------------------------------------
@st.cache_data
def load_real_dataset():
    local_path = os.path.join(os.path.dirname(__file__), "backend", "healthcare-dataset-stroke-data.csv")
    try:
        df = pd.read_csv(local_path)
        if 'id' in df.columns:
            df = df.drop('id', axis=1)
        df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
        df['bmi'] = df['bmi'].fillna(df['bmi'].median())
        return df
    except Exception as e:
        st.error(f"Failed to load local dataset: {e}")
        return pd.DataFrame()

# -------------------------------------------------------------
# ML Model Predictor
# -------------------------------------------------------------
def predict_stroke(features):
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at {MODEL_PATH}. Please run backend/train_model.py first.")
        return None, None

    try:
        artifacts = joblib.load(MODEL_PATH)
        model = artifacts['model']
        scaler = artifacts['scaler']
        encoders = artifacts['encoders']
        categorical_cols = artifacts['categorical_cols']
        numerical_cols = artifacts['numerical_cols']
        feature_names = artifacts['feature_names']
        
        df = pd.DataFrame([features])
        
        # Encoding
        for col in categorical_cols:
            le = encoders[col]
            val = df[col].iloc[0]
            if val not in le.classes_:
                df[col] = le.transform([le.classes_[0]])
            else:
                df[col] = le.transform(df[col])
                
        # Scaling
        df[numerical_cols] = scaler.transform(df[numerical_cols])
        df = df[feature_names]
        
        # Predict Proba
        probs = model.predict_proba(df)[0]
        stroke_prob = float(probs[1])
        
        # Maps raw probabilities smoothly to 0-100% to prevent early capping at 98%
        raw_pts = [0.0, 0.0487, 0.15, 0.25, 0.50, 1.0]
        scaled_pts = [0.0, 20.0, 50.0, 70.0, 88.0, 99.0]
        risk_percent = float(np.interp(stroke_prob, raw_pts, scaled_pts))
        
        if risk_percent < 25:
            risk_label = "Low Risk"
        elif risk_percent < 70:
            risk_label = "Moderate Risk"
        else:
            risk_label = "High Risk"
            
        return risk_percent, risk_label, stroke_prob
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return None, None

init_db()

# -------------------------------------------------------------
# NAVIGATION
# -------------------------------------------------------------
st.sidebar.title("🧠 StrokeGuard")
menu = st.sidebar.radio("Navigation Menu", ["🏠 Dashboard", "🧠 Stroke Risk Prediction", "📊 Data Analysis", "📋 Prediction History"])

df_dataset = load_real_dataset()

# 1. Tab: Dashboard
if menu == "🏠 Dashboard":
    st.title("Brain Stroke Detection System")
    st.markdown("<p style='font-size: 16px; color:#8a99ad;'>An application that analyzes health-related data and predicts the possibility of stroke using a machine learning model.</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.subheader("Your Assessment Statistics")
    
    # Query database records
    df_history = get_predictions_history()
    
    if not df_history.empty:
        total_tests = len(df_history)
        high_risk_cases = len(df_history[df_history['risk_label'] == 'High Risk'])
        avg_risk_probability = df_history['risk_probability'].mean()
        latest_test = df_history['timestamp'].iloc[0]
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><h3>Total Predictions</h3><div class="value">{total_tests}</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><h3>High Risk Detected</h3><div class="value">{high_risk_cases}</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><h3>Avg. Risk Prob.</h3><div class="value">{avg_risk_probability:.1f}%</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><h3>Latest Assessment</h3><div class="value" style="font-size:16px; font-weight:600; margin-top:8px;">{latest_test}</div></div>', unsafe_allow_html=True)
            
        st.markdown("<div style='margin-top:30px;'></div>", unsafe_allow_html=True)
        
        # Simple distribution chart of user predictions
        st.subheader("Diagnostics Outcome Distribution")
        lbl_counts = df_history['risk_label'].value_counts().reset_index()
        fig_dist = px.pie(lbl_counts, values='count', names='risk_label',
                          color='risk_label',
                          color_discrete_map={'Low Risk': '#10b981', 'Moderate Risk': '#f39c12', 'High Risk': '#ef4444'},
                          hole=0.3)
        fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        # Show zero states when no data is available
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown('<div class="metric-card"><h3>Total Predictions</h3><div class="value">0</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="metric-card"><h3>High Risk Detected</h3><div class="value">0</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="metric-card"><h3>Avg. Risk Prob.</h3><div class="value">0.0%</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown('<div class="metric-card"><h3>Latest Assessment</h3><div class="value" style="font-size:14px; font-weight:500; margin-top:8px; color:#8a99ad;">No data available</div></div>', unsafe_allow_html=True)
            
        st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)
        st.info("No predictions yet. Head over to the 'Stroke Risk Prediction' tab to perform your first assessment.")

    st.markdown("---")
    st.subheader("Implementation Details")
    st.markdown("""
    This project is a student-developed machine learning application showcasing clean data science workflows:
    * **Data Preprocessing**: Standardized continuous variables, filled missing body mass indices, and mapped categoricals using LabelEncoders.
    * **Machine Learning Model**: Random Forest Classifier trained on clinical features to output stroke risk probabilities.
    * **Database Layer**: Every computed prediction outcome is recorded and persisted locally in a structured **SQLite** database.
    * **Application Interface**: Streamlit-based web dashboard designed with theme-responsive aesthetics.
    """)

# 2. Tab: Stroke Risk Prediction
elif menu == "🧠 Stroke Risk Prediction":
    st.title("Patient Stroke Prediction Form")
    st.write("Fill in the fields below to evaluate clinical parameters using our Scikit-Learn Random Forest Classifier.")
    
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.subheader("Patient Clinical Data")
        with st.form("prediction_form"):
            form_gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            form_age = st.slider("Age (Years)", 1.0, 100.0, 45.0)
            
            form_bp = st.radio("Has Hypertension (High Blood Pressure)?", ["No", "Yes"])
            hypertension = 1 if form_bp == "Yes" else 0
            
            form_heart = st.radio("Has history of Heart Disease?", ["No", "Yes"])
            heart_disease = 1 if form_heart == "Yes" else 0
            
            form_married = st.selectbox("Ever Married?", ["Yes", "No"])
            form_work = st.selectbox("Work Category", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
            form_residence = st.selectbox("Residence Type", ["Urban", "Rural"])
            
            form_glucose = st.number_input("Average Glucose Level (mg/dL)", min_value=50.0, max_value=300.0, value=105.0)
            form_bmi = st.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=25.0)
            
            form_smoke = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])
            
            submit_prediction = st.form_submit_button("Predict Stroke Risk")

    with col2:
        st.subheader("Assessment Result")
        
        if submit_prediction:
            features = {
                'gender': form_gender,
                'age': form_age,
                'hypertension': hypertension,
                'heart_disease': heart_disease,
                'ever_married': form_married,
                'work_type': form_work,
                'Residence_type': form_residence,
                'avg_glucose_level': form_glucose,
                'bmi': form_bmi,
                'smoking_status': form_smoke
            }
            
            # Interactive Loading sweep
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i in range(100):
                status_text.text(f"Preprocessing data... {i+1}%")
                progress_bar.progress(i + 1)
                time.sleep(0.01)
                
            status_text.text("Running model prediction...")
            risk_pct, risk_lbl, stroke_pr = predict_stroke(features)
            status_text.empty()
            progress_bar.empty()
            
            if risk_pct is not None:
                # Save to history ONLY after successful prediction
                save_prediction(form_gender, form_age, hypertension, heart_disease, form_married, form_work,
                                form_residence, form_glucose, form_bmi, form_smoke, risk_pct, risk_lbl)
                
                # Render risk progress meter
                color_class = "low"
                if risk_lbl == "High Risk":
                    color_class = "high"
                    meter_color = "#ef4444"
                elif risk_lbl == "Moderate Risk":
                    color_class = "medium"
                    meter_color = "#f39c12"
                else:
                    meter_color = "#10b981"
                    
                # Calculate relative risk multiplier (baseline average is 4.87%)
                risk_multiplier = (stroke_pr * 100) / 4.87
                # Progress bar maps directly to scaled 0-100% index
                visual_progress = risk_pct
                
                st.markdown(f"""
                    <div style="background-color:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:24px; text-align:center;">
                        <h4 style="color:#8a99ad; margin-bottom:6px;">Predicted Risk Probability</h4>
                        <div style="font-size:42px; font-weight:800; font-family:'Outfit',sans-serif; color:{meter_color}; margin-bottom:4px;">
                            {risk_pct:.1f}%
                        </div>
                        <div style="font-size:13px; font-weight:600; color:#8a99ad; margin-bottom:12px;">
                            ({risk_multiplier:.1f}x Higher than Average Risk)
                        </div>
                        <div style="display:inline-block; font-size:12px; font-weight:700; padding:4px 12px; border-radius:16px; background-color:{meter_color}22; color:{meter_color}; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:20px;">
                            {risk_lbl}
                        </div>
                        <div style="width:100%; height:8px; background-color:rgba(255,255,255,0.08); border-radius:4px; overflow:hidden; margin-bottom:10px;">
                            <div style="width:{visual_progress}%; height:100%; background-color:{meter_color}; border-radius:4px;"></div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Custom formatted advice box
                st.markdown(f'<div class="advice-block {color_class}">', unsafe_allow_html=True)
                st.markdown("##### Clinical Advice & Next Steps")
                if risk_lbl == "High Risk":
                    st.write("Stroke risk is highly elevated. Immediate consultation with a general practitioner or neurologist is strongly advised. Focus on strict cardiovascular and blood sugar control.")
                elif risk_lbl == "Moderate Risk":
                    st.write("Moderate risk levels registered. Regular blood pressure checkups, sugar monitoring, and dietary adjustments (lowering sodium and sugar) are recommended.")
                else:
                    st.write("Your stroke risk probability is low. Maintain regular exercise, a balanced diet, and undergo standard annual clinical checkups.")
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Disclaimer notice
                st.markdown("""
                    <div class="disclaimer-box">
                        <strong>Disclaimer:</strong> This is a statistical estimation helper model built as a student project. It does not replace professional medical diagnosis or clinical care advice.
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.error("Error generating prediction outcome.")
        else:
            st.info("Input patient parameters on the left and click **Predict Stroke Risk** to get the actual ML prediction.")

# 3. Tab: Data Analysis
elif menu == "📊 Data Analysis":
    st.title("Clinical Data Analysis")
    st.write("Exploratory charts showing statistical correlations from the real clinical dataset.")
    
    if not df_dataset.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("1. Stroke Rate by Age Groups")
            df_dataset['age_group'] = pd.cut(df_dataset['age'], bins=[0, 39, 59, 69, 79, 110], 
                                             labels=['Under 40', '40-59', '60-69', '70-79', '80+'])
            age_stroke = df_dataset.groupby('age_group', observed=False)['stroke'].mean().reset_index()
            age_stroke['stroke'] = age_stroke['stroke'] * 100
            
            fig_age = px.bar(age_stroke, x='age_group', y='stroke', 
                             labels={'age_group': 'Age Group', 'stroke': 'Stroke Prevalence (%)'},
                             title="Prevalence Rate (%) across Age Brackets",
                             color_discrete_sequence=['#00f2fe'])
            fig_age.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_age, use_container_width=True)
            
        with col2:
            st.subheader("2. Hypertension vs Stroke Prevalence")
            hyper_stroke = df_dataset.groupby('hypertension')['stroke'].mean().reset_index()
            hyper_stroke['stroke'] = hyper_stroke['stroke'] * 100
            hyper_stroke['hypertension'] = hyper_stroke['hypertension'].map({0: 'No Hypertension', 1: 'Hypertensive'})
            
            fig_hyper = px.bar(hyper_stroke, x='hypertension', y='stroke',
                               labels={'hypertension': 'Hypertension Status', 'stroke': 'Stroke Prevalence (%)'},
                               title="Stroke Probability: Hypertensive vs Baseline",
                               color='hypertension',
                               color_discrete_map={'No Hypertension': '#10b981', 'Hypertensive': '#ef4444'})
            fig_hyper.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_hyper, use_container_width=True)
            
        st.markdown("---")
        st.subheader("3. Glucose Level vs BMI Scatter Plot")
        df_sample = df_dataset.sample(n=min(1200, len(df_dataset)), random_state=42)
        df_sample['stroke'] = df_sample['stroke'].map({0: 'Healthy', 1: 'Stroke Case'})
        
        fig_scatter = px.scatter(df_sample, x='avg_glucose_level', y='bmi', color='stroke',
                                 labels={'avg_glucose_level': 'Avg Glucose (mg/dL)', 'bmi': 'BMI', 'stroke': 'Outcome'},
                                 title="Glucose vs BMI Spread (Sample size: 1,200 records)",
                                 color_discrete_map={'Healthy': 'rgba(16,185,129,0.3)', 'Stroke Case': '#ef4444'})
        fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.warning("Data loading failed. Unable to render charts.")

# 4. Tab: Prediction History
elif menu == "📋 Prediction History":
    st.title("SQLite Prediction History Logs")
    st.write("Review past prediction transactions persisted inside the SQLite database.")
    
    df_history = get_predictions_history()
    
    if not df_history.empty:
        # Build custom styled HTML/CSS table with hover animations
        table_html = """<style>
.history-table tr {
    transition: background-color 0.2s ease;
}
.history-table tr:hover {
    background-color: rgba(0, 114, 255, 0.08) !important;
}
</style>
<div style="overflow-x: auto; border-radius: 12px; border: 1px solid rgba(128, 128, 128, 0.15); margin-bottom: 20px;">
<table class="history-table" style="width: 100%; border-collapse: collapse; text-align: left;">
<thead>
<tr style="border-bottom: 2px solid rgba(128, 128, 128, 0.15); background-color: rgba(0, 114, 255, 0.05);">
<th style="padding: 14px 16px; font-weight: 600; font-size: 12px; text-transform: uppercase; color: #8a99ad; letter-spacing:0.05em;">Timestamp</th>
<th style="padding: 14px 16px; font-weight: 600; font-size: 12px; text-transform: uppercase; color: #8a99ad; letter-spacing:0.05em;">Age</th>
<th style="padding: 14px 16px; font-weight: 600; font-size: 12px; text-transform: uppercase; color: #8a99ad; letter-spacing:0.05em;">Gender</th>
<th style="padding: 14px 16px; font-weight: 600; font-size: 12px; text-transform: uppercase; color: #8a99ad; letter-spacing:0.05em;">Risk Level</th>
<th style="padding: 14px 16px; font-weight: 600; font-size: 12px; text-transform: uppercase; color: #8a99ad; letter-spacing:0.05em;">Probability</th>
</tr>
</thead>
<tbody>"""
        for _, row in df_history.iterrows():
            lbl = row['risk_label']
            prob = row['risk_probability']
            age_val = row['age']
            gender_val = row['gender']
            tstamp = row['timestamp']
            
            if lbl == "High Risk":
                badge_style = "background-color: rgba(239, 68, 68, 0.15); color: #ef4444;"
            elif lbl == "Moderate Risk":
                badge_style = "background-color: rgba(243, 156, 18, 0.15); color: #f39c12;"
            else:
                badge_style = "background-color: rgba(16, 185, 129, 0.15); color: #10b981;"
                
            table_html += f"""<tr style="border-bottom: 1px solid rgba(128, 128, 128, 0.12);">
<td style="padding: 14px 16px; font-size: 14px; font-weight: 500;">{tstamp}</td>
<td style="padding: 14px 16px; font-size: 14px;">{age_val:.1f} yrs</td>
<td style="padding: 14px 16px; font-size: 14px; font-weight: 500;">{gender_val}</td>
<td style="padding: 14px 16px; font-size: 14px;">
<span style="display: inline-block; font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 12px; text-transform: uppercase; letter-spacing:0.03em; {badge_style}">{lbl}</span>
</td>
<td style="padding: 14px 16px; font-size: 14px; font-weight: 600;">{prob:.1f}%</td>
</tr>"""
        table_html += "</tbody></table></div>"
        st.markdown(table_html, unsafe_allow_html=True)
        
        if st.button("Wipe DB Logs"):
            clear_predictions_history()
            st.success("History logs cleared successfully.")
            st.rerun()
    else:
        st.info("No prediction histories found in SQLite. Run a patient checkup to compile records.")

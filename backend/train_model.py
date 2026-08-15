import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Set random seed for reproducibility
np.random.seed(42)

def train_pipeline():
    url = "https://raw.githubusercontent.com/georgemelrose/Patient-Level-Stroke-Prediction-Models/main/healthcare-dataset-stroke-data.csv"
    try:
        print(f"Downloading real Kaggle stroke dataset from {url}...")
        df = pd.read_csv(url)
        # Drop ID
        if 'id' in df.columns:
            df = df.drop('id', axis=1)
        # Clean missing values in BMI (Kaggle dataset has some NAs in BMI)
        df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
        df['bmi'] = df['bmi'].fillna(df['bmi'].median())
        # Rename residence_type to Residence_type for compatibility
        if 'residence_type' in df.columns:
            df = df.rename(columns={'residence_type': 'Residence_type'})
        print(f"Loaded real clinical dataset with {len(df)} patient records.")
        print(f"Stroke cases: {df['stroke'].sum()} / {len(df)} ({df['stroke'].mean()*100:.2f}%)")
    except Exception as e:
        raise RuntimeError(f"Could not load real clinical dataset for model training: {e}")
    
    # Preprocessing
    # Continuous and categorical features lists
    categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
    numerical_cols = ['age', 'avg_glucose_level', 'bmi']
    
    # Map categoricals using simple label encoding
    encoders = {}
    df_encoded = df.copy()
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        encoders[col] = le
        # Print class mapping
        print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
    X = df_encoded.drop('stroke', axis=1)
    y = df_encoded['stroke']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    
    X_test_scaled = X_test.copy()
    X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    print("Training Random Forest Classifier (balanced)...")
    # RF Model with high estimators and balanced class weights to deal with skewness
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)
    print(f"Train Accuracy: {train_acc*100:.2f}% | Test Accuracy: {test_acc*100:.2f}%")
    
    # Feature importances
    importances = model.feature_importances_
    features = X.columns
    imp_df = pd.DataFrame({'feature': features, 'importance': importances}).sort_values('importance', ascending=False)
    print("\nFeature Importances:")
    print(imp_df.to_string(index=False))
    
    # Save components
    os.makedirs('backend', exist_ok=True)
    
    # Calculate real analytics data for the GET /analytics endpoint
    age_groups = {
        '18-39 yrs': df[(df['age'] >= 18) & (df['age'] < 40)],
        '40-59 yrs': df[(df['age'] >= 40) & (df['age'] < 60)],
        '60-69 yrs': df[(df['age'] >= 60) & (df['age'] < 70)],
        '70-79 yrs': df[(df['age'] >= 70) & (df['age'] < 80)],
        '80+ yrs': df[df['age'] >= 80]
    }
    
    prevalence_data = []
    prevalence_labels = list(age_groups.keys())
    for label, group in age_groups.items():
        if len(group) > 0:
            rate = (group['stroke'].mean() * 1000)
            prevalence_data.append(round(rate, 1))
        else:
            prevalence_data.append(0.0)

    comorb_none = df[(df['hypertension'] == 0) & (df['heart_disease'] == 0)]['stroke'].mean() * 100
    comorb_heart = df[(df['hypertension'] == 0) & (df['heart_disease'] == 1)]['stroke'].mean() * 100
    comorb_hyper = df[(df['hypertension'] == 1) & (df['heart_disease'] == 0)]['stroke'].mean() * 100
    comorb_both = df[(df['hypertension'] == 1) & (df['heart_disease'] == 1)]['stroke'].mean() * 100

    analytics_data = {
        'total_patients': len(df),
        'stroke_cases': int(df['stroke'].sum()),
        'prevalence_labels': prevalence_labels,
        'prevalence_data': prevalence_data,
        'comorbidities_rates': [
            round(comorb_none, 2) if not pd.isna(comorb_none) else 0.0,
            round(comorb_heart, 2) if not pd.isna(comorb_heart) else 0.0,
            round(comorb_hyper, 2) if not pd.isna(comorb_hyper) else 0.0,
            round(comorb_both, 2) if not pd.isna(comorb_both) else 0.0
        ],
        'age_mean_stroke': float(df[df['stroke'] == 1]['age'].mean()) if not pd.isna(df[df['stroke'] == 1]['age'].mean()) else 0.0,
        'age_mean_healthy': float(df[df['stroke'] == 0]['age'].mean()) if not pd.isna(df[df['stroke'] == 0]['age'].mean()) else 0.0,
    }

    # Structure of saved artifacts
    artifacts = {
        'model': model,
        'scaler': scaler,
        'encoders': encoders,
        'feature_names': list(X.columns),
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols,
        'analytics_data': analytics_data
    }
    
    model_path = os.path.join('backend', 'stroke_model.joblib')
    joblib.dump(artifacts, model_path)
    print(f"\nModel artifacts successfully saved to {model_path}")

if __name__ == '__main__':
    train_pipeline()

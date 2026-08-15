# 🧠 StrokeGuard: Brain Stroke Detection & Risk Assessment System

A professional, modern, and interactive Web Application that assesses patient stroke probability using a machine learning classifier. Designed as a clean student portfolio project, the app features real-time diagnostics, dynamic stats, local SQLite history logging, and clinical data charts.

---

## 🚀 Key Features

* **🏠 Interactive Dashboard**: Tracks your actual assessment metrics (Total Predictions, High-Risk Detections, and Average Probability) dynamically from a local SQLite database, showing clean empty states when no predictions are recorded.
* **🧠 ML-Driven Predictions**: Evaluates patient clinical inputs (age, hypertension, heart disease, glucose levels, BMI, smoking status) against a trained **Random Forest Classifier** and displays the statistical risk probability.
* **📊 Clinical Data Analysis**: Renders exploratory charts (Age prevalence rates, Hypertension correlations, Glucose vs. BMI spreads) using Pandas and Plotly, calculated from the real Kaggle Brain Stroke dataset.
* **📋 Prediction History**: Persists every successful assessment in a structured local **SQLite** database log, presented in a custom-designed table with risk badges and row hover effects.
* **🌓 Theme Responsive**: Fully styled with a premium blue/cyan med-tech aesthetic that adapts automatically to Streamlit's Dark and Light themes.

---

## 📁 Repository Structure

```
├── backend/
│   ├── train_model.py                       # ML pipeline (data cleaning, balancing, and model training)
│   ├── stroke_model.joblib                  # Trained Random Forest model artifacts (generated)
│   └── healthcare-dataset-stroke-data.csv   # Raw Kaggle Brain Stroke Dataset
├── app.py                                   # Streamlit multi-tab user interface & SQLite connectors
├── requirements.txt                         # Python project dependencies list
└── README.md                                # Project documentation
```

---

## 🛠️ Setup & Running Locally

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Install Dependencies
Ensure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 3. (Optional) Train the ML Model
To retrain the Random Forest model on the Kaggle dataset:
```bash
python backend/train_model.py
```
*(This will generate/update the `backend/stroke_model.joblib` file with the scaled artifacts).*

### 4. Run the Web Application
Launch the Streamlit server locally:
```bash
streamlit run app.py
```
The app will open automatically in your browser at **`http://localhost:8501`**.

---

## 🧠 Machine Learning Details

* **Algorithm**: Random Forest Classifier
* **Dataset**: Kaggle Brain Stroke Dataset (5,110 patient records)
* **Preprocessing**: Continuous variables standardized with `StandardScaler`, missing values imputed with median figures, and categorical columns mapped using `LabelEncoder`.
* **Calibrated Decision Bounds**: Decision boundaries are optimized for highly imbalanced populations (baseline average stroke rate of 4.87%):
  * **Low Risk**: $< 25\%$ (Display percentage)
  * **Moderate Risk**: $25\% \le \text{Risk} < 70\%$
  * **High Risk**: $\ge 70\%$

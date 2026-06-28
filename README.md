# ExoScope
### Explainable Machine Learning for Exoplanet Detection

ExoScope is an end-to-end machine learning project that classifies **Kepler Objects of Interest (KOIs)** as either **Confirmed Exoplanets** or **False Positives** using ensemble learning methods.

Rather than focusing only on model accuracy, this project explores the complete machine learning workflow—from raw NASA Kepler data to feature engineering, model development, explainability, hyperparameter optimization, and deployment through an interactive Streamlit dashboard.

---

## Project Overview

Thousands of potential exoplanets have been detected by NASA's Kepler Space Telescope through transit photometry. Many of these candidates are genuine planets, while others are false positives caused by eclipsing binaries, stellar noise, or observational artifacts.

The objective of ExoScope is to build an interpretable machine learning system capable of distinguishing between these two classes using astrophysical measurements from the Kepler mission.

---

## Dataset

**Source**

NASA Kepler Objects of Interest Dataset

After preprocessing:

- 7,316 observations
- 77 engineered features
- Binary classification
  - Confirmed Planet
  - False Positive

---

# Machine Learning Pipeline

## 1. Data Cleaning

- Removed identifier columns
- Removed target leakage features
- Removed columns with 100% missing values
- Converted target labels into binary format
- Selected only Confirmed and False Positive classes

---

## 2. Feature Engineering

Created additional predictive features including:

- Log transformations
  - Planet radius
  - Orbital period
  - Transit depth
  - Stellar radius
  - Insolation flux

- Missing value indicator variables

- Numerical preprocessing pipeline

---

## 3. Missing Value Handling

Implemented a Scikit-Learn preprocessing pipeline consisting of:

- Median Imputation
- Pipeline-based preprocessing to eliminate data leakage

---

## 4. Models Implemented

Throughout the project, multiple tree-based models were trained and compared.

| Model | Test Accuracy |
|---------|--------------|
| Decision Tree | 90.98% |
| Gradient Boosting | 94.26% |
| Random Forest | 94.60% |
| Tuned XGBoost | **94.88%** |

---

## 5. Hyperparameter Optimization

Optimized XGBoost using:

- RandomizedSearchCV
- 5-Fold Cross Validation
- 30 parameter combinations

Best configuration included optimized values for:

- learning_rate
- max_depth
- n_estimators
- subsample
- colsample_bytree
- L1/L2 regularization

---

## 6. Model Explainability

Model interpretation was performed using:

- SHAP Summary Plot
- Global Feature Importance
- Feature Contribution Analysis

The most influential predictors included:

- Stellar temperature uncertainty
- Planet radius
- Transit duration uncertainty
- Transit impact parameter
- Signal-to-noise ratio

---

## Final Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | **94.88%** |
| Precision | **94.04%** |
| Recall | **89.32%** |
| F1 Score | **91.62%** |
| ROC AUC | **0.985** |

---

## Visualizations

The project includes:

- Feature importance rankings
- Decision tree visualization
- Confusion matrix
- ROC Curve
- Precision–Recall Curve
- SHAP explainability plots
- Model comparison charts

---

## Streamlit Dashboard

ExoScope includes an interactive dashboard featuring:

- Modern mission-control interface
- Glassmorphism design
- Animated galaxy background
- CSV upload for inference
- Prediction probabilities
- SHAP-based explanations
- Model confidence visualization

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- SHAP
- Matplotlib
- Plotly
- Streamlit
- Joblib

---

## Repository Structure

```text
ExoScope/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── xgboost_model.pkl
│   ├── preprocessor.pkl
│   └── feature_columns.pkl
│
├── notebooks/
│   └── Exoplanet_Classification.ipynb
│
├── data/
│   ├── raw/
│   └── processed/
│
└── assets/
```

---

## Running Locally

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ExoScope.git
```

Move into the project

```bash
cd ExoScope
```

Install dependencies

```bash
pip install -r requirements.txt
```

Launch the dashboard

```bash
streamlit run app.py
```

---

## Key Takeaways

This project demonstrates practical machine learning skills beyond simply training a model. It covers the full workflow used in real-world ML projects:

- Data preprocessing
- Feature engineering
- Missing value handling
- Ensemble learning
- Hyperparameter optimization
- Explainable AI (SHAP)
- Model evaluation
- Interactive deployment with Streamlit

---

## Future Improvements

Potential future directions include:

- Multi-class classification including KOI candidates
- Probability calibration
- Bayesian optimization for hyperparameter tuning
- GPU-accelerated XGBoost training
- Deep learning models for light curve analysis
- Direct integration with NASA Exoplanet Archive
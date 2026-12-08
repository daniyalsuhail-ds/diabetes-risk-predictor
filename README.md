# Diabetes Risk Predictor - Explainable ML Application

## Overview
A machine learning web application that predicts diabetes risk and explains predictions using LIME and SHAP. Built on the CDC Diabetes Health Indicators dataset (BRFSS 2015).

## Dataset
- **Source**: CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015
- **Size**: 253,680 survey responses, 21 input features
- **Task**: Binary classification (Diabetes vs No Diabetes)
- **UCI ML Repository ID**: 891

## Models
| Model | ROC-AUC | Accuracy | Recall (Diabetes) |
|-------|---------|----------|-------------------|
| Logistic Regression (baseline) | 0.8106 | 0.714 | 0.760 |
| Random Forest | 0.8160 | 0.733 | 0.737 |
| **XGBoost (tuned, deployed)** | **0.8194** | 0.711 | **0.800** |
| LightGBM | 0.8164 | 0.710 | 0.785 |

## Features
The app provides for each prediction:
- Predicted class probabilities
- **LIME** explanations with local fidelity (R²) diagnostics
- **SHAP** explanations with reconstruction error diagnostics
- Top-3 feature agreement between LIME and SHAP
- Directional agreement analysis
- Plain-language interpretation for non-technical users

## Project Structure
```
├── app.py                      # Streamlit web application
├── modeling.py                 # EDA, preprocessing, model training
├── evaluate_explanations.py    # 30-observation evaluation + seed stability
├── diabetes_data.csv           # Raw dataset
├── requirements.txt            # Python dependencies
├── artifacts/                  # Saved model artifacts
│   ├── best_xgb_model.pkl      # Tuned XGBoost model
│   ├── logistic_regression.pkl # Baseline model
│   ├── random_forest.pkl       # Random Forest model
│   ├── lightgbm_model.pkl      # LightGBM model
│   ├── scaler.pkl              # StandardScaler
│   ├── feature_cols.pkl        # Feature column names
│   ├── X_train.csv             # Training data
│   ├── X_test.csv              # Test data
│   ├── y_train.csv             # Training labels
│   ├── y_test.csv              # Test labels
│   └── evaluation_results.csv  # 30-obs evaluation results
└── plots/                      # Generated plots
    ├── target_distribution.png
    ├── correlation_heatmap.png
    ├── feature_distributions.png
    ├── model_comparison.png
    ├── confusion_matrix_xgb.png
    ├── roc_curves.png
    ├── feature_importance_xgb.png
    └── evaluation_summary.png
```

## Setup & Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the modeling pipeline (optional, artifacts already saved)
```bash
python modeling.py
```

### Run the evaluation (optional, results already saved)
```bash
python evaluate_explanations.py
```

### Launch the web application
```bash
streamlit run app.py
```

## Deployment
Deployed on Streamlit Community Cloud. See the live app link in the project report.

## Evaluation Summary (30 test observations)
- **LIME Fidelity (R²)**: Mean = 0.484, Median = 0.465
- **SHAP Reconstruction Error**: ~0 (perfect reconstruction)
- **Top-3 Feature Agreement**: Mean = 0.667 (2/3 features shared)
- **Directional Agreement**: 100% among shared features
- **Seed Stability**: 100% stable top-5 features across 5 seeds

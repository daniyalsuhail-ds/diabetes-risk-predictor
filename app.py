"""
Diabetes Risk Predictor - Explainable ML Web Application
=========================================================
Streamlit app that predicts diabetes risk and provides
LIME and SHAP explanations for each prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# ---- Page Config ----
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide"
)

# ---- Load Artifacts ----
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

@st.cache_resource
def load_model():
    return joblib.load(os.path.join(ARTIFACTS_DIR, 'best_xgb_model.pkl'))

@st.cache_resource
def load_scaler():
    return joblib.load(os.path.join(ARTIFACTS_DIR, 'scaler.pkl'))

@st.cache_resource
def load_feature_cols():
    return joblib.load(os.path.join(ARTIFACTS_DIR, 'feature_cols.pkl'))

@st.cache_data
def load_train_data():
    return pd.read_csv(os.path.join(ARTIFACTS_DIR, 'X_train.csv'))

@st.cache_resource
def get_shap_explainer(_model, X_train_sample):
    return shap.TreeExplainer(_model, data=X_train_sample, model_output='probability')

@st.cache_resource
def get_lime_explainer(X_train_np, feature_names):
    return lime.lime_tabular.LimeTabularExplainer(
        X_train_np,
        feature_names=feature_names,
        class_names=['No Diabetes', 'Diabetes'],
        mode='classification',
        discretize_continuous=True,
        random_state=42
    )

model = load_model()
scaler = load_scaler()
feature_cols = load_feature_cols()
X_train = load_train_data()
X_train_sample = X_train.sample(n=500, random_state=42)

shap_explainer = get_shap_explainer(model, X_train_sample)
lime_explainer = get_lime_explainer(X_train.values, feature_cols)

# ---- Feature Descriptions ----
FEATURE_INFO = {
    'HighBP': {'label': 'High Blood Pressure', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'HighChol': {'label': 'High Cholesterol', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'CholCheck': {'label': 'Cholesterol Check (past 5 yrs)', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'BMI': {'label': 'Body Mass Index', 'type': 'continuous', 'min': 12, 'max': 98, 'default': 25},
    'Smoker': {'label': 'Smoker (100+ cigarettes lifetime)', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'Stroke': {'label': 'History of Stroke', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'HeartDiseaseorAttack': {'label': 'Heart Disease or Attack', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'PhysActivity': {'label': 'Physical Activity (past 30 days)', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'Fruits': {'label': 'Eats Fruits Daily', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'Veggies': {'label': 'Eats Vegetables Daily', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'HvyAlcoholConsump': {'label': 'Heavy Alcohol Consumption', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'AnyHealthcare': {'label': 'Has Healthcare Coverage', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'NoDocbcCost': {'label': 'Could Not See Doctor (cost)', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'GenHlth': {'label': 'General Health', 'type': 'ordinal', 'min': 1, 'max': 5, 'default': 3,
                'help': '1=Excellent, 2=Very Good, 3=Good, 4=Fair, 5=Poor'},
    'MentHlth': {'label': 'Mental Health (bad days/month)', 'type': 'continuous', 'min': 0, 'max': 30, 'default': 0},
    'PhysHlth': {'label': 'Physical Health (bad days/month)', 'type': 'continuous', 'min': 0, 'max': 30, 'default': 0},
    'DiffWalk': {'label': 'Difficulty Walking', 'type': 'binary', 'help': '0 = No, 1 = Yes'},
    'Sex': {'label': 'Sex', 'type': 'binary', 'help': '0 = Female, 1 = Male'},
    'Age': {'label': 'Age Category', 'type': 'ordinal', 'min': 1, 'max': 13, 'default': 7,
            'help': '1=18-24, 2=25-29, ..., 9=60-64, 10=65-69, 11=70-74, 12=75-79, 13=80+'},
    'Education': {'label': 'Education Level', 'type': 'ordinal', 'min': 1, 'max': 6, 'default': 4,
                  'help': '1=No school, 2=Elementary, 3=Some HS, 4=HS Grad, 5=Some College, 6=College Grad'},
    'Income': {'label': 'Income Level', 'type': 'ordinal', 'min': 1, 'max': 8, 'default': 5,
               'help': '1=<$10k, 2=$10-15k, 3=$15-20k, 4=$20-25k, 5=$25-35k, 6=$35-50k, 7=$50-75k, 8=$75k+'},
}


def validate_input(values):
    errors = []
    for feat, info in FEATURE_INFO.items():
        v = values.get(feat)
        if v is None:
            errors.append(f"{info['label']} is required")
        elif info['type'] == 'binary' and v not in [0, 1]:
            errors.append(f"{info['label']} must be 0 or 1")
        elif info['type'] in ['ordinal', 'continuous']:
            if v < info['min'] or v > info['max']:
                errors.append(f"{info['label']} must be between {info['min']} and {info['max']}")
    return errors


def compute_agreement(lime_features, shap_features):
    lime_top3 = set(lime_features[:3])
    shap_top3 = set(shap_features[:3])
    shared = lime_top3 & shap_top3
    agreement = len(shared) / 3.0
    return agreement, shared


def get_direction(feature, importances_dict):
    val = importances_dict.get(feature, 0)
    if val > 0:
        return "increases risk"
    elif val < 0:
        return "decreases risk"
    return "neutral"


# ---- UI ----
st.title("Diabetes Risk Predictor")
st.markdown("*Explainable ML application using LIME and SHAP on CDC BRFSS 2015 data*")
st.markdown("---")

# Input form
st.sidebar.header("Patient Information")
st.sidebar.markdown("Enter health indicators below:")

input_values = {}

st.sidebar.subheader("Health Conditions")
for feat in ['HighBP', 'HighChol', 'CholCheck', 'Stroke', 'HeartDiseaseorAttack', 'DiffWalk']:
    info = FEATURE_INFO[feat]
    input_values[feat] = st.sidebar.selectbox(info['label'], [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No', help=info['help'], key=feat)

st.sidebar.subheader("Body & Lifestyle")
info = FEATURE_INFO['BMI']
input_values['BMI'] = st.sidebar.number_input(info['label'], min_value=info['min'], max_value=info['max'], value=info['default'], key='BMI')

for feat in ['Smoker', 'PhysActivity', 'Fruits', 'Veggies', 'HvyAlcoholConsump']:
    info = FEATURE_INFO[feat]
    input_values[feat] = st.sidebar.selectbox(info['label'], [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No', help=info['help'], key=feat)

st.sidebar.subheader("Healthcare Access")
for feat in ['AnyHealthcare', 'NoDocbcCost']:
    info = FEATURE_INFO[feat]
    input_values[feat] = st.sidebar.selectbox(info['label'], [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No', help=info['help'], key=feat)

st.sidebar.subheader("General Health")
for feat in ['GenHlth', 'MentHlth', 'PhysHlth']:
    info = FEATURE_INFO[feat]
    input_values[feat] = st.sidebar.number_input(info['label'], min_value=info['min'], max_value=info['max'], value=info['default'], help=info.get('help', ''), key=feat)

st.sidebar.subheader("Demographics")
info = FEATURE_INFO['Sex']
input_values['Sex'] = st.sidebar.selectbox(info['label'], [0, 1], format_func=lambda x: 'Male' if x == 1 else 'Female', help=info['help'], key='Sex')

for feat in ['Age', 'Education', 'Income']:
    info = FEATURE_INFO[feat]
    input_values[feat] = st.sidebar.number_input(info['label'], min_value=info['min'], max_value=info['max'], value=info['default'], help=info.get('help', ''), key=feat)

# Predict button
if st.sidebar.button("Predict & Explain", type="primary", use_container_width=True):
    errors = validate_input(input_values)
    if errors:
        for e in errors:
            st.error(e)
    else:
        input_df = pd.DataFrame([input_values])[feature_cols]
        input_array = input_df.values

        # --- Prediction ---
        pred_proba = model.predict_proba(input_array)[0]
        pred_class = int(model.predict(input_array)[0])

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Prediction", "Diabetes Risk" if pred_class == 1 else "No Diabetes Risk")
        with col2:
            st.metric("P(No Diabetes)", f"{pred_proba[0]:.3f}")
        with col3:
            st.metric("P(Diabetes)", f"{pred_proba[1]:.3f}")

        st.markdown("---")

        # --- LIME Explanation ---
        st.header("LIME Explanation")
        lime_exp = lime_explainer.explain_instance(
            input_array[0], model.predict_proba,
            num_features=len(feature_cols), num_samples=5000
        )

        lime_list = lime_exp.as_list()
        lime_map = lime_exp.as_map()

        # LIME feature names and importances (mapped back to original features)
        lime_feature_importances = {}
        for feat_idx, weight in lime_map[1]:
            lime_feature_importances[feature_cols[feat_idx]] = weight

        lime_sorted = sorted(lime_feature_importances.items(), key=lambda x: abs(x[1]), reverse=True)
        lime_top_features = [f[0] for f in lime_sorted]

        # LIME fidelity
        lime_score = lime_exp.score
        lime_local_pred = lime_exp.local_pred[0]
        black_box_pred = pred_proba[1]

        col_l1, col_l2, col_l3 = st.columns(3)
        with col_l1:
            st.metric("Local Fidelity (R²)", f"{lime_score:.4f}")
        with col_l2:
            st.metric("Black-box P(Diabetes)", f"{black_box_pred:.4f}")
        with col_l3:
            st.metric("LIME Surrogate P(Diabetes)", f"{lime_local_pred:.4f}")

        # LIME plot
        fig_lime = lime_exp.as_pyplot_figure()
        fig_lime.set_size_inches(10, 6)
        fig_lime.suptitle('LIME Local Explanation', fontsize=14)
        plt.tight_layout()
        st.pyplot(fig_lime)
        plt.close(fig_lime)

        st.markdown("---")

        # --- SHAP Explanation ---
        st.header("SHAP Explanation")

        shap_values = shap_explainer.shap_values(input_df)
        if isinstance(shap_values, list):
            shap_vals = shap_values[1][0]
        elif shap_values.ndim == 3:
            shap_vals = shap_values[0, :, 1]
        else:
            shap_vals = shap_values[0]

        base_value = shap_explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_val = float(base_value[1]) if len(base_value) > 1 else float(base_value[0])
        else:
            base_val = float(base_value)

        reconstructed = base_val + np.sum(shap_vals)
        reconstruction_error = abs(reconstructed - black_box_pred)

        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.metric("SHAP Baseline (Expected Value)", f"{base_val:.4f}")
        with col_s2:
            st.metric("Reconstructed Output", f"{reconstructed:.4f}")
        with col_s3:
            st.metric("Abs Reconstruction Error", f"{reconstruction_error:.6f}")

        st.info("SHAP values are on the **probability** scale (output of predict_proba for class 1).")

        # SHAP feature importances
        shap_importance = {feature_cols[i]: shap_vals[i] for i in range(len(feature_cols))}
        shap_sorted = sorted(shap_importance.items(), key=lambda x: abs(x[1]), reverse=True)
        shap_top_features = [f[0] for f in shap_sorted]

        # SHAP waterfall plot
        fig_shap, ax_shap = plt.subplots(figsize=(10, 8))
        explanation = shap.Explanation(
            values=shap_vals,
            base_values=base_val,
            data=input_array[0],
            feature_names=feature_cols
        )
        shap.plots.waterfall(explanation, max_display=15, show=False)
        plt.tight_layout()
        st.pyplot(plt.gcf())
        plt.close('all')

        # SHAP bar plot
        fig_bar, ax_bar = plt.subplots(figsize=(10, 6))
        shap_df = pd.DataFrame(shap_sorted, columns=['Feature', 'SHAP Value'])
        colors = ['coral' if v > 0 else 'steelblue' for v in shap_df['SHAP Value']]
        ax_bar.barh(shap_df['Feature'][::-1], shap_df['SHAP Value'][::-1], color=colors[::-1])
        ax_bar.set_xlabel('SHAP Value (impact on prediction)')
        ax_bar.set_title('SHAP Feature Importance')
        ax_bar.axvline(x=0, color='black', linewidth=0.5)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

        st.markdown("---")

        # --- Agreement Analysis ---
        st.header("Agreement Between LIME and SHAP")

        agreement_score, shared_features = compute_agreement(lime_top_features, shap_top_features)

        col_a1, col_a2 = st.columns(2)
        with col_a1:
            st.metric("Top-3 Feature Agreement", f"{agreement_score:.2f} ({int(agreement_score * 3)}/3 shared)")
            st.markdown("**LIME Top-3:**")
            for i, f in enumerate(lime_top_features[:3]):
                direction = get_direction(f, lime_feature_importances)
                st.write(f"{i+1}. {FEATURE_INFO[f]['label']} ({f}) - {direction}")

        with col_a2:
            st.markdown("&nbsp;")
            st.markdown("&nbsp;")
            st.markdown("**SHAP Top-3:**")
            for i, f in enumerate(shap_top_features[:3]):
                direction = get_direction(f, shap_importance)
                st.write(f"{i+1}. {FEATURE_INFO[f]['label']} ({f}) - {direction}")

        if shared_features:
            st.success(f"**Shared top-3 features:** {', '.join([FEATURE_INFO[f]['label'] for f in shared_features])}")
            st.markdown("**Directional agreement among shared features:**")
            for f in shared_features:
                lime_dir = get_direction(f, lime_feature_importances)
                shap_dir = get_direction(f, shap_importance)
                agree = "AGREE" if lime_dir == shap_dir else "DISAGREE"
                st.write(f"- {FEATURE_INFO[f]['label']}: LIME={lime_dir}, SHAP={shap_dir} -> **{agree}**")
        else:
            st.warning("No shared features in top-3 between LIME and SHAP.")

        st.markdown("---")

        # --- Plain-Language Interpretation ---
        st.header("Plain-Language Interpretation")

        risk_level = "HIGH" if pred_proba[1] > 0.5 else "MODERATE" if pred_proba[1] > 0.3 else "LOW"

        top_risk = []
        top_protective = []
        for f in shap_top_features[:5]:
            val = shap_importance[f]
            label = FEATURE_INFO[f]['label']
            if val > 0.01:
                top_risk.append(label)
            elif val < -0.01:
                top_protective.append(label)

        interpretation = f"""
**Risk Assessment: {risk_level}**

The model estimates a **{pred_proba[1]*100:.1f}%** probability of diabetes for this individual.

"""
        if top_risk:
            interpretation += "**Key factors increasing risk:** " + ", ".join(top_risk) + ".\n\n"
        if top_protective:
            interpretation += "**Key factors decreasing risk:** " + ", ".join(top_protective) + ".\n\n"

        interpretation += f"""
**How confident is this explanation?**
- The LIME local surrogate model explains **{lime_score*100:.1f}%** of the black-box model's behavior near this point (R² = {lime_score:.4f}).
- The SHAP reconstruction error is **{reconstruction_error:.6f}**, meaning the SHAP values almost perfectly account for the prediction.
- LIME and SHAP agree on **{int(agreement_score*3)} out of 3** top features.

**Important limitations:**
- This is a screening tool, not a medical diagnosis. Always consult a healthcare professional.
- Explanations describe what the *model* relies on, not necessarily what *causes* diabetes.
- LIME explanations can vary slightly between runs due to random perturbation sampling.
- The model was trained on 2015 survey data and may not reflect current health patterns.
"""
        st.markdown(interpretation)

else:
    st.info("Enter patient health indicators in the sidebar and click **Predict & Explain** to get a prediction with explanations.")

    st.markdown("""
    ### About This Application

    This application predicts diabetes risk using an **XGBoost** model trained on the
    **CDC Diabetes Health Indicators** dataset (BRFSS 2015, 253,680 responses, 21 features).

    For each prediction, the app provides:
    - **Predicted class probabilities**
    - **LIME** (Local Interpretable Model-agnostic Explanations) with fidelity diagnostics
    - **SHAP** (SHapley Additive exPlanations) with reconstruction diagnostics
    - **Agreement analysis** between LIME and SHAP top features
    - **Plain-language interpretation** for non-technical users

    **Model Performance (held-out test set):**
    - ROC-AUC: 0.8194
    - Recall (diabetes class): 0.80
    """)

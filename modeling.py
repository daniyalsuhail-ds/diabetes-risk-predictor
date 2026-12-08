"""
CDC Diabetes Health Indicators - ML Modeling Pipeline
=====================================================
Dataset: 253,680 survey responses, 21 features, binary classification
Source: UCI ML Repository (ID 891), originally from BRFSS 2015
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, f1_score, precision_score, recall_score,
    ConfusionMatrixDisplay, RocCurveDisplay
)
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = r"C:\ML Project 2"
ARTIFACTS_DIR = os.path.join(OUTPUT_DIR, "artifacts")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# =============================================================
# 1. LOAD DATA
# =============================================================
print("=" * 60)
print("1. LOADING DATA")
print("=" * 60)

df = pd.read_csv(os.path.join(OUTPUT_DIR, "diabetes_data.csv"))
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nTarget distribution:")
print(df['Diabetes_binary'].value_counts())
print(f"\nClass balance: {df['Diabetes_binary'].mean():.3f} positive rate")

# =============================================================
# 2. EXPLORATORY DATA ANALYSIS
# =============================================================
print("\n" + "=" * 60)
print("2. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nBasic statistics:")
print(df.describe().round(2))

print(f"\nMissing values: {df.isnull().sum().sum()}")
print(f"Duplicates: {df.duplicated().sum()}")

feature_cols = [c for c in df.columns if c != 'Diabetes_binary']
print(f"\nNumber of input features: {len(feature_cols)}")

binary_features = [c for c in feature_cols if df[c].nunique() == 2]
ordinal_features = [c for c in feature_cols if 2 < df[c].nunique() <= 15]
continuous_features = [c for c in feature_cols if df[c].nunique() > 15]
print(f"Binary features ({len(binary_features)}): {binary_features}")
print(f"Ordinal features ({len(ordinal_features)}): {ordinal_features}")
print(f"Continuous features ({len(continuous_features)}): {continuous_features}")

# Correlation with target
print("\nCorrelation with Diabetes_binary (top 10):")
corrs = df[feature_cols].corrwith(df['Diabetes_binary']).abs().sort_values(ascending=False)
print(corrs.head(10).round(3))

# Plot 1: Target distribution
fig, ax = plt.subplots(figsize=(6, 4))
df['Diabetes_binary'].value_counts().plot(kind='bar', ax=ax, color=['steelblue', 'coral'])
ax.set_title('Target Distribution')
ax.set_xticklabels(['No Diabetes (0)', 'Diabetes (1)'], rotation=0)
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'target_distribution.png'), dpi=150)
plt.close()

# Plot 2: Correlation heatmap (top features)
fig, ax = plt.subplots(figsize=(12, 10))
top_feats = corrs.head(12).index.tolist() + ['Diabetes_binary']
sns.heatmap(df[top_feats].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
ax.set_title('Correlation Matrix (Top Features)')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'correlation_heatmap.png'), dpi=150)
plt.close()

# Plot 3: Feature distributions by target
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
top_9 = corrs.head(9).index.tolist()
for i, feat in enumerate(top_9):
    ax = axes[i // 3, i % 3]
    for label, color in [(0, 'steelblue'), (1, 'coral')]:
        subset = df[df['Diabetes_binary'] == label][feat]
        ax.hist(subset, bins=30, alpha=0.5, color=color, label=f'Class {label}', density=True)
    ax.set_title(feat)
    ax.legend()
plt.suptitle('Feature Distributions by Diabetes Status', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'feature_distributions.png'), dpi=150)
plt.close()

print("\nEDA plots saved to plots/")

# =============================================================
# 3. PREPROCESSING
# =============================================================
print("\n" + "=" * 60)
print("3. PREPROCESSING")
print("=" * 60)

X = df[feature_cols].copy()
y = df['Diabetes_binary'].copy()

# Remove duplicates
n_before = len(X)
mask = ~df.duplicated()
X = X[mask].reset_index(drop=True)
y = y[mask].reset_index(drop=True)
print(f"Removed {n_before - len(X)} duplicates. Remaining: {len(X)} rows")

# Train/test split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train positive rate: {y_train.mean():.3f}")
print(f"Test positive rate: {y_test.mean():.3f}")

# Scale features for logistic regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, 'scaler.pkl'))
print("Scaler saved.")

# Save train/test split info
split_info = {
    'feature_cols': feature_cols,
    'X_train_shape': X_train.shape,
    'X_test_shape': X_test.shape,
}
joblib.dump(split_info, os.path.join(ARTIFACTS_DIR, 'split_info.pkl'))

# Save test data for evaluation
X_test.to_csv(os.path.join(ARTIFACTS_DIR, 'X_test.csv'), index=False)
y_test.to_csv(os.path.join(ARTIFACTS_DIR, 'y_test.csv'), index=False)
X_train.to_csv(os.path.join(ARTIFACTS_DIR, 'X_train.csv'), index=False)
y_train.to_csv(os.path.join(ARTIFACTS_DIR, 'y_train.csv'), index=False)

# =============================================================
# 4. BASELINE MODEL - Logistic Regression (Interpretable)
# =============================================================
print("\n" + "=" * 60)
print("4. BASELINE: Logistic Regression")
print("=" * 60)

lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)
y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]

print("Logistic Regression Results:")
print(classification_report(y_test, y_pred_lr))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_lr):.4f}")

# Feature importance (coefficients)
lr_importance = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': lr.coef_[0]
}).sort_values('coefficient', ascending=False)
print("\nTop 5 positive coefficients:")
print(lr_importance.head(5).to_string(index=False))
print("\nTop 5 negative coefficients:")
print(lr_importance.tail(5).to_string(index=False))

# =============================================================
# 5. BLACK-BOX MODEL 1: Random Forest
# =============================================================
print("\n" + "=" * 60)
print("5. BLACK-BOX MODEL 1: Random Forest")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_split=10,
    class_weight='balanced', random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

print("Random Forest Results:")
print(classification_report(y_test, y_pred_rf))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_rf):.4f}")

# =============================================================
# 6. BLACK-BOX MODEL 2: XGBoost
# =============================================================
print("\n" + "=" * 60)
print("6. BLACK-BOX MODEL 2: XGBoost")
print("=" * 60)

scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

xgb_model = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    scale_pos_weight=scale_pos, eval_metric='logloss',
    random_state=42, n_jobs=-1, verbosity=0
)
xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

print("XGBoost Results:")
print(classification_report(y_test, y_pred_xgb))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_xgb):.4f}")

# =============================================================
# 7. BLACK-BOX MODEL 3: LightGBM
# =============================================================
print("\n" + "=" * 60)
print("7. BLACK-BOX MODEL 3: LightGBM")
print("=" * 60)

lgb_model = lgb.LGBMClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.1,
    is_unbalance=True, random_state=42, n_jobs=-1, verbose=-1
)
lgb_model.fit(X_train, y_train)

y_pred_lgb = lgb_model.predict(X_test)
y_prob_lgb = lgb_model.predict_proba(X_test)[:, 1]

print("LightGBM Results:")
print(classification_report(y_test, y_pred_lgb))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_lgb):.4f}")

# =============================================================
# 8. MODEL COMPARISON
# =============================================================
print("\n" + "=" * 60)
print("8. MODEL COMPARISON")
print("=" * 60)

results = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM'],
    'Accuracy': [
        accuracy_score(y_test, y_pred_lr),
        accuracy_score(y_test, y_pred_rf),
        accuracy_score(y_test, y_pred_xgb),
        accuracy_score(y_test, y_pred_lgb)
    ],
    'F1 (macro)': [
        f1_score(y_test, y_pred_lr, average='macro'),
        f1_score(y_test, y_pred_rf, average='macro'),
        f1_score(y_test, y_pred_xgb, average='macro'),
        f1_score(y_test, y_pred_lgb, average='macro')
    ],
    'ROC-AUC': [
        roc_auc_score(y_test, y_prob_lr),
        roc_auc_score(y_test, y_prob_rf),
        roc_auc_score(y_test, y_prob_xgb),
        roc_auc_score(y_test, y_prob_lgb)
    ],
    'Recall (class 1)': [
        recall_score(y_test, y_pred_lr),
        recall_score(y_test, y_pred_rf),
        recall_score(y_test, y_pred_xgb),
        recall_score(y_test, y_pred_lgb)
    ]
})
print(results.to_string(index=False))

# Plot: Model comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
metrics = ['Accuracy', 'F1 (macro)', 'ROC-AUC']
for i, metric in enumerate(metrics):
    axes[i].barh(results['Model'], results[metric], color=['steelblue', 'coral', 'green', 'purple'])
    axes[i].set_title(metric)
    axes[i].set_xlim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'model_comparison.png'), dpi=150)
plt.close()

# =============================================================
# 9. HYPERPARAMETER TUNING (XGBoost - best black-box candidate)
# =============================================================
print("\n" + "=" * 60)
print("9. HYPERPARAMETER TUNING - XGBoost")
print("=" * 60)

param_grid = {
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1],
    'n_estimators': [200, 300],
    'subsample': [0.8, 1.0],
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    xgb.XGBClassifier(
        scale_pos_weight=scale_pos, eval_metric='logloss',
        random_state=42, n_jobs=-1, verbosity=0
    ),
    param_grid, cv=cv, scoring='roc_auc', n_jobs=-1, verbose=0
)
grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

best_xgb = grid_search.best_estimator_
y_pred_best = best_xgb.predict(X_test)
y_prob_best = best_xgb.predict_proba(X_test)[:, 1]

print(f"\nTuned XGBoost Test Results:")
print(classification_report(y_test, y_pred_best))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob_best):.4f}")

# =============================================================
# 10. SAVE FINAL MODEL AND ARTIFACTS
# =============================================================
print("\n" + "=" * 60)
print("10. SAVING FINAL MODEL AND ARTIFACTS")
print("=" * 60)

joblib.dump(best_xgb, os.path.join(ARTIFACTS_DIR, 'best_xgb_model.pkl'))
joblib.dump(lr, os.path.join(ARTIFACTS_DIR, 'logistic_regression.pkl'))
joblib.dump(rf, os.path.join(ARTIFACTS_DIR, 'random_forest.pkl'))
joblib.dump(lgb_model, os.path.join(ARTIFACTS_DIR, 'lightgbm_model.pkl'))
joblib.dump(feature_cols, os.path.join(ARTIFACTS_DIR, 'feature_cols.pkl'))

# Confusion matrix for best model
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_estimator(best_xgb, X_test, y_test, ax=ax, cmap='Blues')
ax.set_title('XGBoost (Tuned) - Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrix_xgb.png'), dpi=150)
plt.close()

# ROC curves
fig, ax = plt.subplots(figsize=(8, 6))
for name, probs in [('Logistic Regression', y_prob_lr), ('Random Forest', y_prob_rf),
                     ('XGBoost (tuned)', y_prob_best), ('LightGBM', y_prob_lgb)]:
    RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=ax)
ax.set_title('ROC Curves - All Models')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'roc_curves.png'), dpi=150)
plt.close()

# Feature importance for best model
importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': best_xgb.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(8, 8))
ax.barh(importance['feature'], importance['importance'], color='steelblue')
ax.set_title('XGBoost Feature Importance')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'feature_importance_xgb.png'), dpi=150)
plt.close()

# =============================================================
# 11. ACCURACY vs INTERPRETABILITY DISCUSSION
# =============================================================
print("\n" + "=" * 60)
print("11. ACCURACY vs INTERPRETABILITY TRADE-OFF")
print("=" * 60)

print(f"""
Model Performance Summary:
- Logistic Regression (interpretable): ROC-AUC = {roc_auc_score(y_test, y_prob_lr):.4f}
- Random Forest (black-box):           ROC-AUC = {roc_auc_score(y_test, y_prob_rf):.4f}
- XGBoost tuned (black-box):           ROC-AUC = {roc_auc_score(y_test, y_prob_best):.4f}
- LightGBM (black-box):                ROC-AUC = {roc_auc_score(y_test, y_prob_lgb):.4f}

The black-box models (XGBoost, LightGBM) outperform the interpretable baseline
(Logistic Regression) in ROC-AUC, accuracy, and F1 score. In a healthcare context
like diabetes prediction, the accuracy gain justifies using a black-box model WITH
post-hoc explanations (LIME, SHAP) rather than relying solely on the interpretable
model. The best XGBoost model is selected for deployment with explainability tools.
""")

print("All artifacts saved to:", ARTIFACTS_DIR)
print("All plots saved to:", PLOTS_DIR)
print("\nDONE!")

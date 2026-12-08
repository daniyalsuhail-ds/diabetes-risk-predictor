"""
Evaluation of Explanations on 30 Test Observations
====================================================
- LIME fidelity (R²)
- SHAP reconstruction error
- Top-3 feature agreement
- Directional agreement
- 3 representative case analyses
- Seed stability check (5 seeds)
"""

import pandas as pd
import numpy as np
import joblib
import shap
import lime.lime_tabular
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = r"C:\ML Project 2"
ARTIFACTS_DIR = os.path.join(OUTPUT_DIR, "artifacts")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

# Load artifacts
model = joblib.load(os.path.join(ARTIFACTS_DIR, 'best_xgb_model.pkl'))
feature_cols = joblib.load(os.path.join(ARTIFACTS_DIR, 'feature_cols.pkl'))
X_train = pd.read_csv(os.path.join(ARTIFACTS_DIR, 'X_train.csv'))
X_test = pd.read_csv(os.path.join(ARTIFACTS_DIR, 'X_test.csv'))
y_test = pd.read_csv(os.path.join(ARTIFACTS_DIR, 'y_test.csv'))['Diabetes_binary']

# Sample 30 random test observations
np.random.seed(42)
sample_indices = np.random.choice(len(X_test), size=30, replace=False)
X_sample = X_test.iloc[sample_indices].reset_index(drop=True)
y_sample = y_test.iloc[sample_indices].reset_index(drop=True)

print(f"Evaluating {len(X_sample)} test observations...")
print(f"Class distribution in sample: {dict(y_sample.value_counts())}")

# Set up explainers
X_train_bg = X_train.sample(n=500, random_state=42)
shap_explainer = shap.TreeExplainer(model, data=X_train_bg, model_output='probability')

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    X_train.values, feature_names=feature_cols,
    class_names=['No Diabetes', 'Diabetes'],
    mode='classification', discretize_continuous=True, random_state=42
)

# ========================================
# EVALUATE 30 OBSERVATIONS
# ========================================
results = []

for i in range(len(X_sample)):
    row = X_sample.iloc[i].values
    input_df = X_sample.iloc[[i]]

    pred_proba = model.predict_proba(row.reshape(1, -1))[0]
    bb_pred = pred_proba[1]

    # LIME
    lime_exp = lime_explainer.explain_instance(row, model.predict_proba, num_features=len(feature_cols), num_samples=5000)
    lime_fidelity = lime_exp.score
    lime_local_pred = lime_exp.local_pred[0]
    lime_map = lime_exp.as_map()
    lime_importances = {feature_cols[idx]: w for idx, w in lime_map[1]}
    lime_sorted = sorted(lime_importances.items(), key=lambda x: abs(x[1]), reverse=True)
    lime_top3 = [f[0] for f in lime_sorted[:3]]

    # SHAP
    shap_vals_all = shap_explainer.shap_values(input_df)
    if isinstance(shap_vals_all, list):
        shap_vals = shap_vals_all[1][0]
    elif shap_vals_all.ndim == 3:
        shap_vals = shap_vals_all[0, :, 1]
    else:
        shap_vals = shap_vals_all[0]

    base_value = shap_explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_val = float(base_value[1]) if len(base_value) > 1 else float(base_value[0])
    else:
        base_val = float(base_value)

    reconstructed = base_val + np.sum(shap_vals)
    recon_error = abs(reconstructed - bb_pred)

    shap_importance = {feature_cols[j]: shap_vals[j] for j in range(len(feature_cols))}
    shap_sorted = sorted(shap_importance.items(), key=lambda x: abs(x[1]), reverse=True)
    shap_top3 = [f[0] for f in shap_sorted[:3]]

    # Agreement
    shared = set(lime_top3) & set(shap_top3)
    agreement = len(shared) / 3.0

    # Directional agreement among shared features
    dir_agree = 0
    dir_total = 0
    for f in shared:
        l_dir = 1 if lime_importances[f] > 0 else (-1 if lime_importances[f] < 0 else 0)
        s_dir = 1 if shap_importance[f] > 0 else (-1 if shap_importance[f] < 0 else 0)
        dir_total += 1
        if l_dir == s_dir:
            dir_agree += 1

    results.append({
        'index': i,
        'true_label': int(y_sample.iloc[i]),
        'bb_pred_prob': bb_pred,
        'lime_fidelity': lime_fidelity,
        'lime_local_pred': lime_local_pred,
        'shap_base_value': base_val,
        'shap_reconstructed': reconstructed,
        'shap_recon_error': recon_error,
        'feature_agreement': agreement,
        'dir_agree': dir_agree,
        'dir_total': dir_total,
        'lime_top3': lime_top3,
        'shap_top3': shap_top3,
        'shared_features': list(shared),
    })

    if (i + 1) % 5 == 0:
        print(f"  Processed {i+1}/30 observations...")

results_df = pd.DataFrame(results)

# ========================================
# SUMMARY STATISTICS
# ========================================
print("\n" + "=" * 60)
print("SUMMARY STATISTICS (30 observations)")
print("=" * 60)

print(f"\nLIME Fidelity (R²):")
print(f"  Mean:   {results_df['lime_fidelity'].mean():.4f}")
print(f"  Median: {results_df['lime_fidelity'].median():.4f}")
print(f"  Std:    {results_df['lime_fidelity'].std():.4f}")
print(f"  Min:    {results_df['lime_fidelity'].min():.4f}")
print(f"  Max:    {results_df['lime_fidelity'].max():.4f}")

print(f"\nSHAP Reconstruction Error:")
print(f"  Mean:   {results_df['shap_recon_error'].mean():.6f}")
print(f"  Median: {results_df['shap_recon_error'].median():.6f}")
print(f"  Std:    {results_df['shap_recon_error'].std():.6f}")
print(f"  Max:    {results_df['shap_recon_error'].max():.6f}")

print(f"\nTop-3 Feature Agreement:")
print(f"  Mean:   {results_df['feature_agreement'].mean():.4f}")
print(f"  Median: {results_df['feature_agreement'].median():.4f}")

total_dir_agree = results_df['dir_agree'].sum()
total_dir_total = results_df['dir_total'].sum()
print(f"\nDirectional Agreement (among shared features):")
print(f"  {total_dir_agree}/{total_dir_total} = {total_dir_agree/max(total_dir_total,1)*100:.1f}%")

# ========================================
# CASE ANALYSIS
# ========================================
print("\n" + "=" * 60)
print("CASE ANALYSIS")
print("=" * 60)

# Case 1: High LIME fidelity with strong agreement
case1_mask = (results_df['lime_fidelity'] > results_df['lime_fidelity'].median()) & \
             (results_df['feature_agreement'] >= 0.67)
if case1_mask.any():
    case1 = results_df[case1_mask].sort_values('lime_fidelity', ascending=False).iloc[0]
    print(f"\nCASE 1: High LIME fidelity + Strong Agreement")
    print(f"  Observation index: {int(case1['index'])}")
    print(f"  True label: {int(case1['true_label'])}, BB prediction: {case1['bb_pred_prob']:.4f}")
    print(f"  LIME fidelity: {case1['lime_fidelity']:.4f}")
    print(f"  SHAP recon error: {case1['shap_recon_error']:.6f}")
    print(f"  Feature agreement: {case1['feature_agreement']:.2f}")
    print(f"  LIME top-3: {case1['lime_top3']}")
    print(f"  SHAP top-3: {case1['shap_top3']}")
    print(f"  Shared: {case1['shared_features']}")
else:
    print("\nCASE 1: No observation found with high fidelity + strong agreement")

# Case 2: Low LIME fidelity
case2 = results_df.sort_values('lime_fidelity').iloc[0]
print(f"\nCASE 2: Low LIME Fidelity")
print(f"  Observation index: {int(case2['index'])}")
print(f"  True label: {int(case2['true_label'])}, BB prediction: {case2['bb_pred_prob']:.4f}")
print(f"  LIME fidelity: {case2['lime_fidelity']:.4f}")
print(f"  SHAP recon error: {case2['shap_recon_error']:.6f}")
print(f"  Feature agreement: {case2['feature_agreement']:.2f}")
print(f"  LIME top-3: {case2['lime_top3']}")
print(f"  SHAP top-3: {case2['shap_top3']}")

# Case 3: Substantial disagreement
case3 = results_df.sort_values('feature_agreement').iloc[0]
print(f"\nCASE 3: Substantial Disagreement")
print(f"  Observation index: {int(case3['index'])}")
print(f"  True label: {int(case3['true_label'])}, BB prediction: {case3['bb_pred_prob']:.4f}")
print(f"  LIME fidelity: {case3['lime_fidelity']:.4f}")
print(f"  SHAP recon error: {case3['shap_recon_error']:.6f}")
print(f"  Feature agreement: {case3['feature_agreement']:.2f}")
print(f"  LIME top-3: {case3['lime_top3']}")
print(f"  SHAP top-3: {case3['shap_top3']}")

# ========================================
# SEED STABILITY CHECK
# ========================================
print("\n" + "=" * 60)
print("SEED STABILITY CHECK")
print("=" * 60)

test_obs = X_sample.iloc[0].values
seeds = [0, 42, 123, 456, 789]
seed_results = []

for seed in seeds:
    lime_exp_seed = lime.lime_tabular.LimeTabularExplainer(
        X_train.values, feature_names=feature_cols,
        class_names=['No Diabetes', 'Diabetes'],
        mode='classification', discretize_continuous=True, random_state=seed
    )
    exp = lime_exp_seed.explain_instance(test_obs, model.predict_proba, num_features=len(feature_cols), num_samples=5000)
    lime_map_seed = exp.as_map()
    importances = {feature_cols[idx]: w for idx, w in lime_map_seed[1]}
    sorted_feats = sorted(importances.items(), key=lambda x: abs(x[1]), reverse=True)
    top5 = [f[0] for f in sorted_feats[:5]]
    seed_results.append({
        'seed': seed,
        'fidelity': exp.score,
        'top5': top5,
        'local_pred': exp.local_pred[0]
    })
    print(f"  Seed {seed}: fidelity={exp.score:.4f}, top-5={top5}")

# Check stability
all_top5 = [set(r['top5']) for r in seed_results]
stable_features = set.intersection(*all_top5)
any_features = set.union(*all_top5)
print(f"\nFeatures in ALL top-5 across seeds: {stable_features}")
print(f"Features in ANY top-5 across seeds: {any_features}")
print(f"Stability ratio: {len(stable_features)}/{len(any_features)} = {len(stable_features)/len(any_features)*100:.0f}%")

fidelities = [r['fidelity'] for r in seed_results]
local_preds = [r['local_pred'] for r in seed_results]
print(f"Fidelity range: [{min(fidelities):.4f}, {max(fidelities):.4f}]")
print(f"Local pred range: [{min(local_preds):.4f}, {max(local_preds):.4f}]")

# ========================================
# SAVE RESULTS
# ========================================
results_df.to_csv(os.path.join(ARTIFACTS_DIR, 'evaluation_results.csv'), index=False)
print(f"\nResults saved to {os.path.join(ARTIFACTS_DIR, 'evaluation_results.csv')}")

# Plot: LIME fidelity distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(results_df['lime_fidelity'], bins=10, color='steelblue', edgecolor='white')
axes[0].set_title('LIME Fidelity (R²) Distribution')
axes[0].set_xlabel('R²')
axes[0].axvline(results_df['lime_fidelity'].mean(), color='red', linestyle='--', label=f"Mean={results_df['lime_fidelity'].mean():.3f}")
axes[0].legend()

axes[1].hist(results_df['shap_recon_error'], bins=10, color='coral', edgecolor='white')
axes[1].set_title('SHAP Reconstruction Error')
axes[1].set_xlabel('Absolute Error')
axes[1].axvline(results_df['shap_recon_error'].mean(), color='red', linestyle='--', label=f"Mean={results_df['shap_recon_error'].mean():.6f}")
axes[1].legend()

agreement_counts = results_df['feature_agreement'].value_counts().sort_index()
axes[2].bar(agreement_counts.index, agreement_counts.values, width=0.15, color='green', edgecolor='white')
axes[2].set_title('Top-3 Feature Agreement')
axes[2].set_xlabel('Agreement Score')
axes[2].set_ylabel('Count')

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'evaluation_summary.png'), dpi=150)
plt.close()

print("\nDONE!")

"""
Crop Prediction — Random Forest Pipeline with Overfitting Analysis
Features : N, P, K, pH, rainfall, temperature
Target   : Crop (40 classes)

This script includes extensive overfitting detection and validation techniques.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import joblib
import json
from datetime import datetime
from scipy import stats

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, 
    learning_curve, validation_curve, cross_validate
)
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    ConfusionMatrixDisplay, roc_auc_score, roc_curve, auc
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# COLAB SETUP: Mount Google Drive & Create Directories
# ─────────────────────────────────────────────────────────────────────────────
try:
    from google.colab import drive
    IN_COLAB = True
    print("✓ Detected Google Colab environment")
except ImportError:
    IN_COLAB = False
    print("⚠ Not in Colab. Running in local mode.")

if IN_COLAB:
    drive.mount('/content/drive')
    print("✓ Google Drive mounted at /content/drive")

# ─────────────────────────────────────────────────────────────────────────────
# DIRECTORY CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
if IN_COLAB:
    BASE_DIR = "/content/drive/My Drive/SCRS"
    DATA_FILE = os.path.join(BASE_DIR, "combined.csv")
else:
    BASE_DIR = r"D:\SCRS"
    DATA_FILE = os.path.join(BASE_DIR, "combined.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
ANALYSIS_DIR = os.path.join(BASE_DIR, "overfitting_analysis")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(ANALYSIS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(CHECKPOINT_DIR, "rf_model.joblib")
LE_PATH = os.path.join(CHECKPOINT_DIR, "label_encoder.joblib")
METADATA_PATH = os.path.join(CHECKPOINT_DIR, "metadata.json")

print(f"\n{'='*70}")
print(f"  📁 Base Directory: {BASE_DIR}")
print(f"  📁 Analysis Directory: {ANALYSIS_DIR}")
print(f"{'='*70}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("📥 Loading dataset...")
try:
    df = pd.read_csv(DATA_FILE)
    # ─────────────────────────────────────────────────────────────
    # REMOVE DUPLICATES (CRITICAL FIX — NO OTHER CHANGES)
    # ─────────────────────────────────────────────────────────────
    initial_rows = df.shape[0]

    df = df.drop_duplicates()

    final_rows = df.shape[0]
    removed = initial_rows - final_rows

    print(f"✓ Dataset loaded: {final_rows} rows × {df.shape[1]} cols")
    print(f"🧹 Removed duplicates: {removed} ({(removed/initial_rows)*100:.2f}%)")

    print(f"✓ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")
    print(df.head())
    print("\nNull values:\n", df.isnull().sum())
except FileNotFoundError:
    print(f"❌ ERROR: Could not find {DATA_FILE}")
    raise

FEATURES = ["N", "P", "K", "pH", "rainfall", "temperature"]
TARGET = "Crop"

X = df[FEATURES]
y = df[TARGET]

# ─────────────────────────────────────────────────────────────────────────────
# 1.5 DATA QUALITY & VARIATION ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("🔍 DATA QUALITY & VARIATION ANALYSIS")
print("="*70)

# Check feature variance
print("\n📊 Feature Statistics (Variance Analysis):")
print("   (Low variance = may cause overfitting)")
print("-" * 70)
for feat in FEATURES:
    var = X[feat].var()
    std = X[feat].std()
    mean = X[feat].mean()
    cv = (std / mean * 100) if mean != 0 else 0  # Coefficient of variation
    print(f"   {feat:12} | Mean: {mean:8.2f} | Std: {std:8.2f} | Var: {var:10.2f} | CV: {cv:6.2f}%")

# Check class distribution
print(f"\n🏷️  Class Distribution Analysis:")
print("-" * 70)
class_dist = y.value_counts()
class_imbalance_ratio = class_dist.max() / class_dist.min()
print(f"   Total classes: {len(class_dist)}")
print(f"   Min samples per class: {class_dist.min()}")
print(f"   Max samples per class: {class_dist.max()}")
print(f"   Imbalance ratio: {class_imbalance_ratio:.2f}x")
print(f"   Avg samples per class: {class_dist.mean():.1f}")

if class_imbalance_ratio > 5:
    print("   ⚠️  WARNING: High class imbalance detected!")
    print("      This can lead to overfitting on majority classes.")

# Check for perfect correlations (data leakage indicator)
print(f"\n🔗 Feature Correlation Analysis (Leakage Detection):")
print("-" * 70)
corr_matrix = X[FEATURES].corr()
high_corr = []
for i in range(len(FEATURES)):
    for j in range(i+1, len(FEATURES)):
        if abs(corr_matrix.iloc[i, j]) > 0.9:
            high_corr.append((FEATURES[i], FEATURES[j], corr_matrix.iloc[i, j]))

if high_corr:
    print("   ⚠️  High correlations detected (potential data leakage):")
    for f1, f2, corr in high_corr:
        print(f"      • {f1} & {f2}: {corr:.3f}")
else:
    print("   ✓ No high correlations detected (good)")

# ─────────────────────────────────────────────────────────────────────────────
# 2. EDA PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n📊 Generating EDA visualizations...")

# Feature distributions by crop
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Feature Distributions by Crop", fontsize=14, fontweight="bold")

palette = sns.color_palette("husl", len(y.unique()))

for ax, feat in zip(axes.flatten(), FEATURES):
    df.boxplot(column=feat, by=TARGET, ax=ax, vert=False,
               patch_artist=True, notch=False,
               boxprops=dict(facecolor="#4C72B0", alpha=0.5),
               medianprops=dict(color="red"))
    ax.set_title(feat, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=5)
    plt.sca(ax)
    plt.title(feat)
    plt.gcf().text(0, 0, "")

plt.suptitle("Feature Distributions (boxplot per crop)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_feature_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: 01_feature_distributions.png")

# Correlation heatmap
fig, ax = plt.subplots(figsize=(7, 5))
corr = df[FEATURES].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
            linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: 02_correlation_heatmap.png")

# Class distribution
fig, ax = plt.subplots(figsize=(12, 5))
crop_counts = y.value_counts()
bars = ax.barh(crop_counts.index, crop_counts.values,
               color=sns.color_palette("viridis", len(crop_counts)))
ax.set_xlabel("Number of samples")
ax.set_title("Class Distribution — Crops", fontweight="bold", fontsize=13)
ax.bar_label(bars, padding=3, fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_class_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: 03_class_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. LABEL ENCODING & TRAIN/TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)

print(f"\n🏷️  Classes ({len(le.classes_)}): {list(le.classes_)[:10]} ...")

# Use stratified split with larger test set for better overfitting detection
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
)
print(f"\n📉 Train/Test Split:")
print(f"   Train: {X_train.shape[0]} ({100*X_train.shape[0]/len(X):.1f}%) | Test: {X_test.shape[0]} ({100*X_test.shape[0]/len(X):.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN RANDOM FOREST
# ─────────────────────────────────────────────────────────────────────────────
print("\n🌲 Training Random Forest Classifier...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
print("✓ Training completed.")

# ─────────────────────────────────────────────────────────────────────────────
# 5. OVERFITTING DIAGNOSTIC #1: TRAIN vs TEST ACCURACY GAP
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("🔍 OVERFITTING DIAGNOSTIC #1: TRAIN vs TEST ACCURACY")
print("="*70)

train_acc = rf.score(X_train, y_train)
test_acc = rf.score(X_test, y_test)
accuracy_gap = train_acc - test_acc

print(f"\n   Train Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"   Test Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"   Gap:            {accuracy_gap:.4f} ({accuracy_gap*100:.2f}%)")

if accuracy_gap > 0.15:
    print(f"   ⚠️  WARNING: Large train-test gap! Possible overfitting detected.")
    print(f"      Gap > 15% suggests model memorizing training data.")
elif accuracy_gap > 0.08:
    print(f"   ⚠️  CAUTION: Moderate train-test gap.")
    print(f"      Model generalizes reasonably but could be improved.")
else:
    print(f"   ✓ Low train-test gap (<8%). Model generalizes well.")

# ─────────────────────────────────────────────────────────────────────────────
# 6. OVERFITTING DIAGNOSTIC #2: K-FOLD CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("🔍 OVERFITTING DIAGNOSTIC #2: K-FOLD CROSS-VALIDATION")
print("="*70)

print(f"\n   Running Stratified 5-Fold Cross-Validation...")
cv_scores = cross_val_score(rf, X, y_enc, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                             scoring="accuracy", n_jobs=-1)
print(f"   ✓ Fold Accuracies: {[f'{s:.4f}' for s in cv_scores]}")
print(f"   ✓ Mean CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Repeated stratified k-fold for more robust estimate
print(f"\n   Running Repeated Stratified 5-Fold (10 repeats)...")
from sklearn.model_selection import RepeatedStratifiedKFold
repeated_cv = cross_val_score(rf, X, y_enc, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42),
                               scoring="accuracy", n_jobs=-1)
print(f"   ✓ Repeated CV Mean: {repeated_cv.mean():.4f} ± {repeated_cv.std():.4f}")
print(f"   ✓ Min: {repeated_cv.min():.4f} | Max: {repeated_cv.max():.4f}")

if repeated_cv.std() > 0.05:
    print(f"   ⚠️  High std deviation suggests unstable predictions")
    print(f"      Model may be sensitive to training data splits")
else:
    print(f"   ✓ Low std deviation suggests stable predictions")

# ─────────────────────────────────────────────────────────────────────────────
# 7. OVERFITTING DIAGNOSTIC #3: LEARNING CURVES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("🔍 OVERFITTING DIAGNOSTIC #3: LEARNING CURVES")
print("="*70)
print("   Generating learning curves (this may take 1-2 minutes)...")

train_sizes, train_scores, val_scores = learning_curve(
    rf, X_train, y_train,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10),
    verbose=0
)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

# Plot learning curves
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(train_sizes, train_mean, 'o-', color='r', label='Training Score')
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='r')
ax.plot(train_sizes, val_mean, 'o-', color='g', label='Validation Score')
ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='g')

ax.set_xlabel('Training Set Size', fontsize=11)
ax.set_ylabel('Accuracy', fontsize=11)
ax.set_title('Learning Curves (Overfitting Detection)', fontweight='bold', fontsize=12)
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(ANALYSIS_DIR, "learning_curves.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: learning_curves.png")

# Analyze learning curve
final_gap = train_mean[-1] - val_mean[-1]
print(f"\n   Final Training Score: {train_mean[-1]:.4f}")
print(f"   Final Validation Score: {val_mean[-1]:.4f}")
print(f"   Final Gap: {final_gap:.4f}")

if final_gap > 0.10:
    print(f"   ⚠️  HIGH OVERFITTING: Large gap detected")
    print(f"      Consider: regularization, feature selection, or simpler model")
elif final_gap > 0.05:
    print(f"   ⚠️  MODERATE OVERFITTING: Noticeable gap")
else:
    print(f"   ✓ LOW OVERFITTING: Good generalization")

# Convergence check
if val_mean[-1] < val_mean[-2]:
    print(f"   ✓ Validation score improving (not converged yet)")
else:
    print(f"   ✓ Validation score converged or plateau")

# ─────────────────────────────────────────────────────────────────────────────
# 8. OVERFITTING DIAGNOSTIC #4: VALIDATION CURVES (Hyperparameter Tuning)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("🔍 OVERFITTING DIAGNOSTIC #4: VALIDATION CURVES")
print("="*70)
print("   Testing different max_depth values...")

param_range = np.arange(3, 35, 3)
train_scores_depth, val_scores_depth = validation_curve(
    RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    X_train, y_train,
    param_name="max_depth",
    param_range=param_range,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

train_mean_depth = np.mean(train_scores_depth, axis=1)
val_mean_depth = np.mean(val_scores_depth, axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(param_range, train_mean_depth, 'o-', color='r', label='Training Score')
ax.plot(param_range, val_mean_depth, 'o-', color='g', label='Validation Score')
ax.set_xlabel('max_depth Parameter', fontsize=11)
ax.set_ylabel('Accuracy', fontsize=11)
ax.set_title('Validation Curve: max_depth (Regularization)', fontweight='bold', fontsize=12)
ax.legend(loc='best')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(ANALYSIS_DIR, "validation_curve_depth.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: validation_curve_depth.png")

optimal_depth_idx = np.argmax(val_mean_depth)
optimal_depth = param_range[optimal_depth_idx]
print(f"\n   Optimal max_depth: {optimal_depth}")
print(f"   Gap at optimal: {train_mean_depth[optimal_depth_idx] - val_mean_depth[optimal_depth_idx]:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. OVERFITTING DIAGNOSTIC #5: PERMUTATION IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("🔍 OVERFITTING DIAGNOSTIC #5: FEATURE IMPORTANCE STABILITY")
print("="*70)
print("   Computing permutation importance (robust to overfitting)...")

# MDI (Mean Decrease in Impurity) - can be biased with overfitting
mdi = rf.feature_importances_

# Permutation importance - more robust
perm_importance = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)

importance_df = pd.DataFrame({
    'Feature': FEATURES,
    'MDI': mdi,
    'Permutation': perm_importance.importances_mean,
    'Perm_Std': perm_importance.importances_std
}).sort_values('Permutation', ascending=False)

print(f"\n   Feature Importance Comparison:")
print(importance_df.to_string(index=False))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# MDI
importance_df_mdi = importance_df.sort_values('MDI')
ax1.barh(importance_df_mdi['Feature'], importance_df_mdi['MDI'], color='#3498db')
ax1.set_title('Mean Decrease in Impurity (MDI)', fontweight='bold')
ax1.set_xlabel('Importance')

# Permutation
importance_df_perm = importance_df.sort_values('Permutation')
ax2.barh(importance_df_perm['Feature'], importance_df_perm['Permutation'], 
         xerr=importance_df_perm['Perm_Std'], color='#2ecc71', capsize=5)
ax2.set_title('Permutation Importance (More Robust)', fontweight='bold')
ax2.set_xlabel('Importance')

plt.tight_layout()
plt.savefig(os.path.join(ANALYSIS_DIR, "importance_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: importance_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# 10. STANDARD EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("📈 STANDARD EVALUATION METRICS")
print("="*70)

y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n   Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")

# Classification report
report = classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0)
print("\n📋 Classification Report (Top 10 classes):")
print(report[:1000])  # Print truncated

# Save all reports
report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
with open(report_path, "w") as f:
    f.write("="*70 + "\n")
    f.write("OVERFITTING ANALYSIS REPORT\n")
    f.write("="*70 + "\n\n")
    
    f.write("TRAINING vs TEST ACCURACY:\n")
    f.write(f"  Train Accuracy: {train_acc:.4f}\n")
    f.write(f"  Test Accuracy:  {test_acc:.4f}\n")
    f.write(f"  Gap:            {accuracy_gap:.4f}\n\n")
    
    f.write("CROSS-VALIDATION RESULTS:\n")
    f.write(f"  5-Fold CV:      {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")
    f.write(f"  Repeated 5-Fold: {repeated_cv.mean():.4f} ± {repeated_cv.std():.4f}\n\n")
    
    f.write("LEARNING CURVE ANALYSIS:\n")
    f.write(f"  Final Training Score: {train_mean[-1]:.4f}\n")
    f.write(f"  Final Validation Score: {val_mean[-1]:.4f}\n")
    f.write(f"  Final Gap: {final_gap:.4f}\n\n")
    
    f.write("FULL CLASSIFICATION REPORT:\n")
    f.write(report)

print(f"\n✓ Full report saved: {report_path}")

# ─────────────────────────────────────────────────────────────────────────────
# 11. SUMMARY & RECOMMENDATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("📝 OVERFITTING SUMMARY & RECOMMENDATIONS")
print("="*70)

overfitting_score = 0
recommendations = []

# Check 1: Train-test gap
if accuracy_gap > 0.15:
    overfitting_score += 3
    recommendations.append("❌ LARGE train-test accuracy gap (>15%)")
elif accuracy_gap > 0.08:
    overfitting_score += 1
    recommendations.append("⚠️  MODERATE train-test accuracy gap (8-15%)")
else:
    recommendations.append("✓ LOW train-test accuracy gap (<8%)")

# Check 2: CV stability
if repeated_cv.std() > 0.05:
    overfitting_score += 2
    recommendations.append("❌ LOW cross-validation stability (std > 0.05)")
else:
    recommendations.append("✓ GOOD cross-validation stability")

# Check 3: Learning gap
if final_gap > 0.10:
    overfitting_score += 2
    recommendations.append("❌ HIGH learning curve gap (>10%)")
elif final_gap > 0.05:
    overfitting_score += 1
    recommendations.append("⚠️  MODERATE learning curve gap (5-10%)")
else:
    recommendations.append("✓ LOW learning curve gap (<5%)")

print(f"\nOverfitting Risk Score: {overfitting_score}/7")
if overfitting_score >= 5:
    print("⚠️  HIGH RISK of overfitting")
elif overfitting_score >= 2:
    print("⚠️  MODERATE risk of overfitting")
else:
    print("✓ LOW risk of overfitting")

print("\n🎯 Diagnostics:")
for rec in recommendations:
    print(f"   {rec}")

print("\n💡 Suggested Improvements:")
if overfitting_score >= 2:
    print("   1. Increase max_depth regularization (test values 10-20)")
    print("   2. Increase min_samples_leaf (test values 2-5)")
    print("   3. Reduce n_estimators to reduce model complexity")
    print("   4. Use permutation importance for feature selection")
    print("   5. Collect more diverse training data")
else:
    print("   ✓ Model shows good generalization!")
    print("   ✓ Consider model deployment with cross-validation monitoring")

print("\n" + "="*70)
print("✓ Analysis Complete!")
print("="*70)
print(f"📁 Outputs saved to: {OUTPUT_DIR}")
print(f"📊 Analysis saved to: {ANALYSIS_DIR}")
print("="*70)

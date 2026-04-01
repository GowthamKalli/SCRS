"""
Crop Prediction — Random Forest Pipeline (Google Colab Version)
Features : N, P, K, pH, rainfall, temperature
Target   : Crop (40 classes)

This script is optimized for Google Colab with Google Drive integration.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
import joblib
import json
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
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
    # Mount Google Drive
    drive.mount('/content/drive')
    print("✓ Google Drive mounted at /content/drive")

# ─────────────────────────────────────────────────────────────────────────────
# DIRECTORY CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
if IN_COLAB:
    # Use Google Drive paths in Colab
    BASE_DIR = "/content/drive/My Drive/SCRS"
    DATA_FILE = os.path.join(BASE_DIR, "combined.csv")
else:
    # Local paths for testing
    BASE_DIR = r"D:\SCRS"
    DATA_FILE = os.path.join(BASE_DIR, "combined.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(CHECKPOINT_DIR, "rf_model.joblib")
LE_PATH = os.path.join(CHECKPOINT_DIR, "label_encoder.joblib")
METADATA_PATH = os.path.join(CHECKPOINT_DIR, "metadata.json")

print(f"\n{'='*70}")
print(f"  📁 Base Directory: {BASE_DIR}")
print(f"  📁 Output Directory: {OUTPUT_DIR}")
print(f"  📁 Checkpoint Directory: {CHECKPOINT_DIR}")
print(f"{'='*70}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("📥 Loading dataset...")
try:
    df = pd.read_csv(DATA_FILE)
    print(f"✓ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")
    print(df.head())
    print("\nNull values:\n", df.isnull().sum())
except FileNotFoundError:
    print(f"❌ ERROR: Could not find {DATA_FILE}")
    print("   Make sure 'combined.csv' is in your Google Drive/SCRS folder")
    raise

FEATURES = ["N", "P", "K", "pH", "rainfall", "temperature"]
TARGET = "Crop"

X = df[FEATURES]
y = df[TARGET]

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
# 3. LABEL ENCODE TARGET & CHECK FOR CHECKPOINT
# ─────────────────────────────────────────────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f"\n🏷️  Classes ({len(le.classes_)}): {list(le.classes_)[:10]} ...")

# Check if model checkpoint exists
model_exists = os.path.exists(MODEL_PATH) and os.path.exists(LE_PATH)
if model_exists:
    print("\n" + "="*70)
    print("✓ Checkpoint found! Loading pre-trained model...")
    print("="*70)
    try:
        rf = joblib.load(MODEL_PATH)
        le = joblib.load(LE_PATH)
        with open(METADATA_PATH, 'r') as f:
            metadata = json.load(f)
        print(f"✓ Model loaded successfully")
        print(f"  • Training date: {metadata['training_date']}")
        print(f"  • Test Accuracy: {metadata['test_accuracy']:.4f}")
        print(f"  • 5-Fold CV: {metadata['cv_mean']:.4f} ± {metadata['cv_std']:.4f}")
        print(f"  • Classes: {len(le.classes_)}")
        model_exists = True
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        print("  Will train a new model...")
        model_exists = False
else:
    print("\n⚠️  No checkpoint found. Will train a new model.")
    model_exists = False

# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT (stratified)
# ─────────────────────────────────────────────────────────────────────────────
if not model_exists:
    print("\n📉 Creating train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    print(f"  • Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # ─────────────────────────────────────────────────────────────────────────
    # 5. TRAIN RANDOM FOREST
    # ─────────────────────────────────────────────────────────────────────────
    print("\n🌲 Training Random Forest Classifier...")
    print("   (This may take a few minutes...)")
    
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,          # grow full trees
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",     # standard for classification
        class_weight="balanced", # handles class imbalance
        random_state=42,
        n_jobs=-1,
        verbose=1  # Show progress in Colab
    )
    rf.fit(X_train, y_train)
    print("✓ Training completed.")

    # ─────────────────────────────────────────────────────────────────────────
    # SAVE CHECKPOINT
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n💾 Saving checkpoint to: {CHECKPOINT_DIR}")
    joblib.dump(rf, MODEL_PATH)
    joblib.dump(le, LE_PATH)
    print(f"✓ Model saved: rf_model.joblib")
    print(f"✓ Label encoder saved: label_encoder.joblib")
else:
    # Load train/test for evaluation only
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

# ─────────────────────────────────────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n📈 Evaluating model...")
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✓ Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")

# Cross-validation (5-fold stratified)
print("   Running 5-Fold Cross-Validation...")
cv_scores = cross_val_score(rf, X, y_enc, cv=5, scoring="accuracy",
                             n_jobs=-1, verbose=1)
print(f"✓ 5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Classification report
report = classification_report(y_test, y_pred, target_names=le.classes_)
print("\n📋 Classification Report:")
print(report)

# Save report to file
report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
with open(report_path, "w") as f:
    f.write(f"Test Accuracy: {acc:.4f}\n")
    f.write(f"5-Fold CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n\n")
    f.write(report)
print(f"✓ Report saved: classification_report.txt")

# Save metadata for checkpoint
if not model_exists:
    metadata = {
        "training_date": datetime.now().isoformat(),
        "test_accuracy": float(acc),
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "n_estimators": 200,
        "n_classes": len(le.classes_),
        "n_features": len(FEATURES),
        "features": FEATURES
    }
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved: metadata.json")

# ─────────────────────────────────────────────────────────────────────────────
# 7. CONFUSION MATRIX (top 15 most frequent crops for readability)
# ─────────────────────────────────────────────────────────────────────────────
print("\n📊 Generating confusion matrix...")
top15_crops = df[TARGET].value_counts().head(15).index.tolist()
top15_enc = le.transform(top15_crops)

mask = np.isin(y_test, top15_enc)
cm = confusion_matrix(y_test[mask], y_pred[mask], labels=top15_enc)

fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=top15_crops, yticklabels=top15_crops)
ax.set_title("Confusion Matrix — Top 15 Crops", fontweight="bold", fontsize=13)
ax.set_xlabel("Predicted", fontsize=11)
ax.set_ylabel("Actual", fontsize=11)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: 04_confusion_matrix.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n📊 Plotting feature importance...")
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(importances.index, importances.values,
               color=["#e74c3c" if v == importances.max() else "#3498db"
                      for v in importances.values])
ax.set_title("Feature Importances (MDI)", fontweight="bold", fontsize=13)
ax.set_xlabel("Mean Decrease in Impurity")
for i, (idx, val) in enumerate(importances.items()):
    ax.text(val + 0.001, i, f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_feature_importance.png"), dpi=150, bbox_inches="tight")
plt.close()
print("✓ Saved: 05_feature_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9. PREDICTION FUNCTION (demo)
# ─────────────────────────────────────────────────────────────────────────────
def predict_crop(N, P, K, pH, rainfall, temperature, top_k=3):
    """Return top-k predicted crops with probabilities."""
    sample = pd.DataFrame([[N, P, K, pH, rainfall, temperature]], columns=FEATURES)
    probs = rf.predict_proba(sample)[0]
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [(le.classes_[i], round(probs[i]*100, 2)) for i in top_idx]

# Example prediction
print("\n🌾 Example Crop Predictions")
print("   Input: N=90, P=42, K=43, pH=6.5, rainfall=202, temperature=25")
sample_preds = predict_crop(N=90, P=42, K=43, pH=6.5, rainfall=202, temperature=25)
for crop, prob in sample_preds:
    print(f"   • {crop}: {prob}%")

# ─────────────────────────────────────────────────────────────────────────────
# COMPLETED
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("✓ Pipeline completed successfully!")
print("="*70)
print(f"📁 Outputs saved to: {OUTPUT_DIR}")
print(f"💾 Checkpoint saved to: {CHECKPOINT_DIR}")
if IN_COLAB:
    print("\n📌 In Colab, files are saved to your Google Drive automatically.")
    print("   You can download them or work with them in subsequent cells.")
else:
    print("\n📌 To resume from checkpoint next time, simply run this script again.")
print("="*70)

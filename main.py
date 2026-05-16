import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.utils import resample
from modules.cleaner import clean_text

#Load Dataset
print("=" * 55)
print(" HireIQ - Training Pipeline")
print("=" * 55)

df = pd.read_csv('data/Resume.csv')
print(f"\n Dataset loaded: {df.shape[0]} rows")

#clean & prepare
df['Role'] = df['Role'].str.strip().str.title()
df['Decision'] = df['Decision'].str.strip().str.lower()
df = df[['Role', 'Resume', 'Decision']].dropna()
print("Cleaning text...")
df['Resume_clean'] = df['Resume'].apply(clean_text) 

counts = df['Role'].value_counts()
valid_roles = counts[counts >= 50].index
df = df[df['Role'].isin(valid_roles)]
print(f" Roles: {df['Role'].nunique()} | Samples: {len(df)}")

#splitting data (Training & Testing)
X = df['Resume_clean']
y = df['Role']

X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print(f"Raw split - Train: {len(X_train_raw)} | Test: {len(X_test_raw)}")

train_df = pd.DataFrame({'text' : X_train_raw, 'role': y_train_raw})
balanced = []
max_samples = 50

for role in train_df['role'].unique():
    role_df = train_df[train_df['role'] == role]
    role_df = resample(
        role_df,
        n_samples=max_samples,
        replace=len(role_df) < max_samples,
        random_state=42
    )
    balanced.append(role_df)
train_balanced = pd.concat(balanced).sample(frac=1, random_state=42)
X_train = train_balanced['text']
y_train = train_balanced['role']

X_test = X_test_raw
y_test = y_test_raw
print(f"Balanced train: {len(X_train)} | Real test: {len(X_test)}")

print("\n Vectorizing...")
vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1, 2),
    max_df=0.50,
    min_df=8,
    sublinear_tf=True,
    max_features=5000,
    strip_accents='unicode'
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print(f"Train matrix : {X_train_vec.shape}")
print(f"Test matrix : {X_test_vec.shape}")
print("\n Training model...")

svc = LinearSVC(class_weight='balanced', C=0.01, max_iter=5000)
model = CalibratedClassifierCV(svc, cv=3, method='sigmoid')
model.fit(X_train_vec, y_train)
print("Model trained")

#cross validation
print("\n Running cross validation...")
X_all_vec = vectorizer.transform(X)
svc_cv = LinearSVC(class_weight='balanced', C=1.0, max_iter=3000)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(svc_cv, X_all_vec, y, cv=skf, scoring='accuracy', n_jobs=-1)
print(f" 5-Fold CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f" Folds: {[round(s,3) for s in cv_scores]}")

#evaluation
print("\n Evaluation")
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)

print(f"\n Test Accuracy : {acc*100:.2f}%")
print(f"\n{classification_report(y_test, y_pred)}")

#saving the model
os.makedirs('model', exist_ok=True)

joblib.dump(model,      'models/resume_model.pkl')
joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')

with open('models/model_metadata.txt', 'w') as f:
    f.write(f"Model       : CalibratedClassifierCV(LinearSVC)\n")
    f.write(f"Accuracy    : {acc:.4f}\n")
    f.write(f"CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")
    f.write(f"Roles       : {df['Role'].nunique()}\n")
    f.write(f"Train size  : {len(X_train)}\n")
    f.write(f"Test size   : {len(X_test)}\n")
    f.write(f"Vocabulary  : {len(vectorizer.vocabulary_)}\n")
    f.write(f"Classes     : {', '.join(model.classes_)}\n")

print("\n Saved: models/resume_model.pkl")
print("✓ Saved: models/tfidf_vectorizer.pkl")
print("✓ Saved: models/model_metadata.txt")

#plot

fig, ax = plt.subplots(figsize=(18, 14))
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
disp = ConfusionMatrixDisplay(cm, display_labels=model.classes_)
disp.plot(ax=ax, xticks_rotation=90, colorbar=True, cmap='Blues')
ax.set_title("Confusion Matrix — HireIQ", fontsize=14)
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=150)
plt.close()

report = classification_report(y_test, y_pred, output_dict=True)
roles_r = [k for k in report if k not in ['accuracy','macro avg','weighted avg']]
f1s     = [report[k]['f1-score'] for k in roles_r]
colors   = ['#2dd4a0' if f >= 0.8 else '#c9a84c' if f >= 0.6 else '#f75f5f' for f in f1s]

fig, ax = plt.subplots(figsize=(10, 10))
ax.barh(roles_r, f1s, color=colors, edgecolor='none')
ax.set_xlabel("F1 Score")
ax.set_title("F1 Score per Role — HireIQ")
ax.axvline(x=0.8, color='gray', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("models/f1_per_role.png", dpi=150)
plt.close()

print(" Saved: models/confusion_matrix.png")
print(" Saved: models/f1_per_role.png")

print("\n" + "="*55)
print(f"  ✅ Training Complete! Accuracy: {acc*100:.2f}%")
print("="*55)
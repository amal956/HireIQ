# ─────────────────────────────────────────────
# HireIQ — CLI Predictor
# ─────────────────────────────────────────────

import joblib
import PyPDF2
import numpy as np
import re

from modules.cleaner   import clean_text
from modules.extractor import (extract_skills_flat, extract_experience_years,
                                extract_education, detect_bias)
from modules.matcher   import compute_jd_match, skill_gap_analysis

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
model      = joblib.load("models/resume_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def extract_text_from_pdf(path):
    text = ""
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

def predict(resume_text, jd_text=""):
    cleaned = clean_text(resume_text)
    vector  = vectorizer.transform([cleaned])

    # ── Prediction
    prediction = model.predict(vector)[0]

    # ── Top 3 probabilities
    probs    = model.predict_proba(vector)[0]
    top3_idx = probs.argsort()[-3:][::-1]
    top3     = [(model.classes_[i], probs[i] * 100) for i in top3_idx]

    # ── Skills
    skills = extract_skills_flat(resume_text)
    exp    = extract_experience_years(resume_text)
    edu    = extract_education(resume_text)
    bias   = detect_bias(resume_text)

    # ── JD Match
    jd_score = compute_jd_match(resume_text, jd_text) if jd_text else None
    matched, missing, _, skill_pct = (
        skill_gap_analysis(resume_text, jd_text)
        if jd_text else ([], [], [], 0)
    )

    # ─────────────────────────────────────────
    # DISPLAY
    # ─────────────────────────────────────────
    print("\n" + "═" * 52)
    print("   HireIQ — Resume Analysis Result")
    print("═" * 52)

    print(f"\n  📌 Predicted Role  : {prediction}")
    print(f"  🎓 Education       : {edu}")
    print(f"  📅 Experience      : {f'{exp} years' if exp else 'Not detected'}")

    print(f"\n  🏆 Top 3 Matches:")
    for i, (label, prob) in enumerate(top3, 1):
        bar = "█" * int(prob / 5)
        print(f"     {i}. {label:<35} {prob:5.1f}%  {bar}")

    print(f"\n  🛠  Skills Found ({len(skills)}):")
    if skills:
        print(f"     {', '.join(skills)}")
    else:
        print("     None detected")

    if jd_text:
        print(f"\n  📋 JD Match Score  : {jd_score:.1f}%")
        print(f"  ✅ Matched Skills  : {', '.join(matched) if matched else 'None'}")
        print(f"  ❌ Missing Skills  : {', '.join(missing) if missing else 'None'}")
        print(f"  📊 Skill Coverage  : {skill_pct:.1f}%")

    if bias:
        print(f"\n  ⚠️  Bias Flags:")
        for flag in bias:
            print(f"     - {flag}")
    else:
        print(f"\n  ✅ No bias indicators detected")

    print("\n" + "═" * 52)

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
print("\n  ╔══════════════════════════════╗")
print("  ║   HireIQ CLI Predictor       ║")
print("  ╚══════════════════════════════╝")

print("\n  Input Method:")
print("  1. Paste Text")
print("  2. Upload PDF")
choice = input("\n  Choose (1/2): ").strip()

if choice == '1':
    print("\n  Paste resume text (press Enter twice when done):")
    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)
    resume_text = " ".join(lines)

elif choice == '2':
    path        = input("\n  Enter PDF path: ").strip().replace("'","").replace('"','')
    resume_text = extract_text_from_pdf(path)
    print(f"  ✓ Extracted {len(resume_text.split())} words")

else:
    print("  Invalid choice.")
    exit()

# Optional JD
print("\n  Paste Job Description for JD matching (or press Enter to skip):")
jd_lines = []
while True:
    line = input()
    if line == "":
        break
    jd_lines.append(line)
jd_text = " ".join(jd_lines)

if resume_text.strip():
    predict(resume_text, jd_text)
else:
    print("  No text found.")
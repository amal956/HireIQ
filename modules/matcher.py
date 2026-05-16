from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from modules.extractor import extract_skills_flat


def compute_jd_match(resume_text, jd_text):
    if not jd_text or not jd_text.strip():
        return 0.0
    try:
        tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        matrix = tfidf.fit_transform([resume_text, jd_text])
        score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return round(float(score) * 100, 1)
    except:
        return 0.0


def skill_gap_analysis(resume_text, jd_text):
    resume_skills = set(extract_skills_flat(resume_text))
    jd_skills     = set(extract_skills_flat(jd_text))

    matched = list(resume_skills & jd_skills)
    missing = list(jd_skills - resume_skills)
    extra   = list(resume_skills - jd_skills)

    match_pct = (
        len(matched) / len(jd_skills) * 100
        if jd_skills else 0
    )
    return matched, missing, extra, round(match_pct, 1)


def compute_overall_score(jd_score, skill_pct, exp_years, education, has_jd=False):
    edu_map = {
        "PhD": 100, "Masters": 80,
        "Bachelors": 65, "Diploma": 45, "Not Detected": 20
    }
    edu_val = edu_map.get(education, 20)
    exp_val = min((exp_years or 0) * 10, 100)
    if has_jd:
        overall = (
            (jd_score * 0.45) +
            (skill_pct * 0.35) +
            (exp_val *  0.10) +
            (edu_val *  0.10)
        )
    else:
        overall = (
            (skill_pct * 0.50) +
            (exp_val * 0.25) +
            (edu_val * 0.25)
        )
    return round(overall, 1)
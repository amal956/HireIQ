import re

SKILL_TAXONOMY = {
    "Programming": ["python", "java", "javascript", "typescript", "c++",
                    "c#", "r", "scala", "go", "kotlin", "swift", "php", "ruby"],
    "ML & AI": ["machine learning", "deep learning", "nlp", "computer vision",
                "tensorflow", "pytorch", "keras", "scikit-learn", "xgboost",
                "transformers", "bert", "llm", "langchain"],
    "Data": ["pandas", "numpy", "sql", "spark", "hadoop", "tableau",
             "power bi", "excel", "data analysis", "etl", "dbt"],
    "Cloud & DevOps": ["aws", "azure", "gcp", "docker", "kubernetes",
                       "terraform", "ci/cd", "jenkins", "linux", "git"],
    "Web & Mobile": ["react", "angular", "vue", "node.js", "django",
                     "flask", "fastapi", "spring", "html", "css",
                     "rest api", "graphql", "flutter"],
    "Databases": ["mysql", "postgresql", "mongodb", "redis",
                  "elasticsearch", "cassandra", "snowflake", "oracle"],
    "Soft Skills": ["leadership", "communication", "teamwork",
                    "agile", "scrum", "project management"],
}

ALL_SKILLS = [s for skills in SKILL_TAXONOMY.values() for s in skills]


def extract_skills(text):
    text_lower = text.lower()
    found = {}
    for category, skills in SKILL_TAXONOMY.items():
        matched = [
            s for s in skills
            if re.search(r'\b' + re.escape(s) + r'\b', text_lower)
        ]
        if matched:
            found[category] = matched
    return found


def extract_skills_flat(text):
    all_found = []
    for skills in extract_skills(text).values():
        all_found.extend(skills)
    return all_found


def extract_experience_years(text):
    patterns = [
        r'(\d+)\+?\s*years?\s*of\s*experience',
        r'experience\s*of\s*(\d+)\+?\s*years?',
        r'(\d+)\+?\s*years?\s*experience',
    ]
    for pat in patterns:
        match = re.search(pat, text.lower())
        if match:
            return int(match.group(1))
    return None


def extract_education(text):
    degrees = {
        "PhD":      ["ph.d", "phd", "doctorate"],
        "Masters":  ["master", "m.s.", "m.tech", "mba", "m.e."],
        "Bachelors":["bachelor", "b.s.", "b.tech", "b.e.", "b.sc"],
        "Diploma":  ["diploma", "associate"],
    }
    text_lower = text.lower()
    for degree, keywords in degrees.items():
        if any(kw in text_lower for kw in keywords):
            return degree
    return "Not Detected"


def extract_contact_info(text):
    email   = re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text)
    phone   = re.findall(r'[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]', text)
    linkedin= re.findall(r'linkedin\.com/in/[\w-]+', text.lower())
    github  = re.findall(r'github\.com/[\w-]+', text.lower())
    return {
        "email":    email[0]    if email    else None,
        "phone":    phone[0]    if phone    else None,
        "linkedin": linkedin[0] if linkedin else None,
        "github":   github[0]   if github   else None,
    }


def detect_bias(text):
    flags = []
    text_lower = text.lower()
    gendered = {
        "he ": "male pronoun",
        "she ": "female pronoun",
        "mr.": "male title",
        "mrs.": "female title"
    }
    for term, label in gendered.items():
        if term in text_lower:
            flags.append(f"Gendered term: '{term.strip()}' ({label})")
    birth_years = re.findall(r'\b(19[4-9]\d|200[0-5])\b', text)
    if birth_years:
        flags.append(f"Possible birth year: {birth_years[0]}")
    return flags
def resume_quality_score(text):
    """Score the resume itself on structure and completeness"""
    score  = 0
    checks = []

    # Contact info
    has_email = bool(re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text))
    has_phone = bool(re.findall(r'[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]', text))
    has_linkedin = 'linkedin' in text.lower()
    has_github   = 'github' in text.lower()

    if has_email:
        score += 10
        checks.append(("✅", "Email address found"))
    else:
        checks.append(("❌", "No email address detected"))

    if has_phone:
        score += 5
        checks.append(("✅", "Phone number found"))
    else:
        checks.append(("❌", "No phone number detected"))

    if has_linkedin:
        score += 8
        checks.append(("✅", "LinkedIn profile mentioned"))
    else:
        checks.append(("⚠️", "No LinkedIn profile found"))

    if has_github:
        score += 7
        checks.append(("✅", "GitHub profile mentioned"))
    else:
        checks.append(("⚠️", "No GitHub profile found"))

    # Word count
    word_count = len(text.split())
    if word_count >= 400:
        score += 15
        checks.append(("✅", f"Good length ({word_count} words)"))
    elif word_count >= 200:
        score += 8
        checks.append(("⚠️", f"Resume is short ({word_count} words) — consider expanding"))
    else:
        checks.append(("❌", f"Resume too short ({word_count} words)"))

    # Education
    edu = extract_education(text)
    if edu != "Not Detected":
        score += 10
        checks.append(("✅", f"Education detected: {edu}"))
    else:
        checks.append(("❌", "No education qualification detected"))

    # Experience
    exp = extract_experience_years(text)
    if exp:
        score += 10
        checks.append(("✅", f"Experience years mentioned: {exp} years"))
    else:
        checks.append(("⚠️", "Experience duration not clearly mentioned"))

    # Skills
    skills = extract_skills_flat(text)
    if len(skills) >= 8:
        score += 15
        checks.append(("✅", f"Strong skill set detected ({len(skills)} skills)"))
    elif len(skills) >= 4:
        score += 8
        checks.append(("⚠️", f"Moderate skills detected ({len(skills)} skills) — add more"))
    else:
        checks.append(("❌", f"Very few skills detected ({len(skills)}) — expand skills section"))

    # Measurable achievements
    achievement_keywords = [
        'improved', 'increased', 'reduced', 'achieved', 'delivered',
        'managed', 'led', 'built', 'developed', 'launched', 'optimized',
        '%', 'percent', 'million', 'thousand', 'team of'
    ]
    achievement_count = sum(1 for kw in achievement_keywords if kw in text.lower())
    if achievement_count >= 5:
        score += 10
        checks.append(("✅", "Strong measurable achievements found"))
    elif achievement_count >= 2:
        score += 5
        checks.append(("⚠️", "Some achievements found — add more metrics"))
    else:
        checks.append(("❌", "No measurable achievements detected — add numbers/metrics"))

    # Certifications
    cert_keywords = ['certified', 'certification', 'certificate', 'aws certified',
                     'google certified', 'microsoft certified', 'pmp', 'cpa']
    has_cert = any(kw in text.lower() for kw in cert_keywords)
    if has_cert:
        score += 10
        checks.append(("✅", "Certifications mentioned"))
    else:
        checks.append(("⚠️", "No certifications found — consider adding relevant ones"))

    return min(score, 100), checks


def explain_score(resume_text, jd_text, overall_score, jd_score,
                  skill_pct, matched, missing, exp, edu):
    """Generate human-readable explanation for why candidate scored the way they did"""
    reasons = []
    improvements = []

    # JD Match explanation
    if jd_text:
        if jd_score >= 75:
            reasons.append("✅ Resume closely matches the job description language and requirements")
        elif jd_score >= 50:
            reasons.append("⚠️ Resume partially matches the job description")
            improvements.append("Tailor resume keywords to better match the job description")
        else:
            reasons.append("❌ Resume does not closely match the job description")
            improvements.append("Rewrite resume to align with the specific job requirements")

    # Skills explanation
    if matched:
        reasons.append(f"✅ Has {len(matched)} required skills: {', '.join(matched[:4])}"
                       + (f" and {len(matched)-4} more" if len(matched) > 4 else ""))
    if missing:
        reasons.append(f"❌ Missing {len(missing)} required skills: {', '.join(missing[:4])}"
                       + (f" and {len(missing)-4} more" if len(missing) > 4 else ""))
        improvements.append(f"Develop missing skills: {', '.join(missing[:3])}")

    # Experience explanation
    if exp:
        if exp >= 5:
            reasons.append(f"✅ Strong experience level: {exp} years")
        elif exp >= 2:
            reasons.append(f"⚠️ Moderate experience: {exp} years")
        else:
            reasons.append(f"❌ Limited experience: {exp} year(s)")
            improvements.append("Gain more hands-on experience through projects or internships")
    else:
        reasons.append("⚠️ Experience duration not clearly stated in resume")
        improvements.append("Clearly mention years of experience in the resume")

    # Education explanation
    edu_rank = {"PhD": 4, "Masters": 3, "Bachelors": 2, "Diploma": 1, "Not Detected": 0}
    edu_val  = edu_rank.get(edu, 0)
    if edu_val >= 3:
        reasons.append(f"✅ Strong educational qualification: {edu}")
    elif edu_val == 2:
        reasons.append(f"✅ Adequate education: {edu}")
    elif edu_val == 1:
        reasons.append(f"⚠️ Basic qualification: {edu}")
    else:
        reasons.append("❌ Educational qualification not detected")
        improvements.append("Add educational qualifications to the resume")

    # Overall verdict
    if overall_score >= 75:
        verdict = "Strong candidate — highly recommended for interview"
        verdict_color = "#10b981"
    elif overall_score >= 55:
        verdict = "Moderate candidate — worth considering for review"
        verdict_color = "#f59e0b"
    else:
        verdict = "Weak match — does not meet core requirements"
        verdict_color = "#ef4444"

    return reasons, improvements, verdict, verdict_color
def extract_name(text):
    """Extract candidate name from resume text"""
    lines = [line.strip() for line in text.strip().split('\n') if line.strip()]
    
    # Common words that are NOT names
    skip_words = {
        'resume', 'curriculum', 'vitae', 'cv', 'profile', 'summary',
        'objective', 'experience', 'education', 'skills', 'contact',
        'email', 'phone', 'address', 'linkedin', 'github', 'portfolio',
        'references', 'certifications', 'achievements', 'projects'
    }
    
    for line in lines[:8]:  # Name is almost always in first 8 lines
        # Skip lines with emails, phones, URLs
        if any(x in line.lower() for x in ['@', 'http', 'www', 'linkedin', 'github', '+']):
            continue
        # Skip lines that are clearly not names
        if any(word in line.lower() for word in skip_words):
            continue
        # Skip lines that are too long or too short
        if len(line) < 3 or len(line) > 40:
            continue
        # Skip lines with numbers
        if any(char.isdigit() for char in line):
            continue
        # Skip lines that are all uppercase section headers
        if line.isupper() and len(line.split()) <= 2:
            continue
        # Name likely has 2-4 words and starts with capital
        words = line.split()
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w):
            return line
    
    return "Candidate"  
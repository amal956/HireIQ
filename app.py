# ─────────────────────────────────────────────
# HireIQ — HR Automation Dashboard
# ─────────────────────────────────────────────

import streamlit as st
import joblib
import PyPDF2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import json
import os
from collections import defaultdict
from datetime import datetime

from modules.cleaner   import clean_text
from modules.extractor import (extract_skills, extract_skills_flat,
                               extract_experience_years, extract_education,
                               extract_contact_info, detect_bias, resume_quality_score, explain_score,
                               extract_name)
from modules.matcher   import (compute_jd_match, skill_gap_analysis,
                                compute_overall_score)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="HireIQ — HR Automation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# PIPELINE STORAGE
# ─────────────────────────────────────────────
PIPELINE_FILE = "pipeline.json"

def load_pipeline():
    if os.path.exists(PIPELINE_FILE):
        with open(PIPELINE_FILE, "r") as f:
            return json.load(f)
    return []

def save_pipeline(data):
    with open(PIPELINE_FILE, "w") as f:
        json.dump(data, f, indent=2)

def add_to_pipeline(candidate: dict):
    pipeline = load_pipeline()
    existing = {(c['name'], c['role']) for c in pipeline}
    if (candidate['name'], candidate['role']) not in existing:
        pipeline.append(candidate)
        save_pipeline(pipeline)
        st.session_state['pipeline_data'] = pipeline
        return True
    return False

def update_status(idx, new_status):
    pipeline = load_pipeline()
    if 0 <= idx < len(pipeline):
        pipeline[idx]['status']  = new_status
        pipeline[idx]['updated'] = datetime.now().strftime("%Y-%m-%d %H:%M")
        save_pipeline(pipeline)
        st.session_state['pipeline_data'] = pipeline

def remove_candidate(idx):
    pipeline = load_pipeline()
    if 0 <= idx < len(pipeline):
        pipeline.pop(idx)
        save_pipeline(pipeline)
        st.session_state['pipeline_data'] = pipeline

# ─────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg:      #0d0d14;
    --card:    #13131e;
    --border:  rgba(139,92,246,0.2);
    --purple:  #8b5cf6;
    --purple2: #a78bfa;
    --green:   #10b981;
    --red:     #ef4444;
    --gold:    #f59e0b;
    --text:    #f1f5f9;
    --muted:   #64748b;
}
html, body, [class*="css"] { font-family:'Inter',sans-serif !important; color:var(--text); }
.stApp { background: var(--bg); }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding:1.5rem 2rem !important; max-width:1300px !important; }
[data-testid="stSidebar"] { display:none !important; }

.card  { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:1.4rem; margin-bottom:1rem; }
.stat  { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1.2rem; text-align:center; }
.stat-val   { font-size:2rem; font-weight:700; color:var(--purple2); line-height:1; }
.stat-label { font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:1.5px; margin-top:5px; }

.chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
.chip  { padding:3px 10px; border-radius:20px; font-size:0.76rem; font-weight:500; }
.chip-green { background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.3); color:#10b981; }
.chip-red   { background:rgba(239,68,68,0.1);   border:1px solid rgba(239,68,68,0.25); color:#ef4444; }
.chip-blue  { background:rgba(59,130,246,0.1);  border:1px solid rgba(59,130,246,0.25); color:#60a5fa; }

.prog-bg   { background:rgba(255,255,255,0.06); border-radius:4px; height:6px; overflow:hidden; margin-top:4px; }
.prog-fill { height:100%; border-radius:4px; }

.rank-row { display:flex; align-items:center; gap:12px; padding:12px 16px; background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:8px; }
.rank-row:hover { border-color:var(--purple); }

.pred-pill { display:inline-block; background:linear-gradient(135deg,rgba(139,92,246,0.2),rgba(139,92,246,0.05)); border:1px solid var(--purple); border-radius:30px; padding:10px 24px; font-size:1.1rem; font-weight:700; color:var(--purple2); }

.bias-ok   { background:rgba(16,185,129,0.08); border:1px solid rgba(16,185,129,0.25); border-radius:8px; padding:10px 14px; color:#10b981; font-size:0.84rem; margin-bottom:6px; }
.bias-warn { background:rgba(239,68,68,0.08);  border:1px solid rgba(239,68,68,0.25);  border-radius:8px; padding:10px 14px; color:#ef4444; font-size:0.84rem; margin-bottom:6px; }

.role-header { background:rgba(139,92,246,0.06); border:1px solid var(--border); border-radius:12px 12px 0 0; padding:0.9rem 1.2rem; margin-bottom:0; }
.cand-box    { background:var(--card); border:1px solid var(--border); border-top:none; border-radius:0 0 12px 12px; padding:0.5rem 0; margin-bottom:1.2rem; }

.stTextArea textarea { background:var(--card) !important; border:1px solid var(--border) !important; border-radius:10px !important; color:var(--text) !important; }
.stButton > button { background:linear-gradient(135deg,#8b5cf6,#6d28d9) !important; color:white !important; border:none !important; border-radius:10px !important; font-weight:600 !important; padding:0.55rem 1.4rem !important; }
.stButton > button:hover { opacity:0.85 !important; }
.stSelectbox > div > div { background:var(--card) !important; border:1px solid var(--border) !important; color:var(--text) !important; }
.stTabs [data-baseweb="tab"] { color:var(--muted) !important; background:transparent !important; }
.stTabs [aria-selected="true"] { color:var(--purple2) !important; border-bottom:2px solid var(--purple) !important; }
.stTabs [data-baseweb="tab-list"] { border-bottom:1px solid var(--border) !important; background:transparent !important; }
label { color:var(--muted) !important; font-size:0.78rem !important; text-transform:uppercase !important; letter-spacing:1px !important; }
::-webkit-scrollbar { width:5px; }
::-webkit-scrollbar-thumb { background:var(--muted); border-radius:3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        m = joblib.load("models/resume_model.pkl")
        v = joblib.load("models/tfidf_vectorizer.pkl")
        return m, v
    except:
        return None, None

model, vectorizer = load_model()

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def extract_pdf(file):
    reader = PyPDF2.PdfReader(file)
    return " ".join(p.extract_text() or "" for p in reader.pages)

def score_color(s):
    if s >= 75: return "#10b981"
    if s >= 50: return "#f59e0b"
    return "#ef4444"

def progress_bar(label, value, color=None):
    c = color or score_color(value)
    return f"""<div style='margin-bottom:10px'>
        <div style='display:flex;justify-content:space-between;margin-bottom:3px'>
            <span style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px'>{label}</span>
            <span style='font-size:0.78rem;color:{c};font-weight:600'>{value:.0f}%</span>
        </div>
        <div class='prog-bg'><div class='prog-fill' style='width:{value}%;background:{c}'></div></div>
    </div>"""

def chips_html(items, cls):
    if not items:
        return "<span style='color:#64748b;font-size:0.8rem'>None detected</span>"
    return "<div class='chips'>" + "".join(f"<span class='chip {cls}'>{i}</span>" for i in items) + "</div>"

def render_explainability(r, resume_text, jd_text):
    """Reusable explainability + quality score block"""

    quality_score  = r['quality']
    quality_checks = r['quality_checks']
    reasons        = r['reasons']
    improvements   = r['improvements']
    verdict        = r['verdict']
    verdict_color  = r['verdict_color']
    qc             = score_color(quality_score)

    # ── Resume Quality Score
    st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:1rem'>📄 Resume Quality Score</div>", unsafe_allow_html=True)

    q1, q2 = st.columns([1, 2], gap="large")
    with q1:
        st.markdown(f"""
        <div class='card' style='text-align:center;padding:2rem'>
            <div style='font-size:3.5rem;font-weight:800;color:{qc};line-height:1'>{quality_score}</div>
            <div style='font-size:1rem;color:#64748b;margin-top:4px'>/ 100</div>
            <div style='font-size:0.75rem;color:{qc};text-transform:uppercase;letter-spacing:2px;margin-top:8px'>
                {"Excellent" if quality_score>=80 else "Good" if quality_score>=60 else "Average" if quality_score>=40 else "Poor"}
            </div>
        </div>""", unsafe_allow_html=True)

    with q2:
        st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Checklist</div>", unsafe_allow_html=True)
        for emoji, message in quality_checks:
            color = "#10b981" if emoji=="✅" else "#f59e0b" if emoji=="⚠️" else "#ef4444"
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:8px;padding:6px 0;
                 border-bottom:1px solid rgba(139,92,246,0.08)'>
                <span>{emoji}</span>
                <span style='font-size:0.84rem;color:{color}'>{message}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Score Explainability
    st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:1rem'>🔍 Why This Score?</div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style='background:rgba(0,0,0,0.2);border:1px solid {verdict_color}44;
         border-left:3px solid {verdict_color};border-radius:10px;
         padding:0.8rem 1.2rem;margin-bottom:1rem'>
        <div style='font-weight:700;color:{verdict_color}'>{verdict}</div>
        <div style='color:#64748b;font-size:0.8rem;margin-top:3px'>Overall Score: {r['overall']:.0f}%</div>
    </div>""", unsafe_allow_html=True)

    e1, e2 = st.columns(2, gap="large")
    with e1:
        st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Score Breakdown</div>", unsafe_allow_html=True)
        for reason in reasons:
            color = "#10b981" if reason.startswith("✅") else "#f59e0b" if reason.startswith("⚠️") else "#ef4444"
            st.markdown(f"""
            <div style='padding:8px 12px;border-radius:8px;margin-bottom:6px;
                 background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06)'>
                <span style='font-size:0.84rem;color:{color}'>{reason}</span>
            </div>""", unsafe_allow_html=True)

    with e2:
        if improvements:
            st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>💡 How to Improve</div>", unsafe_allow_html=True)
            for tip in improvements:
                st.markdown(f"""
                <div style='padding:8px 12px;border-radius:8px;margin-bottom:6px;
                     background:rgba(245,158,11,0.05);border:1px solid rgba(245,158,11,0.15)'>
                    <span style='font-size:0.84rem;color:#f59e0b'>→ {tip}</span>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='padding:1rem;border-radius:8px;
                 background:rgba(16,185,129,0.05);border:1px solid rgba(16,185,129,0.15)'>
                <span style='font-size:0.84rem;color:#10b981'>✅ No major improvements needed — strong candidate!</span>
            </div>""", unsafe_allow_html=True)

def predict_resume(resume_text, jd_text=""):
    cleaned    = clean_text(resume_text)
    vec        = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    probs      = model.predict_proba(vec)[0]
    top3_idx   = probs.argsort()[-3:][::-1]
    top3       = [(model.classes_[i], float(probs[i])*100) for i in top3_idx]

    skills      = extract_skills(resume_text)
    name        = extract_name(resume_text)
    skills_flat = extract_skills_flat(resume_text)
    exp         = extract_experience_years(resume_text)
    edu         = extract_education(resume_text)
    contact     = extract_contact_info(resume_text)
    bias        = detect_bias(resume_text)

    jd_score = compute_jd_match(resume_text, jd_text) if jd_text else 0
    matched, missing, extra, skill_pct = (
        skill_gap_analysis(resume_text, jd_text)
        if jd_text else (skills_flat, [], [], 0)
    )
    overall = compute_overall_score(
        jd_score,
        skill_pct if jd_text else min(len(skills_flat)*5, 100),
        exp, edu,
        has_jd=bool(jd_text)
    )
    quality, quality_checks = resume_quality_score(resume_text)
    reasons, improvements, verdict, verdict_color = explain_score(
        resume_text, jd_text, overall, jd_score,
        skill_pct, matched, missing, exp, edu)
    return dict(prediction=prediction, top3=top3, skills=skills,
                name=name,skills_flat=skills_flat, exp=exp, edu=edu,
                contact=contact, bias=bias, jd_score=jd_score,
                matched=matched, missing=missing, extra=extra,
                skill_pct=skill_pct, overall=overall,
                quality=quality, quality_checks=quality_checks,
                reasons=reasons, improvements=improvements,
                verdict=verdict, verdict_color=verdict_color,
                )

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if 'page' not in st.session_state:
    st.session_state.page = "Analyze"
if 'pipeline_data' not in st.session_state:
    st.session_state['pipeline_data'] = load_pipeline()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
pipeline_count = len(st.session_state['pipeline_data'])

st.markdown(f"""
<div style='padding:1.5rem 0 1rem;border-bottom:1px solid rgba(139,92,246,0.2);margin-bottom:1.5rem'>
    <div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem'>
        <div>
            <h1 style='font-size:2.2rem;font-weight:800;color:#a78bfa;margin:0;line-height:1'>🧠 HireIQ</h1>
            <p style='color:#64748b;font-size:0.85rem;margin:4px 0 0;letter-spacing:1px;text-transform:uppercase'>
                AI-Powered HR Automation Platform
            </p>
        </div>
        <div style='display:flex;gap:8px;flex-wrap:wrap'>
            <span style='background:rgba(139,92,246,0.15);border:1px solid rgba(139,92,246,0.3);border-radius:20px;padding:4px 12px;font-size:0.72rem;color:#a78bfa;text-transform:uppercase;letter-spacing:1px'>● Live</span>
            <span style='background:rgba(139,92,246,0.15);border:1px solid rgba(139,92,246,0.3);border-radius:20px;padding:4px 12px;font-size:0.72rem;color:#a78bfa;text-transform:uppercase;letter-spacing:1px'>32 Job Roles</span>
            <span style='background:rgba(139,92,246,0.15);border:1px solid rgba(139,92,246,0.3);border-radius:20px;padding:4px 12px;font-size:0.72rem;color:#a78bfa;text-transform:uppercase;letter-spacing:1px'>10K+ Trained</span>
            <span style='background:rgba(16,185,129,0.15);border:1px solid rgba(16,185,129,0.3);border-radius:20px;padding:4px 12px;font-size:0.72rem;color:#10b981;text-transform:uppercase;letter-spacing:1px'>● Model Ready</span>
            <span style='background:rgba(139,92,246,0.15);border:1px solid rgba(139,92,246,0.3);border-radius:20px;padding:4px 12px;font-size:0.72rem;color:#a78bfa;text-transform:uppercase;letter-spacing:1px'>📋 Pipeline: {pipeline_count}</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TOP NAV
# ─────────────────────────────────────────────
nav1, nav2, nav3 = st.columns([1, 1, 5])
with nav1:
    if st.button("📊 Analyze", use_container_width=True):
        st.session_state.page = "Analyze"
        st.rerun()
with nav2:
    if st.button(f"📋 Pipeline ({pipeline_count})", use_container_width=True):
        st.session_state.page = "Pipeline"
        st.rerun()

st.markdown("<hr style='border-color:rgba(139,92,246,0.15);margin:0.8rem 0 1.5rem'>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# PAGE: PIPELINE
# ═══════════════════════════════════════════════════════════
if st.session_state.page == "Pipeline":

    pipeline = st.session_state['pipeline_data']

    st.markdown("<h2 style='font-size:1.4rem;font-weight:700;color:#a78bfa;margin-bottom:0.3rem'>📋 Candidate Pipeline</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b;font-size:0.85rem;margin-bottom:1.5rem'>Candidates grouped by role · Best match at top</p>", unsafe_allow_html=True)

    if not pipeline:
        st.markdown("""
        <div style='text-align:center;padding:4rem 2rem;background:#13131e;
             border:1px dashed rgba(139,92,246,0.3);border-radius:14px'>
            <div style='font-size:3rem;margin-bottom:1rem'>📭</div>
            <div style='font-size:1.1rem;color:#a78bfa;font-weight:600;margin-bottom:0.5rem'>No candidates yet</div>
            <div style='color:#64748b;font-size:0.85rem'>Analyze a resume and click Accept / Hold / Reject to add candidates here</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        accepted = [c for c in pipeline if c['status'] == 'Accepted']
        held     = [c for c in pipeline if c['status'] == 'Hold']
        rejected = [c for c in pipeline if c['status'] == 'Rejected']
        top_pick = max(pipeline, key=lambda c: c.get('overall', 0))

        # Stats
        s1, s2, s3, s4, s5 = st.columns(5)
        for col, (val, label, color) in zip([s1,s2,s3,s4,s5], [
            (len(pipeline),   "Total",    "#a78bfa"),
            (len(set(c['role'] for c in pipeline)), "Roles", "#a78bfa"),
            (len(accepted),   "Accepted", "#10b981"),
            (len(held),       "On Hold",  "#f59e0b"),
            (len(rejected),   "Rejected", "#ef4444"),
        ]):
            col.markdown(f"""
            <div class='stat'>
                <div class='stat-val' style='color:{color}'>{val}</div>
                <div class='stat-label'>{label}</div>
            </div>""", unsafe_allow_html=True)

        # Top pick banner
        st.markdown("<br>", unsafe_allow_html=True)
        tp_color = score_color(top_pick.get('overall', 0))
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,rgba(139,92,246,0.12),rgba(16,185,129,0.08));
             border:1px solid rgba(139,92,246,0.35);border-radius:14px;
             padding:1rem 1.4rem;margin-bottom:1.5rem;
             display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem'>
            <div>
                <div style='font-size:0.68rem;color:#a78bfa;text-transform:uppercase;letter-spacing:2px;margin-bottom:4px'>⭐ Overall Top Candidate</div>
                <div style='font-size:1.1rem;font-weight:700;color:#f1f5f9'>{top_pick['name']}</div>
                <div style='font-size:0.8rem;color:#64748b;margin-top:2px'>{top_pick['role']} · {top_pick.get('exp','?')} yr · {top_pick.get('edu','?')}</div>
            </div>
            <div style='text-align:right'>
                <div style='font-size:2rem;font-weight:800;color:{tp_color}'>{top_pick.get('overall',0):.0f}%</div>
                <div style='font-size:0.72rem;color:#64748b'>Overall Score</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Filters
        fc1, fc2, fc3 = st.columns([1, 1, 3])
        with fc1:
            filter_status = st.selectbox("Filter", ["All","Accepted","Hold","Rejected"])
        with fc2:
            sort_by = st.selectbox("Sort by", ["Overall Score","Name","Date Added"])
        with fc3:
            st.markdown("<div style='margin-top:1.6rem'>", unsafe_allow_html=True)
            df_export = pd.DataFrame([{
                "Name": c['name'], "Role": c['role'], "Status": c['status'],
                "Overall": c['overall'], "JD Match": c.get('jd_score',0),
                "Experience": c.get('exp','?'), "Education": c.get('edu','?'),
                "Email": c.get('email',''), "Date": c.get('added',''),
            } for c in pipeline])
            st.download_button("⬇️ Export Pipeline CSV", df_export.to_csv(index=False),
                               "hireiq_pipeline.csv", "text/csv")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        filtered = pipeline if filter_status == "All" else [c for c in pipeline if c['status'] == filter_status]

        def sort_candidates(candidates):
            if sort_by == "Overall Score":
                return sorted(candidates, key=lambda x: x.get('overall',0), reverse=True)
            elif sort_by == "Name":
                return sorted(candidates, key=lambda x: x.get('name',''))
            else:
                return sorted(candidates, key=lambda x: x.get('added',''), reverse=True)

        role_groups  = defaultdict(list)
        for c in filtered:
            role_groups[c['role']].append(c)

        sorted_roles = sorted(
            role_groups.keys(),
            key=lambda r: max(c.get('overall',0) for c in role_groups[r]),
            reverse=True
        )

        for role in sorted_roles:
            candidates = sort_candidates(role_groups[role])
            top_score  = candidates[0].get('overall',0) if candidates else 0
            ra = sum(1 for c in candidates if c['status']=='Accepted')
            rh = sum(1 for c in candidates if c['status']=='Hold')
            rr = sum(1 for c in candidates if c['status']=='Rejected')

            # Role header
            st.markdown(f"""
            <div class='role-header'>
                <div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px'>
                    <div style='display:flex;align-items:center;gap:10px'>
                        <span style='font-size:1rem;font-weight:700;color:#a78bfa'>💼 {role}</span>
                        <span style='background:rgba(139,92,246,0.15);border:1px solid rgba(139,92,246,0.3);border-radius:20px;padding:2px 10px;font-size:0.7rem;color:#a78bfa'>
                            {len(candidates)} candidate{'s' if len(candidates)>1 else ''}
                        </span>
                        <span style='font-size:0.72rem;color:{score_color(top_score)};font-weight:600'>Top: {top_score:.0f}%</span>
                    </div>
                    <div style='display:flex;gap:12px;font-size:0.72rem'>
                        <span style='color:#10b981'>✅ {ra}</span>
                        <span style='color:#f59e0b'>⏸ {rh}</span>
                        <span style='color:#ef4444'>❌ {rr}</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Candidates inside role
            for rank_in_role, c in enumerate(candidates):
                real_idx = next(
                    (i for i, p in enumerate(pipeline)
                     if p['name']==c['name'] and p['role']==c['role']), None
                )

                overall = c.get('overall', 0)
                jd_s    = c.get('jd_score', 0)
                sc      = score_color(overall)
                status  = c['status']
                s_color = "#10b981" if status=="Accepted" else "#f59e0b" if status=="Hold" else "#ef4444"
                s_emoji = "✅" if status=="Accepted" else "⏸" if status=="Hold" else "❌"
                rank_label = ["🥇","🥈","🥉"][rank_in_role] if rank_in_role < 3 else f"#{rank_in_role+1}"
                is_top  = rank_in_role == 0

                info_col, btn_col = st.columns([5, 2])

                with info_col:
                    # Using native Streamlit — no raw HTML inside columns
                    name_display = f"{rank_label} **{c['name']}**"
                    if is_top:
                        name_display += " 🏆"
                    st.markdown(
                        f"{name_display} &nbsp;<span style='color:{s_color};font-size:0.8rem;background:rgba(255,255,255,0.05);border:1px solid {s_color}55;border-radius:20px;padding:1px 8px'>{s_emoji} {status}</span>",
                        unsafe_allow_html=True
                    )
                    st.caption(f"📅 {c.get('exp','?')} yr  ·  🎓 {c.get('edu','?')}  ·  📧 {c.get('email','—')}")

                    bar1, bar2 = st.columns(2)
                    with bar1:
                        st.markdown(f"<div style='font-size:0.7rem;color:#64748b'>Overall: <b style='color:{sc}'>{overall:.0f}%</b></div>", unsafe_allow_html=True)
                        st.progress(min(int(overall), 100))
                    with bar2:
                        jdc = score_color(jd_s)
                        st.markdown(f"<div style='font-size:0.7rem;color:#64748b'>JD Match: <b style='color:{jdc}'>{jd_s:.0f}%</b></div>", unsafe_allow_html=True)
                        st.progress(min(int(jd_s), 100))

                with btn_col:
                    st.markdown("<div style='padding-top:0.4rem'>", unsafe_allow_html=True)
                    if real_idx is not None:
                        b1, b2, b3, b4 = st.columns(4)
                        with b1:
                            if st.button("✅", key=f"acc_{real_idx}", help="Accept"):
                                update_status(real_idx, "Accepted")
                                st.rerun()
                        with b2:
                            if st.button("⏸", key=f"hld_{real_idx}", help="Hold"):
                                update_status(real_idx, "Hold")
                                st.rerun()
                        with b3:
                            if st.button("❌", key=f"rej_{real_idx}", help="Reject"):
                                update_status(real_idx, "Rejected")
                                st.rerun()
                        with b4:
                            if st.button("🗑", key=f"del_{real_idx}", help="Remove"):
                                remove_candidate(real_idx)
                                st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("<div style='height:1px;background:rgba(139,92,246,0.08);margin:4px 0'></div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# PAGE: ANALYZE
# ═══════════════════════════════════════════════════════════
else:
    col_mode, col_empty = st.columns([1, 2])
    with col_mode:
        mode = st.selectbox("🔍 Select Mode", [
            "🎯 Single Resume Analysis",
            "📂 Bulk Ranking",
            "🔍 JD Match & Gap Analysis",
        ])
    st.markdown("<hr style='border-color:rgba(139,92,246,0.15);margin:1rem 0 1.5rem'>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # MODE 1 — SINGLE RESUME ANALYSIS
    # ═══════════════════════════════════════════════════════
    if mode == "🎯 Single Resume Analysis":

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Resume Input</div>", unsafe_allow_html=True)
            input_type  = st.radio("", ["Upload PDF", "Paste Text"], horizontal=True)
            resume_text = ""
            if input_type == "Upload PDF":
                f = st.file_uploader("", type=["pdf"])
                if f:
                    resume_text = extract_pdf(f)
                    st.markdown(f"<div style='color:#10b981;font-size:0.8rem'>✓ {len(resume_text.split())} words extracted</div>", unsafe_allow_html=True)
            else:
                resume_text = st.text_area("", height=200, placeholder="Paste resume text here...")

        with c2:
            st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Job Description (Optional)</div>", unsafe_allow_html=True)
            jd_text = st.text_area("", height=240,
                                    placeholder="Paste job description to enable JD matching and skill gap analysis...",
                                    key="jd1")

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("⚡ Analyze Resume") and resume_text.strip():
            with st.spinner("Analyzing..."):
                r = predict_resume(resume_text, jd_text)
            st.session_state['last_result'] = r
            st.session_state['last_jd']     = jd_text

        if 'last_result' in st.session_state:
            r       = st.session_state['last_result']
            jd_text = st.session_state.get('last_jd', '')

            # Stats
            cols = st.columns(5)
            for col, (val, label) in zip(cols, [
                (f"{r['overall']:.0f}%",    "Overall Score"),
                (f"{r['jd_score']:.0f}%",   "JD Match"),
                (str(len(r['skills_flat'])), "Skills Found"),
                (f"{r['exp'] or '?'} yr",   "Experience"),
                (r['edu'],                  "Education"),
            ]):
                col.markdown(f"""
                <div class='stat'>
                    <div class='stat-val'>{val}</div>
                    <div class='stat-label'>{label}</div>
                </div>""", unsafe_allow_html=True)

            # Save to pipeline
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Save to Pipeline</div>", unsafe_allow_html=True)
            sv1, sv2, sv3, sv4 = st.columns([2,1,1,1])
            with sv1:
                cname = st.text_input("", value=r['name'], key="cname1")
            with sv2:
                if st.button("✅ Accept", key="s_acc"):
                    if cname.strip():
                        ok = add_to_pipeline(dict(name=cname.strip(), role=r['prediction'], status="Accepted",
                            overall=r['overall'], jd_score=r['jd_score'], exp=r['exp'], edu=r['edu'],
                            email=r['contact'].get('email',''), skills=r['skills_flat'][:10],
                            added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                        st.success("Saved!" if ok else "Already in pipeline.")
                    else:
                        st.warning("Enter a name first.")
            with sv3:
                if st.button("⏸ Hold", key="s_hld"):
                    if cname.strip():
                        ok = add_to_pipeline(dict(name=cname.strip(), role=r['prediction'], status="Hold",
                            overall=r['overall'], jd_score=r['jd_score'], exp=r['exp'], edu=r['edu'],
                            email=r['contact'].get('email',''), skills=r['skills_flat'][:10],
                            added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                        st.success("Saved!" if ok else "Already in pipeline.")
                    else:
                        st.warning("Enter a name first.")
            with sv4:
                if st.button("❌ Reject", key="s_rej"):
                    if cname.strip():
                        ok = add_to_pipeline(dict(name=cname.strip(), role=r['prediction'], status="Rejected",
                            overall=r['overall'], jd_score=r['jd_score'], exp=r['exp'], edu=r['edu'],
                            email=r['contact'].get('email',''), skills=r['skills_flat'][:10],
                            added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                        st.success("Saved!" if ok else "Already in pipeline.")
                    else:
                        st.warning("Enter a name first.")

            st.markdown("<br>", unsafe_allow_html=True)
            tab1, tab2, tab3, tab4, tab5 = st.tabs(["🎯 Prediction","🛠 Skills","📊 Scores","⚠️ Bias & Contact","💡 Explainability"])

            with tab1:
                a, b = st.columns(2, gap="large")
                with a:
                    st.markdown(f"""
                    <div class='card'>
                        <div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:12px'>Predicted Role</div>
                        <div style='text-align:center;padding:0.8rem 0'>
                            <div class='pred-pill'>{r['prediction']}</div>
                        </div>
                    </div>""", unsafe_allow_html=True)
                    st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Top 3 Matches</div>", unsafe_allow_html=True)
                    for label, prob in r['top3']:
                        st.markdown(progress_bar(label, prob, score_color(prob)), unsafe_allow_html=True)
                with b:
                    fig = go.Figure(go.Bar(
                        x=[p for _,p in r['top3'][::-1]], y=[l for l,_ in r['top3'][::-1]],
                        orientation='h',
                        marker=dict(color=[score_color(p) for _,p in r['top3'][::-1]]),
                        text=[f"{p:.1f}%" for _,p in r['top3'][::-1]],
                        textposition='outside', textfont=dict(color='#f1f5f9')
                    ))
                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#64748b'), height=200,
                        xaxis=dict(showgrid=False, showticklabels=False, range=[0,120]),
                        yaxis=dict(showgrid=False), margin=dict(l=0,r=60,t=10,b=10)
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with tab2:
                if jd_text:
                    g1, g2, g3 = st.columns(3)
                    with g1:
                        st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>✅ Matched</div>", unsafe_allow_html=True)
                        st.markdown(chips_html(r['matched'], 'chip-green'), unsafe_allow_html=True)
                    with g2:
                        st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>❌ Missing</div>", unsafe_allow_html=True)
                        st.markdown(chips_html(r['missing'], 'chip-red'), unsafe_allow_html=True)
                    with g3:
                        st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>➕ Extra</div>", unsafe_allow_html=True)
                        st.markdown(chips_html(r['extra'][:10], 'chip-blue'), unsafe_allow_html=True)
                else:
                    st.markdown("<div style='color:#64748b;font-size:0.84rem;margin-bottom:1rem'>Add a Job Description above to see skill gap analysis</div>", unsafe_allow_html=True)
                for cat, skills in r['skills'].items():
                    st.markdown(f"<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-top:1rem;margin-bottom:6px'>{cat}</div>", unsafe_allow_html=True)
                    st.markdown(chips_html(skills, 'chip-blue'), unsafe_allow_html=True)

            with tab3:
                a, b = st.columns(2, gap="large")
                edu_map = {"PhD":100,"Masters":80,"Bachelors":65,"Diploma":45,"Not Detected":20}
                with a:
                    st.markdown(progress_bar("JD Match", r['jd_score']), unsafe_allow_html=True)
                    st.markdown(progress_bar("Skill Coverage", r['skill_pct'] if jd_text else min(len(r['skills_flat'])*5,100)), unsafe_allow_html=True)
                    st.markdown(progress_bar("Experience", min((r['exp'] or 0)*10,100)), unsafe_allow_html=True)
                    st.markdown(progress_bar("Education", edu_map.get(r['edu'],20)), unsafe_allow_html=True)
                    st.markdown(f"""
                    <div style='margin-top:1.2rem;padding-top:1rem;border-top:1px solid rgba(139,92,246,0.2);
                         display:flex;justify-content:space-between;align-items:center'>
                        <span style='font-weight:700;color:#a78bfa'>Overall Score</span>
                        <span style='font-size:1.8rem;font-weight:800;color:{score_color(r["overall"])}'>{r["overall"]:.0f}%</span>
                    </div>""", unsafe_allow_html=True)
                with b:
                    cats = ['JD Match','Skills','Experience','Education','Overall']
                    vals = [r['jd_score'], r['skill_pct'] if jd_text else min(len(r['skills_flat'])*5,100),
                            min((r['exp'] or 0)*10,100), edu_map.get(r['edu'],20), r['overall']]
                    fig = go.Figure()
                    fig.add_trace(go.Scatterpolar(
                        r=vals+[vals[0]], theta=cats+[cats[0]], fill='toself',
                        fillcolor='rgba(139,92,246,0.1)', line=dict(color='#8b5cf6',width=2)
                    ))
                    fig.update_layout(
                        polar=dict(
                            radialaxis=dict(visible=True,range=[0,100],color='#64748b',gridcolor='rgba(255,255,255,0.05)'),
                            angularaxis=dict(color='#94a3b8',gridcolor='rgba(255,255,255,0.05)'),
                            bgcolor='rgba(0,0,0,0)'
                        ),
                        paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8'),
                        showlegend=False, height=280, margin=dict(l=40,r=40,t=30,b=30)
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with tab4:
                a, b = st.columns(2, gap="large")
                with a:
                    st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:10px'>Bias Audit</div>", unsafe_allow_html=True)
                    if r['bias']:
                        for flag in r['bias']:
                            st.markdown(f"<div class='bias-warn'>⚠️ {flag}</div>", unsafe_allow_html=True)
                    else:
                        st.markdown("<div class='bias-ok'>✓ No gendered language detected</div>", unsafe_allow_html=True)
                        st.markdown("<div class='bias-ok'>✓ No age-revealing information found</div>", unsafe_allow_html=True)
                        st.markdown("<div class='bias-ok'>✓ Resume appears bias-free</div>", unsafe_allow_html=True)
                with b:
                    st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:10px'>Contact Info</div>", unsafe_allow_html=True)
                    for label, val in [("Email",r['contact']['email']),("Phone",r['contact']['phone']),
                                       ("LinkedIn",r['contact']['linkedin']),("GitHub",r['contact']['github'])]:
                        st.markdown(f"""
                        <div style='display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid rgba(139,92,246,0.1)'>
                            <span style='color:#64748b;font-size:0.84rem'>{label}</span>
                            <span style='color:#f1f5f9;font-size:0.84rem'>{val or "—"}</span>
                        </div>""", unsafe_allow_html=True)
            with tab5:
                # ── Resume Quality Score
                quality_score, quality_checks = resume_quality_score(resume_text)
                qc = score_color(quality_score)

                st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:1rem'>📄 Resume Quality Score</div>", unsafe_allow_html=True)

                q1, q2 = st.columns([1, 2], gap="large")
                with q1:
                    st.markdown(f"""
                    <div class='card' style='text-align:center;padding:2rem'>
                        <div style='font-size:3.5rem;font-weight:800;color:{qc};line-height:1'>{quality_score}</div>
                        <div style='font-size:1rem;color:#64748b;margin-top:4px'>/ 100</div>
                        <div style='font-size:0.75rem;color:{qc};text-transform:uppercase;letter-spacing:2px;margin-top:8px'>
                            {"Excellent" if quality_score>=80 else "Good" if quality_score>=60 else "Average" if quality_score>=40 else "Poor"}
                        </div>
                    </div>""", unsafe_allow_html=True)

                with q2:
                    st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Checklist</div>", unsafe_allow_html=True)
                    for emoji, message in quality_checks:
                        color = "#10b981" if emoji=="✅" else "#f59e0b" if emoji=="⚠️" else "#ef4444"
                        st.markdown(f"""
                        <div style='display:flex;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid rgba(139,92,246,0.08)'>
                            <span>{emoji}</span>
                            <span style='font-size:0.84rem;color:{color}'>{message}</span>
                        </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Score Explainability
                st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:1rem'>🔍 Why This Score?</div>", unsafe_allow_html=True)

                reasons, improvements, verdict, verdict_color = explain_score(
                    resume_text, jd_text, r['overall'], r['jd_score'],
                    r['skill_pct'], r['matched'], r['missing'], r['exp'], r['edu']
                )

                # Verdict banner
                st.markdown(f"""
                <div style='background:rgba(0,0,0,0.2);border:1px solid {verdict_color}44;
                     border-left:3px solid {verdict_color};border-radius:10px;
                     padding:0.8rem 1.2rem;margin-bottom:1rem'>
                    <div style='font-weight:700;color:{verdict_color}'>{verdict}</div>
                    <div style='color:#64748b;font-size:0.8rem;margin-top:3px'>Overall Score: {r['overall']:.0f}%</div>
                </div>""", unsafe_allow_html=True)

                e1, e2 = st.columns(2, gap="large")
                with e1:
                    st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Score Breakdown</div>", unsafe_allow_html=True)
                    for reason in reasons:
                        color = "#10b981" if reason.startswith("✅") else "#f59e0b" if reason.startswith("⚠️") else "#ef4444"
                        st.markdown(f"""
                        <div style='padding:8px 12px;border-radius:8px;margin-bottom:6px;
                             background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06)'>
                            <span style='font-size:0.84rem;color:{color}'>{reason}</span>
                        </div>""", unsafe_allow_html=True)

                with e2:
                    if improvements:
                        st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>💡 How to Improve</div>", unsafe_allow_html=True)
                        for tip in improvements:
                            st.markdown(f"""
                            <div style='padding:8px 12px;border-radius:8px;margin-bottom:6px;
                                 background:rgba(245,158,11,0.05);border:1px solid rgba(245,158,11,0.15)'>
                                <span style='font-size:0.84rem;color:#f59e0b'>→ {tip}</span>
                            </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div style='padding:1rem;border-radius:8px;background:rgba(16,185,129,0.05);border:1px solid rgba(16,185,129,0.15)'>
                            <span style='font-size:0.84rem;color:#10b981'>✅ No major improvements needed — strong candidate!</span>
                        </div>""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # MODE 2 — BULK RANKING
    # ═══════════════════════════════════════════════════════
    elif mode == "📂 Bulk Ranking":

        st.markdown("<div style='color:#64748b;font-size:0.88rem;margin-bottom:1.2rem'>Upload multiple resumes — system ranks all candidates automatically</div>", unsafe_allow_html=True)

        jd_text = st.text_area("Job Description (Required)", height=140,
                                placeholder="Paste job description here...", key="jd2")
        files   = st.file_uploader("Upload Multiple Resume PDFs", type=["pdf"], accept_multiple_files=True)

        if files and jd_text.strip():
            if st.button(f"🚀 Rank {len(files)} Candidates"):
                results  = []
                progress = st.progress(0)
                status   = st.empty()
                for i, f in enumerate(files):
                    status.markdown(f"<div style='color:#64748b;font-size:0.8rem'>Analyzing: {f.name}</div>", unsafe_allow_html=True)
                    text = extract_pdf(f)
                    r    = predict_resume(text, jd_text)
                    results.append({"file": f.name.replace(".pdf",""), "role": r['prediction'],
                                    "overall": r['overall'], "jd": r['jd_score'],
                                    "skills": r['skill_pct'], "exp": r['exp'], "edu": r['edu'],
                                    "email": r['contact']['email'], "skills_flat": r['skills_flat']})
                    progress.progress((i+1)/len(files))
                status.empty(); progress.empty()
                results.sort(key=lambda x: x['overall'], reverse=True)
                st.session_state['bulk_results'] = results

        if 'bulk_results' in st.session_state:
            results = st.session_state['bulk_results']

            st.markdown("<br>", unsafe_allow_html=True)
            s1, s2, s3, s4 = st.columns(4)
            for col, (val, label) in zip([s1,s2,s3,s4], [
                (len(results), "Total"),
                (sum(1 for r in results if r['overall']>=70), "Shortlisted"),
                (f"{results[0]['overall']:.0f}%", "Top Score"),
                (f"{sum(r['overall'] for r in results)/len(results):.0f}%", "Average"),
            ]):
                col.markdown(f"""
                <div class='stat'>
                    <div class='stat-val'>{val}</div>
                    <div class='stat-label'>{label}</div>
                </div>""", unsafe_allow_html=True)
            # ── TOP 3 PODIUM WITH EXPLANATIONS
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:1rem'>🏆 Top Candidates — Why They Were Selected</div>", unsafe_allow_html=True)

            top3_results = results[:3]
            medals = ["🥇", "🥈", "🥉"]
            medal_colors = ["#f59e0b", "#94a3b8", "#cd7f32"]
            rank_labels = ["1st Place", "2nd Place", "3rd Place"]

            for i, res in enumerate(top3_results):
                sc = score_color(res['overall'])
                mc = medal_colors[i]

                # Why selected explanation
                why_points = []

                # Role fit
                why_points.append(f"✅ Identified as a {res['role']} — matches the hiring role")

                # Experience narrative
                if res['exp'] and res['exp'] >= 5:
                    why_points.append(f"✅ {res['exp']} years of experience — senior level candidate ready to contribute immediately")
                elif res['exp'] and res['exp'] >= 2:
                    why_points.append(f"✅ {res['exp']} years of experience — mid level candidate with solid foundations")
                elif res['exp']:
                    why_points.append(f"⚠️ {res['exp']} year(s) of experience — junior level, may need mentoring")
                else:
                    why_points.append("⚠️ Experience duration not clearly stated in resume")

                # Education narrative
                edu_rank = {"PhD":4,"Masters":3,"Bachelors":2,"Diploma":1,"Not Detected":0}
                edu_val  = edu_rank.get(res.get('edu',''), 0)
                if edu_val >= 3:
                    why_points.append(f"✅ Holds a {res.get('edu','?')} degree — strong academic background for this role")
                elif edu_val == 2:
                    why_points.append(f"✅ Holds a {res.get('edu','?')} degree — meets the educational requirement")
                elif edu_val == 1:
                    why_points.append(f"⚠️ Holds a Diploma — meets minimum education requirement")
                else:
                    why_points.append("⚠️ Educational qualification not clearly mentioned")

                # Skills narrative
                skills_list = res.get('skills_flat', [])
                if len(skills_list) >= 10:
                    why_points.append(f"✅ Broad skill set with {len(skills_list)} relevant skills detected including {', '.join(skills_list[:4])}")
                elif len(skills_list) >= 5:
                    why_points.append(f"✅ Good skill coverage — {len(skills_list)} skills found including {', '.join(skills_list[:3])}")
                elif len(skills_list) >= 2:
                    why_points.append(f"⚠️ Limited skills detected — {', '.join(skills_list)}")
                else:
                    why_points.append("❌ Very few relevant skills detected in resume")

                # JD alignment narrative
                if res['jd'] >= 70:
                    why_points.append(f"✅ Resume language and keywords strongly align with the job description ({res['jd']:.0f}% match)")
                elif res['jd'] >= 40:
                    why_points.append(f"⚠️ Resume partially aligns with the job description ({res['jd']:.0f}% match) — some relevant experience present")
                else:
                    why_points.append(f"❌ Resume does not closely align with the job description ({res['jd']:.0f}% match)")

                # Rank narrative
                if i == 0:
                    why_points.append(f"🏆 Selected as top candidate — best combination of skills, experience, education and JD alignment among all {len(results)} applicants")
                elif i == 1:
                    diff = results[0]['overall'] - res['overall']
                    why_points.append(f"🥈 Strong runner-up — only {diff:.0f}% behind the top candidate, worth considering for interview")
                elif i == 2:
                    diff = results[0]['overall'] - res['overall']
                    why_points.append(f"🥉 Third place — {diff:.0f}% behind top candidate, consider if top picks are unavailable")

                # Contact availability
                if res.get('email'):
                    why_points.append(f"✅ Contactable — email available: {res['email']}")
                else:
                    why_points.append("⚠️ No email found — may be difficult to contact")

                # Render card
                st.markdown(f"""
                <div style='background:#13131e;border:1px solid {mc}44;
                     border-left:4px solid {mc};border-radius:12px;
                     padding:1.2rem 1.4rem;margin-bottom:1rem'>
                    <div style='display:flex;align-items:center;justify-content:space-between;
                         flex-wrap:wrap;gap:1rem;margin-bottom:1rem'>
                        <div style='display:flex;align-items:center;gap:10px'>
                            <span style='font-size:1.8rem'>{medals[i]}</span>
                            <div>
                                <div style='font-size:1rem;font-weight:700;color:#f1f5f9'>{res['file']}</div>
                                <div style='font-size:0.75rem;color:#64748b;margin-top:2px'>
                                    {rank_labels[i]} · {res['role']}
                                </div>
                            </div>
                        </div>
                        <div style='display:flex;gap:1.5rem'>
                            <div style='text-align:center'>
                                <div style='font-size:1.4rem;font-weight:800;color:{sc}'>{res['overall']:.0f}%</div>
                                <div style='font-size:0.65rem;color:#64748b;text-transform:uppercase;letter-spacing:1px'>Overall</div>
                            </div>
                            <div style='text-align:center'>
                                <div style='font-size:1.4rem;font-weight:800;color:{score_color(res["jd"])}'>{res['jd']:.0f}%</div>
                                <div style='font-size:0.65rem;color:#64748b;text-transform:uppercase;letter-spacing:1px'>JD Match</div>
                            </div>
                            <div style='text-align:center'>
                                <div style='font-size:1.4rem;font-weight:800;color:{score_color(res["skills"])}'>{res['skills']:.0f}%</div>
                                <div style='font-size:0.65rem;color:#64748b;text-transform:uppercase;letter-spacing:1px'>Skills</div>
                            </div>
                        </div>
                    </div>
                    <div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;
                         letter-spacing:1px;margin-bottom:8px'>Why This Candidate?</div>
                </div>""", unsafe_allow_html=True)

                # Render why points using native streamlit
                for point in why_points:
                    color = "#10b981" if point.startswith("✅") else "#f59e0b" if point.startswith("⚠️") else "#ef4444" if point.startswith("❌") else "#a78bfa"
                    st.markdown(f"<div style='padding:5px 12px;margin-bottom:4px;border-radius:6px;background:rgba(255,255,255,0.02);font-size:0.83rem;color:{color}'>{point}</div>", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("<hr style='border-color:rgba(139,92,246,0.15);margin:0.5rem 0 1.5rem'>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            bk1, bk2 = st.columns(2)
            with bk1:
                if st.button("✅ Accept All Shortlisted (≥70%)"):
                    for res in results:
                        if res['overall'] >= 70:
                            add_to_pipeline(dict(name=res['file'], role=res['role'], status="Accepted",
                                overall=res['overall'], jd_score=res['jd'], exp=res['exp'], edu=res['edu'],
                                email=res['email'], skills=res['skills_flat'][:10],
                                added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                    st.success("Shortlisted candidates saved to pipeline!")
            with bk2:
                if st.button("❌ Reject All Below 50%"):
                    for res in results:
                        if res['overall'] < 50:
                            add_to_pipeline(dict(name=res['file'], role=res['role'], status="Rejected",
                                overall=res['overall'], jd_score=res['jd'], exp=res['exp'], edu=res['edu'],
                                email=res['email'], skills=res['skills_flat'][:10],
                                added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                    st.success("Rejected candidates saved to pipeline!")

            st.markdown("<br>", unsafe_allow_html=True)
            for i, res in enumerate(results):
                c  = score_color(res['overall'])
                m  = "🥇" if i==0 else "🥈" if i==1 else "🥉" if i==2 else ""
                sl = "✓ Shortlisted" if res['overall'] >= 70 else ""

                row_col, btn_col = st.columns([4,2])
                with row_col:
                    st.markdown(f"""
                    <div class='rank-row'>
                        <div style='font-size:1.3rem;font-weight:800;color:{"#a78bfa" if i<3 else "#64748b"};width:28px'>{i+1}</div>
                        <div style='flex:1'>
                            <div style='font-weight:600;font-size:0.9rem'>{m} {res['file']}</div>
                            <div style='font-size:0.74rem;color:#64748b;margin-top:2px'>
                                {res['role']} · JD: {res['jd']:.0f}% · Skills: {res['skills']:.0f}% · {res['exp'] or '?'} yr · {res['edu']}
                            </div>
                        </div>
                        <div style='text-align:right'>
                            <div style='font-weight:700;color:{c}'>{res['overall']:.0f}%</div>
                            <div style='font-size:0.7rem;color:#10b981'>{sl}</div>
                        </div>
                    </div>""", unsafe_allow_html=True)
                with btn_col:
                    b1, b2, b3 = st.columns(3)
                    with b1:
                        if st.button("✅", key=f"ba_{i}"):
                            add_to_pipeline(dict(name=res['file'], role=res['role'], status="Accepted",
                                overall=res['overall'], jd_score=res['jd'], exp=res['exp'], edu=res['edu'],
                                email=res['email'], skills=res['skills_flat'][:10],
                                added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                            st.success("Saved!")
                    with b2:
                        if st.button("⏸", key=f"bh_{i}"):
                            add_to_pipeline(dict(name=res['file'], role=res['role'], status="Hold",
                                overall=res['overall'], jd_score=res['jd'], exp=res['exp'], edu=res['edu'],
                                email=res['email'], skills=res['skills_flat'][:10],
                                added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                            st.success("Saved!")
                    with b3:
                        if st.button("❌", key=f"br_{i}"):
                            add_to_pipeline(dict(name=res['file'], role=res['role'], status="Rejected",
                                overall=res['overall'], jd_score=res['jd'], exp=res['exp'], edu=res['edu'],
                                email=res['email'], skills=res['skills_flat'][:10],
                                added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                            st.success("Saved!")

            st.markdown("<br>", unsafe_allow_html=True)
            df_out = pd.DataFrame([{"Rank":i+1,"Candidate":r['file'],"Role":r['role'],
                "Overall":r['overall'],"JD Match":r['jd'],"Skills":r['skills'],
                "Exp":r['exp'],"Edu":r['edu'],"Email":r['email'],
                "Status":"Shortlisted" if r['overall']>=70 else "Review"}
                for i,r in enumerate(results)])
            st.download_button("⬇️ Export CSV", df_out.to_csv(index=False),
                               "hireiq_rankings.csv", "text/csv")
            # ── Individual Explainability
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:1rem'>💡 Individual Candidate Explainability</div>", unsafe_allow_html=True)

            candidate_names = [r['file'] for r in results]
            selected = st.selectbox("Select candidate to inspect", candidate_names)
            selected_r = next((r for r in results if r['file'] == selected), None)

            if selected_r:
                # Show candidate summary first
                sc = score_color(selected_r['overall'])
                st.markdown(f"""
                <div style='background:#13131e;border:1px solid rgba(139,92,246,0.3);
                     border-radius:12px;padding:1rem 1.4rem;margin:0.8rem 0'>
                    <div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem'>
                        <div>
                            <div style='font-size:1rem;font-weight:700;color:#f1f5f9'>{selected_r['file']}</div>
                            <div style='font-size:0.8rem;color:#64748b;margin-top:3px'>
                                {selected_r['role']} · {selected_r.get('exp','?')} yr · {selected_r.get('edu','?')}
                            </div>
                        </div>
                        <div style='display:flex;gap:2rem'>
                            <div style='text-align:center'>
                                <div style='font-size:1.5rem;font-weight:800;color:{sc}'>{selected_r['overall']:.0f}%</div>
                                <div style='font-size:0.68rem;color:#64748b'>Overall</div>
                            </div>
                            <div style='text-align:center'>
                                <div style='font-size:1.5rem;font-weight:800;color:{score_color(selected_r["jd"])}'>{selected_r['jd']:.0f}%</div>
                                <div style='font-size:0.68rem;color:#64748b'>JD Match</div>
                            </div>
                            <div style='text-align:center'>
                                <div style='font-size:1.5rem;font-weight:800;color:{score_color(selected_r["skills"])}'>{selected_r['skills']:.0f}%</div>
                                <div style='font-size:0.68rem;color:#64748b'>Skills</div>
                            </div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

                # Tabs for detailed view
                ins1, ins2, ins3 = st.tabs(["💡 Explainability", "🛠 Skills", "📧 Contact"])

                with ins1:
                    if 'quality' in selected_r:
                        render_explainability(selected_r, "", jd_text)
                    else:
                        st.info("Re-rank candidates to see explainability")

                with ins2:
                    if selected_r.get('skills_flat'):
                        st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Skills Found</div>", unsafe_allow_html=True)
                        st.markdown(chips_html(selected_r['skills_flat'], 'chip-blue'), unsafe_allow_html=True)
                    else:
                        st.info("No skills data available")

                with ins3:
                    email = selected_r.get('email', '—')
                    st.markdown(f"""
                    <div style='padding:10px 0;border-bottom:1px solid rgba(139,92,246,0.1)'>
                        <span style='color:#64748b;font-size:0.84rem'>📧 Email: </span>
                        <span style='color:#f1f5f9;font-size:0.84rem'>{email or '—'}</span>
                    </div>""", unsafe_allow_html=True)

        elif files and not jd_text.strip():
            st.markdown("<div class='bias-warn'>⚠️ Please add a Job Description to rank candidates</div>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # MODE 3 — JD MATCH & GAP ANALYSIS
    # ═══════════════════════════════════════════════════════
    elif mode == "🔍 JD Match & Gap Analysis":

        st.markdown("<div style='color:#64748b;font-size:0.88rem;margin-bottom:1.2rem'>Deep analysis of how well a resume matches a specific job description</div>", unsafe_allow_html=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Resume</div>", unsafe_allow_html=True)
            itype = st.radio("", ["Upload PDF","Paste Text"], horizontal=True, key="r3")
            resume_text = ""
            if itype == "Upload PDF":
                f = st.file_uploader("", type=["pdf"], key="f3")
                if f:
                    resume_text = extract_pdf(f)
            else:
                resume_text = st.text_area("", height=220, placeholder="Paste resume...", key="rt3")
        with c2:
            st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Job Description</div>", unsafe_allow_html=True)
            jd_text = st.text_area("", height=260, placeholder="Paste job description...", key="jd3")

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("🔬 Run Deep Analysis") and resume_text.strip() and jd_text.strip():
            with st.spinner("Running analysis..."):
                r = predict_resume(resume_text, jd_text)
            st.session_state['jd_result'] = r
            st.session_state['jd_text3']  = jd_text

        if 'jd_result' in st.session_state:
            r       = st.session_state['jd_result']
            jd_text = st.session_state.get('jd_text3','')

            c1, c2, c3 = st.columns(3)
            for col, (val, label, color) in zip([c1,c2,c3], [
                (f"{r['jd_score']:.0f}%",  "JD Match",    score_color(r['jd_score'])),
                (f"{r['skill_pct']:.0f}%", "Skill Match", score_color(r['skill_pct'])),
                (f"{r['overall']:.0f}%",   "Overall Fit", score_color(r['overall'])),
            ]):
                col.markdown(f"""
                <div class='stat'>
                    <div class='stat-val' style='color:{color}'>{val}</div>
                    <div class='stat-label'>{label}</div>
                </div>""", unsafe_allow_html=True)

            # Save to pipeline
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>Save to Pipeline</div>", unsafe_allow_html=True)
            jv1, jv2, jv3, jv4 = st.columns([2,1,1,1])
            with jv1:
                jcname = st.text_input("", value=r['name'], key="jcname")
            with jv2:
                if st.button("✅ Accept", key="j_acc"):
                    if jcname.strip():
                        ok = add_to_pipeline(dict(name=jcname.strip(), role=r['prediction'], status="Accepted",
                            overall=r['overall'], jd_score=r['jd_score'], exp=r['exp'], edu=r['edu'],
                            email=r['contact'].get('email',''), skills=r['skills_flat'][:10],
                            added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                        st.success("Saved!" if ok else "Already in pipeline.")
                    else:
                        st.warning("Enter a name first.")
            with jv3:
                if st.button("⏸ Hold", key="j_hld"):
                    if jcname.strip():
                        ok = add_to_pipeline(dict(name=jcname.strip(), role=r['prediction'], status="Hold",
                            overall=r['overall'], jd_score=r['jd_score'], exp=r['exp'], edu=r['edu'],
                            email=r['contact'].get('email',''), skills=r['skills_flat'][:10],
                            added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                        st.success("Saved!" if ok else "Already in pipeline.")
                    else:
                        st.warning("Enter a name first.")
            with jv4:
                if st.button("❌ Reject", key="j_rej"):
                    if jcname.strip():
                        ok = add_to_pipeline(dict(name=jcname.strip(), role=r['prediction'], status="Rejected",
                            overall=r['overall'], jd_score=r['jd_score'], exp=r['exp'], edu=r['edu'],
                            email=r['contact'].get('email',''), skills=r['skills_flat'][:10],
                            added=datetime.now().strftime("%Y-%m-%d %H:%M"), updated=None))
                        st.success("Saved!" if ok else "Already in pipeline.")
                    else:
                        st.warning("Enter a name first.")

            st.markdown("<br>", unsafe_allow_html=True)
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown(f"<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>✅ You Have ({len(r['matched'])})</div>", unsafe_allow_html=True)
                st.markdown(chips_html(r['matched'], 'chip-green'), unsafe_allow_html=True)
            with g2:
                st.markdown(f"<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>❌ Missing ({len(r['missing'])})</div>", unsafe_allow_html=True)
                st.markdown(chips_html(r['missing'], 'chip-red'), unsafe_allow_html=True)
            with g3:
                st.markdown(f"<div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px'>➕ Bonus ({len(r['extra'])})</div>", unsafe_allow_html=True)
                st.markdown(chips_html(r['extra'][:8], 'chip-blue'), unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if r['overall'] >= 75:
                verdict, vc = "Strong Match — Recommend for Interview", "#10b981"
            elif r['overall'] >= 50:
                verdict, vc = "Moderate Match — Consider for Review", "#f59e0b"
            else:
                verdict, vc = "Weak Match — Does Not Meet Requirements", "#ef4444"

            st.markdown(f"""
            <div style='background:rgba(0,0,0,0.2);border:1px solid {vc}44;border-left:3px solid {vc};border-radius:10px;padding:1rem 1.2rem'>
                <div style='font-weight:700;color:{vc};font-size:1rem'>{verdict}</div>
                <div style='color:#64748b;font-size:0.82rem;margin-top:4px'>
                    Based on JD similarity, skill coverage, {r['exp'] or '?'} years experience and {r['edu']} qualification.
                </div>
            </div>""", unsafe_allow_html=True)

            if r['missing']:
                st.markdown("<br>", unsafe_allow_html=True)
                missing_text = ", ".join(r['missing'][:6])
                extra_text   = f" and {len(r['missing'])-6} more." if len(r['missing']) > 6 else ""
                st.warning(f"💡 Recommended Upskilling — Candidate should develop: **{missing_text}**{extra_text}")
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("<div style='font-size:0.78rem;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:1rem'>💡 Full Explainability</div>", unsafe_allow_html=True)
                render_explainability(r, resume_text, jd_text)

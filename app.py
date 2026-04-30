import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import random
import pdfplumber
import warnings
warnings.filterwarnings("ignore")
import google.generativeai as genai
import json
import os
from docx import Document
from sklearn.metrics.pairwise import cosine_similarity
import io

# ---------------------------
# MODEL
# ---------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("🚨 GOOGLE_API_KEY not found. Please add it in Hugging Face Secrets.")
    st.stop()

genai.configure(api_key=api_key)

# ✅ Use correct model from your list
genai_model = genai.GenerativeModel("gemini-2.5-flash")


def parse_jd(jd_text):
    prompt = f"""
    You are an AI assistant that extracts structured information from job descriptions.
    Extract:
    - role (job title)
    - skills (as a clean list)
    - experience (years required)
    - summary (2 lines)
    Return ONLY valid JSON. No extra text.
    Format:
    {{
        "role": "",
        "skills": [],
        "experience": "",
        "summary": ""
    }}
    Job Description:
    {jd_text}
    """

    response = genai_model.generate_content(prompt)
    text = response.text

    # 🔹 Extract JSON safely
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        json_str = text[start:end]
        return json.loads(json_str)
    except Exception as e:
        print("Parsing Error:", e)
        print("Raw Response:", text)
        return {
            "role": "",
            "skills": [],
            "experience": "",
            "summary": ""
        }
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def read_txt(file):
    return file.read().decode("utf-8")

def read_docx(file):
    doc = Document(io.BytesIO(file.read()))
    return "\n".join([p.text for p in doc.paragraphs])




# ---------------------------
# CANDIDATES
# ---------------------------
candidates = [
    {"name": "Aman Verma", "skills": ["Python","SQL","Machine Learning"], "experience": 3, "summary": "ML models"},
    {"name": "Riya Sharma", "skills": ["Java","Microservices"], "experience": 5, "summary": "Backend systems"},
    {"name": "Karan Mehta", "skills": ["Python","Deep Learning"], "experience": 2, "summary": "Neural networks"},
    {"name": "Sneha Gupta", "skills": ["SQL","Power BI"], "experience": 4, "summary": "Dashboards"},
    {"name": "Rahul Singh", "skills": ["Python","Machine Learning"], "experience": 3, "summary": "ML models"},
    {"name": "Neha Kapoor", "skills": ["Python","NLP"], "experience": 2, "summary": "Text processing"},
    {"name": "Arjun Nair", "skills": ["C++","Algorithms"], "experience": 6, "summary": "System design"},
    {"name": "Pooja Yadav", "skills": ["Python","SQL"], "experience": 3, "summary": "Data analysis"},
    {"name": "Vikas Patel", "skills": ["Python","Machine Learning","AWS"], "experience": 4, "summary": "ML pipelines"},
    {"name": "Ankit Jain", "skills": ["JavaScript","React"], "experience": 3, "summary": "Web apps"},
    {"name": "Meera Iyer", "skills": ["Python","Statistics"], "experience": 5, "summary": "Data analysis"},
    {"name": "Saurabh Kumar", "skills": ["Python","Machine Learning"], "experience": 4, "summary": "Risk models"},
    {"name": "Divya Sharma", "skills": ["Deep Learning","Keras"], "experience": 3, "summary": "Image models"},
    {"name": "Rohit Agarwal", "skills": ["SQL","ETL"], "experience": 6, "summary": "Data pipelines"},
    {"name": "Priya Desai", "skills": ["Python","Machine Learning","NLP"], "experience": 3, "summary": "NLP systems"},
    {"name": "Aditya Roy", "skills": ["Python","APIs"], "experience": 2, "summary": "Backend APIs"},
    {"name": "Kavita Joshi", "skills": ["SQL","Excel"], "experience": 5, "summary": "Reporting"},
    {"name": "Manish Tiwari", "skills": ["Machine Learning","Deep Learning"], "experience": 4, "summary": "AI solutions"},
    {"name": "Nikhil Bansal", "skills": ["Python","Spark"], "experience": 5, "summary": "Data engineering"},
    {"name": "Simran Kaur", "skills": ["Python","Visualization"], "experience": 3, "summary": "Dashboards"}
]

# Functions
def jd_to_text(jd_data):
    return f"""
    Role: {jd_data['role']}
    Skills: {' '.join(jd_data['skills'])}
    Experience: {jd_data['experience']}
    Summary: {jd_data['summary']}
    """
def candidate_to_text(c):
    return f"""
    Name: {c['name']}
    Skills: {' '.join(c['skills'])}
    Experience: {c['experience']} years
    Summary: {c['summary']}
    """
def match_candidates(jd_data, candidates):
    
    # 🔹 Convert JD to text
    jd_text = jd_to_text(jd_data)
    
    # 🔹 Encode JD
    jd_embedding = model.encode([jd_text])
    
    # 🔹 Encode candidates (faster way)
    candidate_texts = [candidate_to_text(c) for c in candidates]
    candidate_embeddings = model.encode(candidate_texts)
    
    # 🔹 Compute similarity
    for i, c in enumerate(candidates):
        similarity = cosine_similarity([jd_embedding[0]], [candidate_embeddings[i]])[0][0]
        c["match_score"] = similarity
    
    # 🔹 Sort
    candidates = sorted(candidates, key=lambda x: x["match_score"], reverse=True)
    
    return candidates[:5]
def explain_match(jd_data, candidate):
    
    jd_skills = [s.lower() for s in jd_data["skills"]]
    cand_skills = [s.lower() for s in candidate["skills"]]
    
    matched = [s for s in jd_skills if s in cand_skills]
    missing = list(set(jd_skills) - set(matched))
    
    return {
        "matched_skills": matched,
        "missing_skills": missing[:3]
    }
def assign_intent(candidate):
    base = candidate["match_score"]
    
    # add slight randomness (important)
    score = base + random.uniform(-0.1, 0.1)
    
    if score > 0.7:
        return "high"
    elif score > 0.5:
        return "medium"
    else:
        return "low"
def simulate_chat(candidate):
    
    intent = candidate["intent"]
    
    if intent == "high":
        qa_pairs = {
            "Are you open to new job opportunities?": [
                "Yes, I am actively looking for new opportunities.",
                "Absolutely, I am exploring new roles actively.",
                "Yes, I am currently applying and interviewing."
            ],
            "What kind of role are you looking for?": [
                "I am looking for data science and machine learning roles.",
                "Prefer roles involving predictive modeling and analytics.",
                "Interested in ML-driven product or analytics roles."
            ],
            "What is your notice period?": [
                "I can join within 30 days.",
                "Immediate joiner or within a month.",
                "Flexible, can negotiate early joining."
            ],
            "What are your salary expectations?": [
                "Open to market standards.",
                "Flexible depending on the role and company.",
                "Looking for a competitive package aligned with my experience."
            ],
            "Are you comfortable with remote or hybrid work?": [
                "Yes, comfortable with both remote and hybrid.",
                "Prefer hybrid but open to remote.",
                "Fully flexible with work modes."
            ]
        }
    
    elif intent == "medium":
        qa_pairs = {
            "Are you open to new job opportunities?": [
                "I am open if the role is a good fit.",
                "Not actively looking but open to discussions.",
                "Depends on the opportunity."
            ],
            "What kind of role are you looking for?": [
                "Roles aligned with my current skills.",
                "Looking for stable and growth-oriented roles.",
                "Prefer roles similar to my current domain."
            ],
            "What is your notice period?": [
                "Around 60 days.",
                "Would need 1–2 months to transition.",
                "Standard notice period of my company."
            ],
            "What are your salary expectations?": [
                "Depends on the role.",
                "Negotiable based on responsibilities.",
                "Looking for a reasonable hike."
            ],
            "Are you comfortable with remote or hybrid work?": [
                "Flexible.",
                "Depends on company policy.",
                "Prefer hybrid setup."
            ]
        }
    
    else:  # low intent
        qa_pairs = {
            "Are you open to new job opportunities?": [
                "Not looking for a change right now.",
                "Currently not interested in switching.",
                "Happy in my current role."
            ],
            "What kind of role are you looking for?": [
                "Not exploring currently.",
                "No specific role in mind right now.",
                "Satisfied with my current position."
            ],
            "What is your notice period?": [
                "Not applicable at the moment.",
                "Would consider later if needed.",
                "Not planning to switch currently."
            ],
            "What are your salary expectations?": [
                "Not considering change.",
                "No expectations as I am not switching.",
                "Happy with my current compensation."
            ],
            "Are you comfortable with remote or hybrid work?": [
                "Prefer current setup.",
                "Not looking to change work style.",
                "Comfortable with current arrangement."
            ]
        }
    
    responses = []
    
    for q, answers in qa_pairs.items():
        responses.append({
            "question": q,
            "answer": random.choice(answers)
        })
    
    return responses
def interest_score(chat):
    score = 0
    
    for turn in chat:
        ans = turn["answer"].lower()
        
        if "not" in ans:
            score += 0
        elif "actively" in ans:
            score += 2
        elif "open" in ans or "flexible" in ans:
            score += 1
    
    return score / (2 * len(chat))

# ---------------------------
# UI
# ---------------------------
st.title("🤖 AI Talent Scouting & Engagement Agent")

st.subheader("📥 Input Job Description")

jd_input = st.text_area("📄 Paste Job Description (Text only)")




# ---------------------------
# RUN AGENT
# ---------------------------
if st.button("🚀 Run Agent"):

    # ✅ Check input
    if jd_input:
        jd_text = jd_input
    else:
        st.warning("Please paste Job Description")
        st.stop()

    # 🔹 Parse JD
    jd_data = parse_jd(jd_text)

    st.subheader("📌 Parsed Job Description")
    st.json(jd_data)

    # Matching
    top_candidates = match_candidates(jd_data, candidates)

    final_candidates = []

    for c in top_candidates:
        c["explanation"] = explain_match(jd_data, c)
        c["intent"] = assign_intent(c)
        c["chat"] = simulate_chat(c)
        c["interest_score"] = interest_score(c["chat"])
        c["final_score"] = 0.6*c["match_score"] + 0.4*c["interest_score"]
        final_candidates.append(c)

    final_candidates = sorted(final_candidates, key=lambda x: x["final_score"], reverse=True)

    # Output
    st.subheader("🏆 Top 5 Ranked Candidates")

    for i, c in enumerate(final_candidates, 1):

        st.markdown(f"### {i}. {c['name']}")

        col1, col2, col3 = st.columns(3)
        col1.metric("Match Score", round(c["match_score"], 3))
        col2.metric("Interest Score", round(c["interest_score"], 3))
        col3.metric("Final Score", round(c["final_score"], 3))

        st.write("**🔍 Explanation:**", c["explanation"])

        st.write("**💬 Simulated Conversation:**")
        for turn in c["chat"]:
            st.write(f"**Q:** {turn['question']}")
            st.write(f"**A:** {turn['answer']}")

        st.write("---")
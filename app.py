import streamlit as st
import pdfplumber
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import subprocess

# ---------- CONFIG ----------
st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

# ---------- LOAD MODELS ----------
@st.cache_resource
def load_models():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    nlp = spacy.load("en_core_web_sm")
    return model, nlp

model, nlp = load_models()

# ---------- FUNCTIONS ----------

def extract_text(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text()
    return text


def similarity_score(resume, jd):
    embeddings = model.encode([resume, jd])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])
    return round(score[0][0] * 100, 2)


def extract_keywords(text):
    doc = nlp(text.lower())
    keywords = [
        token.text for token in doc
        if token.pos_ in ["NOUN", "PROPN"] and len(token.text) > 2
    ]
    return set(keywords)


def find_missing_skills(resume, jd):
    resume_skills = extract_keywords(resume)
    jd_skills = extract_keywords(jd)
    return list(jd_skills - resume_skills)[:20]


def improve_resume_with_ai(resume_text):
    try:
        prompt = f"Improve the following resume professionally and suggest better bullet points:\n\n{resume_text}"
        result = subprocess.run(
            ["ollama", "run", "mistral"],
            input=prompt,
            text=True,
            capture_output=True
        )
        return result.stdout
    except:
        return "Ollama not installed. Run locally to use AI enhancement."


# ---------- UI ----------

st.title("🚀 AI Resume Analyzer")
st.write("Upload your resume and compare it with a job description.")

resume_file = st.file_uploader("Upload Resume (PDF)", type="pdf")
jd_input = st.text_area("Paste Job Description Here")

if resume_file and jd_input:

    resume_text = extract_text(resume_file)

    with st.spinner("Analyzing..."):
        score = similarity_score(resume_text, jd_input)
        missing = find_missing_skills(resume_text, jd_input)

    st.subheader("📊 ATS Match Score")
    st.metric("Match Percentage", f"{score}%")
    st.progress(score / 100)

    if score > 75:
        st.success("Strong Match ✅")
    elif score > 50:
        st.warning("Moderate Match ⚠️")
    else:
        st.error("Low Match ❌")

    st.subheader("🔎 Missing Keywords")
    st.write(missing)

    if st.button("✨ Improve Resume with AI (Local Only)"):
        suggestions = improve_resume_with_ai(resume_text)
        st.text_area("AI Suggestions", suggestions, height=300)
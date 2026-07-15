"""
nlp_analyzer.py
Core NLP logic for the Resume Analyzer.

Deliberately avoids heavyweight models that need a separate download step
(e.g. `spacy download en_core_web_sm`) so the app runs right after
`pip install -r requirements.txt` with no extra setup. NLP techniques used:
  - tokenization + stopword filtering
  - TF-IDF vectorization + cosine similarity (resume vs job description)
  - regex-based named-entity-style extraction (email, phone, links, dates)
  - keyword/phrase matching against a curated skills taxonomy
"""

import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from pypdf import PdfReader
import docx


# ---------------------------------------------------------------------------
# Skills taxonomy — extend these lists to tune what the analyzer looks for.
# ---------------------------------------------------------------------------
SKILLS_DB = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "c",
        "go", "golang", "rust", "ruby", "php", "swift", "kotlin", "scala",
        "r", "matlab", "perl", "sql", "bash", "shell scripting",
    ],
    "Web & Frameworks": [
        "flask", "django", "fastapi", "react", "angular", "vue", "node.js",
        "nodejs", "express", "next.js", "spring", "spring boot", "rails",
        "asp.net", ".net", "html", "css", "sass", "tailwind", "bootstrap",
        "jquery", "graphql", "rest api", "restful api",
    ],
    "Data & ML": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "pandas", "numpy", "scikit-learn", "sklearn",
        "tensorflow", "pytorch", "keras", "opencv", "data analysis",
        "data science", "data visualization", "tableau", "power bi",
        "statistics", "predictive modeling", "llm", "generative ai",
    ],
    "Databases": [
        "mysql", "postgresql", "postgres", "mongodb", "redis", "sqlite",
        "oracle", "sql server", "cassandra", "dynamodb", "elasticsearch",
        "firebase",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
        "terraform", "jenkins", "ci/cd", "git", "github", "gitlab",
        "linux", "nginx", "microservices", "serverless", "ansible",
    ],
    "Tools & Practices": [
        "jira", "agile", "scrum", "kanban", "figma", "postman",
        "unit testing", "pytest", "junit", "tdd", "object oriented programming",
        "oop", "api design", "system design",
    ],
    "Soft Skills": [
        "communication", "leadership", "teamwork", "problem solving",
        "project management", "time management", "critical thinking",
        "collaboration", "mentoring", "presentation",
    ],
}

ALL_SKILLS = sorted(
    {skill for group in SKILLS_DB.values() for skill in group}, key=len, reverse=True
)

DEGREE_KEYWORDS = [
    "ph.d", "phd", "doctorate", "master of", "m.tech", "mtech", "m.s.", "msc",
    "mba", "bachelor of", "b.tech", "btech", "b.s.", "bsc", "b.e.", "associate degree",
]

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
LINKEDIN_RE = re.compile(r"(https?://)?(www\.)?linkedin\.com/in/[A-Za-z0-9\-_/]+", re.I)
GITHUB_RE = re.compile(r"(https?://)?(www\.)?github\.com/[A-Za-z0-9\-_/]+", re.I)
YEAR_RANGE_RE = re.compile(r"(19|20)\d{2}\s*(?:-|to|–|—)\s*((19|20)\d{2}|present|current)", re.I)
YEARS_EXPERIENCE_RE = re.compile(r"(\d+)\+?\s*years?\s+(?:of\s+)?experience", re.I)


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def extract_text(filepath, filename):
    """Dispatch to the right extractor based on file extension."""
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return _extract_pdf(filepath)
    if ext == "docx":
        return _extract_docx(filepath)
    if ext == "txt":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    raise ValueError(f"Unsupported file type: .{ext}")


def _extract_pdf(filepath):
    text = []
    with open(filepath, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text.append(page_text)
    return "\n".join(text)


def _extract_docx(filepath):
    document = docx.Document(filepath)
    return "\n".join(p.text for p in document.paragraphs)


# ---------------------------------------------------------------------------
# Tokenization helpers
# ---------------------------------------------------------------------------
def tokenize(text):
    words = re.findall(r"[a-zA-Z][a-zA-Z+.#-]*", text.lower())
    return [w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 1]


# ---------------------------------------------------------------------------
# Extraction functions
# ---------------------------------------------------------------------------
def extract_contact_info(text):
    email = EMAIL_RE.search(text)
    phone = PHONE_RE.search(text)
    linkedin = LINKEDIN_RE.search(text)
    github = GITHUB_RE.search(text)
    return {
        "email": email.group(0) if email else None,
        "phone": phone.group(0) if phone else None,
        "linkedin": linkedin.group(0) if linkedin else None,
        "github": github.group(0) if github else None,
    }


def extract_skills(text):
    """Match curated skills against the resume text (longest phrases first
    so e.g. 'machine learning' is caught before 'machine')."""
    lower = text.lower()
    found = {}
    for category, skills in SKILLS_DB.items():
        matches = []
        for skill in skills:
            pattern = r"(?<![a-zA-Z0-9+#])" + re.escape(skill) + r"(?![a-zA-Z0-9+#])"
            if re.search(pattern, lower):
                matches.append(skill)
        if matches:
            found[category] = sorted(matches)
    return found


def extract_education(text):
    lower = text.lower()
    found = [kw for kw in DEGREE_KEYWORDS if kw in lower]
    # de-duplicate near-synonyms (e.g. "phd" and "ph.d")
    seen, cleaned = set(), []
    for kw in found:
        key = kw.replace(".", "")
        if key not in seen:
            seen.add(key)
            cleaned.append(kw)
    return cleaned


def estimate_experience_years(text):
    """Prefer an explicit 'X years of experience' claim; otherwise fall
    back to summing distinct year ranges found in the text (e.g. work
    history entries like '2019 - 2022')."""
    explicit = YEARS_EXPERIENCE_RE.search(text)
    if explicit:
        return int(explicit.group(1)), "stated"

    ranges = YEAR_RANGE_RE.findall(text)
    if not ranges:
        return None, "unknown"

    years_covered = set()
    for match in YEAR_RANGE_RE.finditer(text):
        start = int(match.group(0)[:4])
        end_raw = match.group(2)
        end = 2026 if re.match(r"present|current", end_raw, re.I) else int(end_raw)
        if end >= start:
            years_covered.update(range(start, end + 1))
    return (len(years_covered) if years_covered else None), "estimated"


# ---------------------------------------------------------------------------
# Job description matching
# ---------------------------------------------------------------------------
def match_score(resume_text, job_description):
    """TF-IDF + cosine similarity between resume and job description,
    returned as a 0-100 percentage."""
    if not job_description or not job_description.strip():
        return None
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([resume_text, job_description])
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return round(score * 100, 1)


def missing_skills(resume_skills, job_description):
    """Skills mentioned in the job description but not found in the resume."""
    if not job_description:
        return []
    jd_lower = job_description.lower()
    resume_flat = {s for skills in resume_skills.values() for s in skills}
    missing = []
    for skill in ALL_SKILLS:
        pattern = r"(?<![a-zA-Z0-9+#])" + re.escape(skill) + r"(?![a-zA-Z0-9+#])"
        if re.search(pattern, jd_lower) and skill not in resume_flat:
            missing.append(skill)
    return sorted(missing)


def top_keywords(text, n=12):
    tokens = tokenize(text)
    counts = Counter(tokens)
    return counts.most_common(n)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def analyze_resume(text, job_description=None):
    skills = extract_skills(text)
    years, years_basis = estimate_experience_years(text)
    result = {
        "word_count": len(tokenize(text)),
        "contact": extract_contact_info(text),
        "skills": skills,
        "skill_count": sum(len(v) for v in skills.values()),
        "education": extract_education(text),
        "experience_years": years,
        "experience_basis": years_basis,
        "top_keywords": top_keywords(text),
    }
    if job_description:
        result["match_score"] = match_score(text, job_description)
        result["missing_skills"] = missing_skills(skills, job_description)
    else:
        result["match_score"] = None
        result["missing_skills"] = []
    return result

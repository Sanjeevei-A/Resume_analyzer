# Résumé Analyzer

A Flask web app that analyzes résumés (PDF, DOCX, or TXT) using NLP:
extracts contact info, skills, education, and estimated years of
experience, and — if you paste in a job description — scores how well
the résumé matches it and lists missing skills.

## How the NLP works

No large model downloads required (no `spacy download`, no `nltk.download`).
Everything runs on lightweight, well-understood techniques:

- **Skill extraction** — regex/keyword matching against a curated taxonomy
  in `nlp_analyzer.py` (`SKILLS_DB`), grouped into categories like
  Programming Languages, Web & Frameworks, Data & ML, Cloud & DevOps, etc.
- **Match scoring** — TF-IDF vectorization of the résumé and job description
  (scikit-learn), compared with cosine similarity, scaled to 0–100%.
- **Contact / links / dates** — regex extraction (email, phone, LinkedIn,
  GitHub, year ranges).
- **Experience estimate** — looks for an explicit "X years of experience"
  claim first, then falls back to summing distinct years covered by
  date ranges found in the text (e.g. "2019 – 2022").

## Setup

```bash
cd resume_analyzer
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Project structure

```
resume_analyzer/
├── app.py              # Flask routes and file upload handling
├── nlp_analyzer.py      # All NLP logic (extraction, scoring, matching)
├── requirements.txt
├── templates/
│   ├── index.html       # Upload form
│   └── result.html      # Analysis results
├── static/
│   └── style.css
└── uploads/              # Temp storage — files are deleted right after analysis
```

## Extending it

- **More skills**: add entries to `SKILLS_DB` in `nlp_analyzer.py` — no
  retraining needed, since matching is keyword/phrase based.
- **Better semantic matching**: swap the TF-IDF cosine similarity in
  `match_score()` for sentence embeddings (e.g. `sentence-transformers`)
  if you want matching that understands synonyms, not just shared words.
- **Persistent history**: `app.py` currently deletes uploads immediately
  after analysis. Add a database (SQLite is enough to start) if you want
  to store past analyses.
- **Batch mode**: loop `nlp.analyze_resume()` over multiple files to rank
  a stack of résumés against one job description.

## Notes

- Max upload size is 5 MB (`MAX_CONTENT_LENGTH` in `app.py`).
- Scanned/image-only PDFs won't extract text — this uses `PyPDF2`, not OCR.
- Set a real `SECRET_KEY` env var before deploying anywhere beyond localhost.

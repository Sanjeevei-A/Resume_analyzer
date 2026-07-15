"""
Resume Analyzer — Flask + NLP
Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
import uuid

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

import nlp_analyzer as nlp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "resume" not in request.files:
        flash("No file was uploaded.")
        return redirect(url_for("index"))

    file = request.files["resume"]
    if file.filename == "":
        flash("No file was selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")
        return redirect(url_for("index"))

    job_description = request.form.get("job_description", "").strip()

    # Save with a unique name to avoid collisions, then clean up after reading.
    safe_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(filepath)

    try:
        text = nlp.extract_text(filepath, safe_name)
        if not text or not text.strip():
            flash("Couldn't read any text from that file. If it's a scanned/image PDF, try a text-based version instead.")
            return redirect(url_for("index"))
        analysis = nlp.analyze_resume(text, job_description or None)
    except Exception as exc:  # noqa: BLE001 - surface a friendly error to the user
        flash(f"Something went wrong while analyzing the file: {exc}")
        return redirect(url_for("index"))
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

    return render_template(
        "result.html",
        filename=safe_name,
        analysis=analysis,
        job_description=job_description,
    )


@app.errorhandler(413)
def too_large(_e):
    flash("That file is too large — please upload something under 5 MB.")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)

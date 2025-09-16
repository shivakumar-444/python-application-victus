import os
from datetime import datetime
from flask import Flask, render_template, request, flash, redirect, url_for, send_file
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from flask_sqlalchemy import SQLAlchemy
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from werkzeug.security import generate_password_hash, check_password_hash
from processor import extract_text
from embedder import (
    create_or_update_faiss_index,
    load_faiss_index,
    get_similar_chunks,
)
from llm_handler import generate_response, is_educational_with_llm
from docx import Document as DocxDocument

# Initialize Flask app
app = Flask(__name__)
app.secret_key = "your_secret_key"
load_dotenv()

# Database setup
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///app.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

# Auth setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


# Models
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)


class Document(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(512), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Interaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    user_query = db.Column("query", db.Text, nullable=False)
    response = db.Column(db.Text)
    help_type = db.Column(db.String(64))
    rating = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


UPLOAD_ROOT = "data/uploaded_docs"
INDEX_ROOT = "data/faiss_index"
os.makedirs(UPLOAD_ROOT, exist_ok=True)
os.makedirs(INDEX_ROOT, exist_ok=True)


def _user_dirs(user_id: int):
    user_upload_dir = os.path.join(UPLOAD_ROOT, str(user_id))
    user_index_dir = os.path.join(INDEX_ROOT, str(user_id))
    os.makedirs(user_upload_dir, exist_ok=True)
    os.makedirs(user_index_dir, exist_ok=True)
    return user_upload_dir, user_index_dir


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if not username or not password:
            flash("Username and password are required.", "warning")
            return redirect(url_for("signup"))
        if User.query.filter_by(username=username).first():
            flash("Username already exists.", "error")
            return redirect(url_for("signup"))
        user = User(username=username)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        flash("Account created. Please log in.", "success")
        return redirect(url_for("login"))
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for("index"))
        flash("Invalid credentials.", "error")
        return redirect(url_for("login"))
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    response = None

    if request.method == "POST":
        interaction_type = request.form.get("interaction_type", "Select")
        help_type = request.form.get("help_type", "Select")
        query = (request.form.get("query") or "").strip()

        user_upload_dir, user_index_dir = _user_dirs(current_user.id)

        # Handle upload if selected
        uploaded_file = request.files.get("uploaded_file")
        if (
            interaction_type == "I have material to upload"
            and uploaded_file
            and uploaded_file.filename
        ):
            filename = secure_filename(uploaded_file.filename)
            file_path = os.path.join(user_upload_dir, filename)
            uploaded_file.save(file_path)
            db.session.add(
                Document(user_id=current_user.id, filename=filename, file_path=file_path)
            )
            db.session.commit()
            flash("✅ File uploaded successfully!", "success")

            extracted_text = extract_text(file_path)
            if extracted_text.strip():
                try:
                    num_chunks = create_or_update_faiss_index(extracted_text, user_index_dir)
                    flash(
                        f"🔍 {num_chunks} chunks added to your FAISS index.",
                        "info",
                    )
                except Exception as e:
                    flash(f"⚠️ Could not build FAISS index: {e}", "warning")
            else:
                flash("❌ No readable text found in the uploaded document.", "error")

        # Try to load FAISS index (if available)
        vector_db, embedding_model = load_faiss_index(user_index_dir)

        # Validate selections and query
        if help_type == "Select" or not query or interaction_type == "Select":
            flash("⚠️ Please select all required fields and enter a valid query.", "warning")
        else:
            try:
                is_edu = is_educational_with_llm(query)
            except Exception as e:
                # Do not block the user if classification fails; proceed with a warning
                flash(f"⚠️ Educational check failed: {e}. Proceeding anyway.", "warning")
                is_edu = True

            if not is_edu:
                flash("🚫 This assistant is only focused on educational topics.", "error")
            else:
                try:
                    if interaction_type == "Ask directly":
                        response = generate_response(query, [], help_type)
                    else:
                        fallback_to_direct = False
                        if vector_db is None or embedding_model is None:
                            flash(
                                "⚠️ Your FAISS index is missing. Answering with LLM only.",
                                "warning",
                            )
                            fallback_to_direct = True
                        else:
                            retrieved_chunks = get_similar_chunks(query, vector_db, embedding_model)
                            if retrieved_chunks:
                                response = generate_response(query, retrieved_chunks, help_type)
                            else:
                                flash(
                                    "⚠️ No relevant content found in your uploaded documents. Answering with LLM only.",
                                    "warning",
                                )
                                fallback_to_direct = True
                        if fallback_to_direct and not response:
                            response = generate_response(query, [], help_type)
                    if response:
                        record = Interaction(
                            user_id=current_user.id,
                            user_query=query,
                            response=response,
                            help_type=help_type,
                        )
                        db.session.add(record)
                        db.session.commit()
                    else:
                        flash("⚠️ No response generated. Please try rephrasing your query.", "warning")
                except Exception as e:
                    flash(f"🚫 LLM generation failed: {e}. Ensure GOOGLE_API_KEY is set in .env.", "error")

    return render_template("index.html", response=response)


@app.route("/history", methods=["GET"]) 
@login_required
def history():
    items = (
        Interaction.query.filter_by(user_id=current_user.id)
        .order_by(Interaction.created_at.desc())
        .all()
    )
    return render_template("history.html", items=items)


@app.route("/feedback", methods=["POST"]) 
@login_required
def feedback():
    interaction_id = request.form.get("interaction_id")
    rating = request.form.get("rating")
    if interaction_id and rating:
        item = Interaction.query.filter_by(id=int(interaction_id), user_id=current_user.id).first()
        if item:
            try:
                item.rating = int(rating)
                db.session.commit()
                flash("Thanks for your feedback!", "success")
            except Exception:
                flash("Invalid rating.", "error")
    return redirect(url_for("history"))


@app.route("/export/<int:interaction_id>") 
@login_required
def export(interaction_id: int):
    fmt = (request.args.get("format") or "txt").lower()
    item = Interaction.query.filter_by(id=interaction_id, user_id=current_user.id).first()
    if not item:
        flash("Item not found.", "error")
        return redirect(url_for("history"))
    base_name = f"export_{interaction_id}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
    out_dir = "data/exports"
    os.makedirs(out_dir, exist_ok=True)
    if fmt == "docx":
        path = os.path.join(out_dir, f"{base_name}.docx")
        doc = DocxDocument()
        doc.add_heading("AI-Generated Content", level=1)
        doc.add_paragraph(item.response or "")
        doc.save(path)
        return send_file(path, as_attachment=True)
    else:
        path = os.path.join(out_dir, f"{base_name}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(item.response or "")
        return send_file(path, as_attachment=True)


@app.route("/quiz", methods=["GET", "POST"]) 
@login_required
def quiz():
    content = None
    if request.method == "POST":
        topic = (request.form.get("topic") or "").strip()
        if not topic:
            flash("Provide a topic for quiz generation.", "warning")
        else:
            try:
                # Use retrieval if available to ground questions
                _, user_index_dir = _user_dirs(current_user.id)
                vector_db, embedding_model = load_faiss_index(user_index_dir)
                retrieved = []
                if vector_db and embedding_model:
                    retrieved = get_similar_chunks(topic, vector_db, embedding_model, top_k=8)
                prompt_help_type = "Exam Questions"
                content = generate_response(topic, retrieved, prompt_help_type)
            except Exception as e:
                flash(f"Quiz generation failed: {e}", "error")
    return render_template("quiz.html", content=content)


@app.route("/summarize", methods=["GET", "POST"]) 
@login_required
def summarize():
    summary = None
    if request.method == "POST":
        topic = (request.form.get("topic") or "").strip()
        if not topic:
            flash("Provide a topic or leave empty to summarize your docs.", "warning")
        try:
            _, user_index_dir = _user_dirs(current_user.id)
            vector_db, embedding_model = load_faiss_index(user_index_dir)
            retrieved = []
            if vector_db and embedding_model:
                retrieved = get_similar_chunks(topic or "Summarize", vector_db, embedding_model, top_k=12)
            # Use a summarization-style instruction
            summary = generate_response(
                topic or "Summarize the user's uploaded materials.", retrieved, "Topic Explanations"
            )
        except Exception as e:
            flash(f"Summarization failed: {e}", "error")
    return render_template("summarize.html", summary=summary)


@app.route("/visualize") 
@login_required
def visualize():
    # Simple keyword frequency from user's recent interactions
    items = (
        Interaction.query.filter_by(user_id=current_user.id)
        .order_by(Interaction.created_at.desc())
        .limit(50)
        .all()
    )
    text = "\n".join([(i.user_query or "") + "\n" + (i.response or "") for i in items])
    # Compute simple frequencies
    import re
    from collections import Counter

    tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
    common = Counter(tokens).most_common(20)
    labels = [w for w, _ in common]
    counts = [c for _, c in common]
    has_data = len(labels) > 0
    return render_template("visualize.html", labels=labels, counts=counts, has_data=has_data)


@app.route("/admin") 
@login_required
def admin():
    if not current_user.is_admin:
        flash("Admins only.", "error")
        return redirect(url_for("index"))
    users = User.query.count()
    docs = Document.query.count()
    interactions = Interaction.query.count()
    avg_rating = db.session.query(db.func.avg(Interaction.rating)).scalar()
    return render_template(
        "admin.html",
        users=users,
        docs=docs,
        interactions=interactions,
        avg_rating=round(avg_rating or 0, 2),
    )


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)

"""
Student Job & Internship Portal
Stack: Python Flask + SQLite + Bootstrap 5
Roles: student, company, admin
"""
import hashlib
import os
import re
import secrets
import time
import json
import smtplib
import sqlite3
from datetime import date, datetime, timedelta
from email.message import EmailMessage
from functools import wraps
from html import escape
from urllib.parse import quote

from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, g, send_from_directory, abort, Response, jsonify)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from confirmation_pdf import application_pdf
import agent
import ai
import charts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "portal.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXT = {"pdf", "doc", "docx"}

app = Flask(__name__)


def load_secret_key():
    """The secret key signs the login cookie. Use the SECRET_KEY environment variable (Render), otherwise a
    random key that is created once and saved in secret_key.txt (kept out of GitHub by .gitignore)."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = os.path.join(BASE_DIR, "secret_key.txt")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    with open(path) as f:
        return f.read().strip()


app.config["SECRET_KEY"] = load_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True    # JavaScript cannot read the login cookie
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"   # the cookie is not sent with forms from other websites
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max CV
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ------------------------------------------------------------------ security
SESSION_TIMEOUT = 30 * 60        # log out after 30 minutes without activity
MAX_FAILED_LOGINS = 5            # lock the account after 5 wrong passwords...
LOCKOUT_MINUTES = 15             # ...for 15 minutes


def csrf_token():
    """A random token per session. Every form sends it back, so other websites cannot submit forms for you."""
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(16)
    return session["csrf_token"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def security_checks():
    # 1. CSRF protection for every form / AJAX request that changes something
    if request.method == "POST":
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
        if not sent or not secrets.compare_digest(sent, session.get("csrf_token", "")):
            if request.is_json:
                return jsonify({"text": "Your session expired. Please refresh the page and try again.",
                                "trace": [], "jobs": [], "suggestions": []}), 400
            flash("Your session expired or the form was not valid. Please try again.", "warning")
            return redirect(request.referrer or url_for("index"))
    # 2. Automatic logout after 30 minutes of inactivity
    if "user_id" in session:
        now = time.time()
        if now - session.get("last_active", now) > SESSION_TIMEOUT:
            session.clear()
            flash("You were logged out after 30 minutes of inactivity. Please log in again.", "info")
            return redirect(url_for("login"))
        session["last_active"] = now


@app.after_request
def security_headers(response):
    response.headers["X-Frame-Options"] = "DENY"                 # no loading inside other sites (clickjacking)
    response.headers["X-Content-Type-Options"] = "nosniff"       # browser must trust the declared file type
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; font-src 'self' https://cdn.jsdelivr.net data:; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'self'")
    return response


def password_problem(pw):
    if len(pw) < 8:
        return "Password must be at least 8 characters."
    if not re.search(r"[A-Za-z]", pw) or not re.search(r"\d", pw):
        return "Password must contain both letters and numbers."
    return None


# ------------------------------------------------------------------ database
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('student','company','admin'))
);
CREATE TABLE IF NOT EXISTS students (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    course TEXT, institution TEXT, skills TEXT, cv_file TEXT
);
CREATE TABLE IF NOT EXISTS login_attempts (
    email TEXT PRIMARY KEY, failed INTEGER NOT NULL DEFAULT 0, locked_until REAL
);
CREATE TABLE IF NOT EXISTS password_resets (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS companies (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    company_name TEXT NOT NULL, industry TEXT, location TEXT,
    approved INTEGER NOT NULL DEFAULT 0, reg_number TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id INTEGER NOT NULL REFERENCES companies(user_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('Job','Internship','Learnership')),
    location TEXT NOT NULL,
    description TEXT NOT NULL,
    requirements TEXT,
    deadline TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (date('now'))
);
CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(user_id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'Pending',
    cover_note TEXT,
    date_applied TEXT NOT NULL DEFAULT (date('now')),
    interview_date TEXT,
    interview_time TEXT,
    interview_type TEXT,
    interview_location TEXT,
    interview_notes TEXT,
    applied_at TEXT,
    UNIQUE (job_id, student_id)
);
CREATE TABLE IF NOT EXISTS ml_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    label TEXT NOT NULL CHECK (label IN ('legit','scam')),
    source TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    subject TEXT NOT NULL,
    message TEXT NOT NULL,
    emailed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
"""

INTERVIEW_COLUMNS = ["interview_date", "interview_time", "interview_type", "interview_location", "interview_notes"]


def init_db():
    """Create tables and add demo data the first time the app runs."""
    db = sqlite3.connect(DB_PATH)
    db.executescript(SCHEMA)
    # Upgrade older databases that were created before interview scheduling existed
    existing = {row[1] for row in db.execute("PRAGMA table_info(applications)")}
    for col in INTERVIEW_COLUMNS + ["applied_at"]:
        if col not in existing:
            db.execute(f"ALTER TABLE applications ADD COLUMN {col} TEXT")
    if "reg_number" not in {row[1] for row in db.execute("PRAGMA table_info(companies)")}:
        db.execute("ALTER TABLE companies ADD COLUMN reg_number TEXT")
    job_cols = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
    for col, kind in [("scam_score", "REAL"), ("scam_reasons", "TEXT"), ("flagged", "INTEGER NOT NULL DEFAULT 0")]:
        if col not in job_cols:
            db.execute(f"ALTER TABLE jobs ADD COLUMN {col} {kind}")
    if db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        seed(db)
    # Train the AI model (dataset + admin feedback), then score any jobs that have no AI score yet
    train_ai(db)
    for job in db.execute("SELECT id, title, description, requirements FROM jobs WHERE scam_score IS NULL").fetchall():
        p, reasons = ai.detector.score(f"{job[1]}. {job[2]} {job[3] or ''}")
        db.execute("UPDATE jobs SET scam_score=?, scam_reasons=? WHERE id=?", (p, ", ".join(reasons), job[0]))
    db.commit()
    db.close()


def train_ai(db):
    feedback = [(r[0], r[1]) for r in db.execute("SELECT text, label FROM ml_feedback")]
    return ai.detector.train(feedback)


def job_ad_text(f):
    return f"{f['title']}. {f['description']} {f.get('requirements') or ''}"


# ------------------------------------------------------------------ email
MAIL_FILE = os.path.join(BASE_DIR, "email_settings.json")


def mail_settings():
    """Email settings come from email_settings.json (kept out of GitHub) or environment variables."""
    cfg = {"username": os.environ.get("MAIL_USERNAME", ""),
           "password": os.environ.get("MAIL_PASSWORD", ""),
           "server": os.environ.get("MAIL_SERVER", "smtp.gmail.com"),
           "port": int(os.environ.get("MAIL_PORT", 587)),
           "sender_name": "CareerLink SA"}
    if os.path.exists(MAIL_FILE):
        try:
            with open(MAIL_FILE, encoding="utf-8") as fh:
                cfg.update({k: v for k, v in json.load(fh).items() if v})
        except (ValueError, OSError):
            pass
    return cfg


def send_email(to, subject, text, html=None, attachments=None):
    """Send an email through Gmail (or any SMTP server). Returns (success, message)."""
    cfg = mail_settings()
    if not cfg["username"] or not cfg["password"] or cfg["username"].startswith("your"):
        return False, "email is not set up yet"
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f'{cfg["sender_name"]} <{cfg["username"]}>'
    msg["To"] = to
    msg.set_content(text)
    if html:
        msg.add_alternative(html, subtype="html")
    for filename, data in attachments or []:
        msg.add_attachment(data, maintype="application", subtype="pdf", filename=filename)
    try:
        with smtplib.SMTP(cfg["server"], int(cfg["port"]), timeout=15) as smtp:
            smtp.starttls()
            smtp.login(cfg["username"], cfg["password"].replace(" ", ""))
            smtp.send_message(msg)
        return True, "sent"
    except Exception as exc:  # show the reason to the company instead of crashing
        return False, str(exc)


def notify(user_id, email, subject, text, html=None, attachments=None):
    """Save the message to the student's in-app inbox and try to email it."""
    db = get_db()
    ok, info = send_email(email, subject, text, html, attachments)
    db.execute("INSERT INTO notifications (user_id, subject, message, emailed) VALUES (?,?,?,?)",
               (user_id, subject, text, 1 if ok else 0))
    return ok, info


def calendar_link(title, day, time_, location, details):
    """Google Calendar 'add event' link for a 1-hour interview (South African time)."""
    try:
        start = datetime.strptime(f"{day} {time_}", "%Y-%m-%d %H:%M")
    except ValueError:
        return None
    end = start + timedelta(hours=1)
    fmt = "%Y%m%dT%H%M%S"
    return ("https://calendar.google.com/calendar/render?action=TEMPLATE"
            f"&text={quote(title)}&dates={start.strftime(fmt)}/{end.strftime(fmt)}"
            f"&details={quote(details)}&location={quote(location or '')}&ctz=Africa/Johannesburg")


def pretty_date(day, time_=None):
    try:
        d = datetime.strptime(day, "%Y-%m-%d").strftime("%A, %d %B %Y")
    except (TypeError, ValueError):
        return day or ""
    return f"{d} at {time_}" if time_ else d


app.jinja_env.filters["pretty_date"] = pretty_date


def app_reference(app_row):
    year = (app_row["date_applied"] or str(date.today()))[:4]
    return f"CL-{year}-{app_row['id']:05d}"


app.jinja_env.filters["app_ref"] = app_reference


def load_application(app_id):
    return get_db().execute("""SELECT a.*, j.title, j.type, j.location, j.company_id, c.company_name,
                                     u.name AS student_name, u.email AS student_email
                              FROM applications a
                              JOIN jobs j ON j.id = a.job_id
                              JOIN companies c ON c.user_id = j.company_id
                              JOIN users u ON u.id = a.student_id
                              WHERE a.id = ?""", (app_id,)).fetchone()


def confirmation_pdf_bytes(a):
    """Build the Application Confirmation PDF for one application row (from load_application)."""
    if a["applied_at"]:
        submitted = datetime.strptime(a["applied_at"], "%Y-%m-%d %H:%M:%S")
        sub_date, sub_time = submitted.strftime("%A, %d %B %Y"), submitted.strftime("%H:%M:%S")
    else:
        sub_date, sub_time = pretty_date(a["date_applied"]), "-"
    info = {"reference": app_reference(a), "name": a["student_name"], "email": a["student_email"],
            "position": a["title"], "company": a["company_name"], "job_type": a["type"],
            "location": a["location"], "submitted_date": sub_date, "submitted_time": sub_time,
            "status": a["status"], "generated": datetime.now().strftime("%d %B %Y at %H:%M")}
    if a["interview_date"]:
        info.update(interview_when=pretty_date(a["interview_date"], a["interview_time"]),
                    interview_type=a["interview_type"], interview_location=a["interview_location"],
                    interview_notes=a["interview_notes"])
    return application_pdf(info)


def build_status_email(status, student_name, job_title, company, iv):
    """Return (subject, plain text, html) for a status change."""
    greeting = f"Dear {student_name},"
    sign = f"Kind regards,\n{company}\nvia CareerLink SA"
    if status == "Shortlisted" and iv.get("interview_date"):
        when = pretty_date(iv["interview_date"], iv.get("interview_time"))
        loc_label = "Link" if (iv.get("interview_type") or "").startswith("Online") else "Venue"
        lines = [f"Date & time: {when}", f"Interview type: {iv.get('interview_type') or '-'}",
                 f"{loc_label}: {iv.get('interview_location') or '-'}"]
        if iv.get("interview_notes"):
            lines.append(f"Notes: {iv['interview_notes']}")
        subject = f"Interview invitation: {job_title} at {company}"
        text = (f"{greeting}\n\nCongratulations! You have been shortlisted for the {job_title} position at "
                f"{company}, and we would like to invite you to an interview.\n\n" + "\n".join(lines) +
                "\n\nPlease bring a copy of your ID, CV and certificates. Reply to this email if you cannot attend.\n\n"
                + sign)
        cal = calendar_link(f"Interview: {job_title} ({company})", iv["interview_date"], iv.get("interview_time"),
                            iv.get("interview_location"), f"Interview for {job_title} at {company}")
        rows = "".join(f"<tr><td style='padding:4px 12px 4px 0;color:#555'><b>{l.split(':', 1)[0]}</b></td>"
                       f"<td style='padding:4px 0'>{l.split(':', 1)[1].strip()}</td></tr>" for l in lines)
        cal_btn = (f"<p><a href='{cal}' style='background:#f4b400;color:#000;padding:10px 16px;border-radius:6px;"
                   f"text-decoration:none;font-weight:bold'>Add to Google Calendar</a></p>") if cal else ""
        body = (f"<p>Congratulations! You have been <b>shortlisted</b> for the <b>{job_title}</b> position at "
                f"<b>{company}</b>, and we would like to invite you to an interview.</p>"
                f"<table style='border-collapse:collapse;margin:12px 0'>{rows}</table>{cal_btn}"
                "<p>Please bring a copy of your ID, CV and certificates. Reply to this email if you cannot attend.</p>")
    elif status == "Shortlisted":
        subject = f"You've been shortlisted: {job_title} at {company}"
        text = (f"{greeting}\n\nGood news! You have been shortlisted for the {job_title} position at {company}. "
                f"The company will contact you soon with interview details.\n\n{sign}")
        body = (f"<p>Good news! You have been <b>shortlisted</b> for the <b>{job_title}</b> position at "
                f"<b>{company}</b>. The company will contact you soon with interview details.</p>")
    elif status == "Accepted":
        subject = f"Congratulations! Offer for {job_title} at {company}"
        text = (f"{greeting}\n\nCongratulations! Your application for the {job_title} position at {company} has been "
                f"successful. The company will contact you about the next steps and your start date.\n\n{sign}")
        body = (f"<p>🎉 Congratulations! Your application for the <b>{job_title}</b> position at <b>{company}</b> "
                f"has been <b>successful</b>. The company will contact you about the next steps and your start date.</p>")
    elif status == "Rejected":
        subject = f"Update on your application: {job_title} at {company}"
        text = (f"{greeting}\n\nThank you for applying for the {job_title} position at {company}. Unfortunately, your "
                f"application was not successful this time. Please keep applying, as new opportunities are posted "
                f"on CareerLink SA every week.\n\n{sign}")
        body = (f"<p>Thank you for applying for the <b>{job_title}</b> position at <b>{company}</b>. Unfortunately, "
                f"your application was not successful this time. Please keep applying, as new opportunities are "
                f"posted on CareerLink SA every week.</p>")
    else:
        return None
    html = (f"<div style='font-family:Arial,sans-serif;max-width:560px;border:1px solid #ddd;border-radius:8px;overflow:hidden'>"
            f"<div style='background:#0b5d4b;color:#fff;padding:14px 20px;font-size:18px;font-weight:bold'>CareerLink SA</div>"
            f"<div style='padding:20px'><p>{greeting}</p>{body}"
            f"<p>{sign.replace(chr(10), '<br>')}</p></div></div>")
    return subject, text, html


def seed(db):
    pw = generate_password_hash("password123")
    today = date.today()

    def add_user(name, email, role):
        cur = db.execute("INSERT INTO users (name,email,password,role) VALUES (?,?,?,?)",
                         (name, email, pw, role))
        return cur.lastrowid

    add_user("System Admin", "admin@portal.com", "admin")

    companies = [
        ("Thandi Mokoena", "hr@techsa.co.za", "TechSA Solutions", "IT & Software", "Johannesburg", 1, "2015/123456/07"),
        ("Pieter van Wyk", "careers@capebank.co.za", "Cape Bank", "Finance", "Cape Town", 1, "1998/004512/06"),
        ("Sipho Ndlovu", "jobs@greenpower.co.za", "GreenPower Energy", "Renewable Energy", "Pretoria", 1, "2019/345678/07"),
        ("Ayesha Patel", "talent@durbanlogistics.co.za", "Durban Logistics", "Logistics", "Durban", 1, None),
        ("New Startup", "info@newstartup.co.za", "NewStartup (Pty) Ltd", "Marketing", "Gqeberha", 0, "2026/112233/07"),
    ]
    cids = []
    for n, e, cname, ind, loc, appr, reg in companies:
        uid = add_user(n, e, "company")
        db.execute("INSERT INTO companies (user_id,company_name,industry,location,approved,reg_number) VALUES (?,?,?,?,?,?)",
                   (uid, cname, ind, loc, appr, reg))
        cids.append(uid)

    jobs = [
        (0, "Junior Software Developer", "Job", "Johannesburg",
         "Join our dev team building web apps for SA clients.", "Python or Java, Git, Diploma/Degree in IT"),
        (0, "IT Support Intern", "Internship", "Johannesburg",
         "12-month internship supporting staff with hardware and software.", "N6/Diploma in IT, good communication"),
        (0, "Data Analyst Graduate", "Job", "Remote",
         "Analyse business data and build dashboards.", "SQL, Excel, Power BI is a plus"),
        (1, "Finance Graduate Programme", "Internship", "Cape Town",
         "Rotate across finance departments for 18 months.", "BCom Accounting/Finance"),
        (1, "Customer Service Learnership", "Learnership", "Cape Town",
         "NQF Level 4 learnership with monthly stipend.", "Matric, unemployed youth 18-35"),
        (2, "Electrical Engineering Intern", "Internship", "Pretoria",
         "Work on solar installation projects.", "BEng/Diploma Electrical Engineering"),
        (2, "Solar PV Technician", "Job", "Pretoria",
         "Install and maintain solar PV systems.", "Trade certificate, driver's licence"),
        (3, "Logistics Coordinator Intern", "Internship", "Durban",
         "Help manage shipments and warehouse operations.", "Diploma in Logistics/Supply Chain"),
        (3, "Fleet Admin Clerk", "Job", "Durban",
         "Manage vehicle records and driver schedules.", "Matric, Excel skills"),
        (0, "UI/UX Design Intern", "Internship", "Johannesburg",
         "Design screens for mobile and web apps.", "Figma, portfolio of work"),
    ]
    for i, (ci, title, typ, loc, desc, req) in enumerate(jobs):
        deadline = (today + timedelta(days=14 + i * 3)).isoformat()
        db.execute("""INSERT INTO jobs (company_id,title,type,location,description,requirements,deadline)
                      VALUES (?,?,?,?,?,?,?)""", (cids[ci], title, typ, loc, desc, req, deadline))

    students = [
        ("Lerato Dlamini", "lerato@student.ac.za", "Diploma in IT", "University of Johannesburg", "Python, HTML, SQL"),
        ("Kabelo Mahlangu", "kabelo@student.ac.za", "BCom Accounting", "UNISA", "Excel, Pastel, Communication"),
        ("Naledi Khumalo", "naledi@student.ac.za", "BEng Electrical", "Tshwane University of Technology", "AutoCAD, MATLAB"),
    ]
    sids = []
    for n, e, course, inst, skills in students:
        uid = add_user(n, e, "student")
        db.execute("INSERT INTO students VALUES (?,?,?,?,?)", (uid, course, inst, skills, None))
        sids.append(uid)

    db.execute("INSERT INTO applications (job_id,student_id,status) VALUES (1,?,'Shortlisted')", (sids[0],))
    db.execute("INSERT INTO applications (job_id,student_id,status) VALUES (2,?,'Pending')", (sids[0],))
    db.execute("INSERT INTO applications (job_id,student_id,status) VALUES (4,?,'Pending')", (sids[1],))
    db.execute("INSERT INTO applications (job_id,student_id,status) VALUES (6,?,'Accepted')", (sids[2],))


# ------------------------------------------------------------------ helpers
def login_required(role=None):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            if "user_id" not in session:
                flash("Please log in first.", "warning")
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                abort(403)
            return f(*args, **kwargs)
        return wrapper
    return decorator


def allowed_file(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED_EXT


@app.context_processor
def inject_user():
    return {"current_role": session.get("role"), "current_name": session.get("name")}


# ------------------------------------------------------------------ public pages
# CIPC company registration numbers look like 2015/123456/07 = year / number / company type
CIPC_TYPES = {"06": "Public company (Ltd)", "07": "Private company (Pty) Ltd", "08": "Non-profit company (NPC)",
              "09": "Personal liability company (Inc)", "10": "External company", "21": "Incorporated (Inc)",
              "23": "Close corporation (CC)", "24": "Co-operative"}


def check_reg_number(raw):
    """Check the FORMAT of a CIPC registration number. Returns (cleaned number, company type, error)."""
    reg = re.sub(r"\s", "", raw or "").replace("-", "/")
    m = re.fullmatch(r"((?:18|19|20)\d{2})/(\d{6})/(\d{2})", reg)
    if not m:
        return None, None, "Registration number must look like 2015/123456/07 (year / 6 digits / 2 digits)."
    if int(m.group(1)) > date.today().year:
        return None, None, "The year in the registration number cannot be in the future."
    if m.group(3) not in CIPC_TYPES:
        return None, None, f"'{m.group(3)}' is not a known CIPC company type (e.g. 07 = (Pty) Ltd, 23 = CC)."
    return reg, CIPC_TYPES[m.group(3)], None


app.jinja_env.globals["cipc_type"] = lambda reg: CIPC_TYPES.get((reg or "")[-2:], "")


def check_advert(text):
    """Run the fraud detector on pasted text and return a dict for the templates."""
    text = (text or "").strip()[:5000]
    if len(text) < 20:
        return {"text": text, "error": "Please paste a longer advert (at least a sentence)."}
    p, reasons = ai.detector.score(text)
    pct = min(99, max(1, round(p * 100)))  # never show 0% or 100%: the AI is never certain
    level = "scam" if p >= ai.SCAM_THRESHOLD else "suspicious" if p >= ai.SUSPICIOUS_THRESHOLD else "genuine"
    return {"text": text, "p": p, "pct": pct, "level": level, "reasons": reasons,
            "highlight": ai.detector.model.highlight(text), "share": whatsapp_warning(text, pct, level, reasons)}


def whatsapp_warning(text, pct, level, reasons):
    """A ready-made WhatsApp message so students can warn their friends and groups (wa.me link)."""
    if level == "genuine":
        return None
    snippet = " ".join(text.split())[:140] + ("..." if len(text) > 140 else "")
    head = "*JOB SCAM WARNING*" if level == "scam" else "*Suspicious job advert - be careful*"
    msg = (f"\u26a0\ufe0f {head}\n"
           f"CareerLink SA's AI says this advert is *{pct}% likely to be a scam*.\n"
           + (f"Warning signs: {', '.join(reasons)}.\n" if reasons else "")
           + f"Advert: \"{snippet}\"\n"
           "Never pay money to get a job. Check any advert for free: " + request.url_root)
    return "https://wa.me/?text=" + quote(msg)


@app.route("/", methods=["GET", "POST"])
def index():
    db = get_db()
    latest = db.execute("""SELECT j.*, c.company_name, c.reg_number FROM jobs j
                           JOIN companies c ON c.user_id = j.company_id
                           WHERE c.approved = 1 AND j.flagged = 0 AND j.deadline >= date('now')
                           ORDER BY j.id DESC LIMIT 6""").fetchall()
    stats = {
        "jobs": db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0],
        "companies": db.execute("SELECT COUNT(*) FROM companies WHERE approved=1").fetchone()[0],
        "students": db.execute("SELECT COUNT(*) FROM students").fetchone()[0],
    }
    check = check_advert(request.form.get("advert")) if request.method == "POST" else None
    return render_template("index.html", latest=latest, stats=stats, check=check)


# ------------------------------------------------------------------ CareerBot AI agent
def agent_tools():
    """The tools the agent is allowed to use. Each one is a normal function of this system."""
    db = get_db()
    open_jobs_sql = """SELECT j.*, c.company_name, c.reg_number FROM jobs j JOIN companies c ON c.user_id = j.company_id
                       WHERE c.approved = 1 AND j.flagged = 0 AND j.deadline >= date('now')"""

    def job_card(j, match=None):
        return {"title": j["title"], "company": j["company_name"], "location": j["location"], "type": j["type"],
                "deadline": j["deadline"], "url": url_for("job_detail", job_id=j["id"]),
                "match": match["score"] if match else None}

    def search_jobs(keywords, city, job_type):
        sql, params = open_jobs_sql, []
        if city:
            sql += " AND j.location LIKE ?"
            params.append(f"%{city}%")
        if job_type:
            sql += " AND j.type = ?"
            params.append(job_type)
        rows = db.execute(sql + " ORDER BY j.deadline", params).fetchall()
        if keywords:  # keep jobs that mention at least one keyword (using the same cleaning as the AI)
            rows = [j for j in rows if set(keywords) & set(ai.tokens(
                f"{j['title']} {j['description']} {j['requirements'] or ''} {j['company_name']}"))]
        return [job_card(j) for j in rows]

    def recommend_jobs():
        rows = db.execute(open_jobs_sql + " AND j.id NOT IN (SELECT job_id FROM applications WHERE student_id = ?)",
                          (session["user_id"],)).fetchall()
        return [job_card(j, m) for j, m in ai.recommend(student_profile_text(), rows) if m["score"] >= 15]

    def my_applications():
        return db.execute("""SELECT a.*, j.title, c.company_name FROM applications a JOIN jobs j ON j.id = a.job_id
                             JOIN companies c ON c.user_id = j.company_id
                             WHERE a.student_id = ? ORDER BY a.id DESC""", (session["user_id"],)).fetchall()

    def cities():
        return [r[0] for r in db.execute("SELECT DISTINCT location FROM jobs") if r[0]] + \
               ["Johannesburg", "Cape Town", "Durban", "Pretoria", "Gqeberha", "Bloemfontein",
                "Polokwane", "Thohoyandou", "Mbombela", "Remote"]

    def skill_gaps():
        rows = db.execute(open_jobs_sql).fetchall()
        return ai.skill_gaps(student_profile_text(), rows)

    return {"check_advert": check_advert, "search_jobs": search_jobs, "recommend_jobs": recommend_jobs,
            "skill_gaps": skill_gaps,
            "my_applications": my_applications, "cities": cities,
            "user_role": lambda: session.get("role"), "user_name": lambda: session.get("name", "")}


@app.route("/assistant")
def assistant():
    session.pop("agent_state", None)
    return render_template("assistant.html", suggestions=agent.SUGGESTIONS, intent_eval=agent.evaluate_intents())


@app.route("/assistant/message", methods=["POST"])
def assistant_message():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"text": "Please type a message.", "trace": [], "jobs": [], "suggestions": []})
    state = session.get("agent_state", {})
    result = agent.respond(message, state, agent_tools())
    session["agent_state"] = state
    if result.get("check"):
        c = result["check"]
        result["check"] = {"pct": c["pct"], "level": c["level"], "reasons": c["reasons"],
                           "highlight": c["highlight"], "share": c["share"]}
    return jsonify(result)


@app.route("/ai-lab", methods=["GET", "POST"])
def ai_lab():
    det = ai.detector
    check = check_advert(request.form.get("advert")) if request.method == "POST" else None
    comparison = det.comparison
    pct = lambda x: round(x * 100, 1)
    compare_svg = charts.grouped_bars(
        ["A. Cross-validation", "B. Test set", "C. New-style adverts"],
        [(r["name"], [pct(r["cv"]["accuracy"]), pct(r["test"]["accuracy"]), pct(r["shift"]["accuracy"])]) for r in comparison])
    curves = det.learning_curves()
    first = next(iter(curves.values()))
    curve_svg = charts.line_chart([x for x, _ in first], [(n, [pct(a) for _, a in pts]) for n, pts in curves.items()],
                                  x_title="Number of training adverts")
    words = ([(w, v) for w, v in det.model.top_indicators("scam", 10)] +
             [(w, -v) for w, v in det.model.top_indicators("legit", 8)])
    words_svg = charts.diverging_bars(sorted(words, key=lambda x: -x[1]))
    al = det.active_learning()
    active_svg = charts.line_chart(al["sizes"], [("Random labelling", [pct(a) for a in al["random"]]),
                                                 ("Active learning (least sure first)", [pct(a) for a in al["uncertainty"]])],
                                   lo=75, hi=100, step=5, x_title="Number of adverts labelled by a human")
    reach = lambda accs: next((n for n, a in zip(al["sizes"], accs) if a >= 0.95), None)
    i = min(5, len(al["sizes"]) - 1)  # compare after the 6th round
    al_stats = {"al_n": al["sizes"][i], "al_random_at": pct(al["random"][i]), "al_active_at": pct(al["uncertainty"][i]),
                "al_random_95": reach(al["random"]), "al_active_95": reach(al["uncertainty"])}
    return render_template("ai_lab.html", active=al, active_svg=active_svg, **al_stats, ml=det.metrics, comparison=comparison, check=check,
                           compare_svg=compare_svg, curve_svg=curve_svg, words_svg=words_svg,
                           original_rows=ai.ORIGINAL_STYLE_ROWS, threshold=ai.SCAM_THRESHOLD,
                           suspicious=ai.SUSPICIOUS_THRESHOLD)


@app.route("/jobs")
def jobs():
    q = request.args.get("q", "").strip()
    loc = request.args.get("location", "").strip()
    typ = request.args.get("type", "").strip()
    sql = """SELECT j.*, c.company_name, c.reg_number FROM jobs j
             JOIN companies c ON c.user_id = j.company_id
             WHERE c.approved = 1 AND j.flagged = 0 AND j.deadline >= date('now')"""
    params = []
    if q:
        sql += " AND (j.title LIKE ? OR j.description LIKE ? OR c.company_name LIKE ?)"
        params += [f"%{q}%"] * 3
    if loc:
        sql += " AND j.location LIKE ?"
        params.append(f"%{loc}%")
    if typ:
        sql += " AND j.type = ?"
        params.append(typ)
    sql += " ORDER BY j.deadline"
    results = get_db().execute(sql, params).fetchall()
    sort = request.args.get("sort", "")
    matches = {}
    profile_text = student_profile_text()
    if profile_text:
        all_open = get_db().execute("""SELECT j.* FROM jobs j JOIN companies c ON c.user_id = j.company_id
                                       WHERE c.approved = 1 AND j.flagged = 0 AND j.deadline >= date('now')""").fetchall()
        matches = {j["id"]: m for j, m in ai.recommend(profile_text, all_open)}
        if sort == "match":
            results = sorted(results, key=lambda j: matches.get(j["id"], {"score": 0})["score"], reverse=True)
    return render_template("jobs.html", jobs=results, q=q, loc=loc, typ=typ, matches=matches, sort=sort)


def student_profile_text(student_id=None):
    """Course + skills of a student, used by the AI recommender."""
    if student_id is None:
        if session.get("role") != "student":
            return ""
        student_id = session["user_id"]
    row = get_db().execute("SELECT course, skills FROM students WHERE user_id=?", (student_id,)).fetchone()
    return f"{row['course'] or ''} {row['skills'] or ''}".strip() if row else ""


@app.route("/jobs/<int:job_id>")
def job_detail(job_id):
    db = get_db()
    job = db.execute("""SELECT j.*, c.company_name, c.industry, c.reg_number FROM jobs j
                        JOIN companies c ON c.user_id = j.company_id WHERE j.id = ?""",
                     (job_id,)).fetchone()
    if not job:
        abort(404)
    if job["flagged"] and not (session.get("role") == "admin" or
                               (session.get("role") == "company" and session.get("user_id") == job["company_id"])):
        abort(404)
    applied = None
    match_info = None
    if session.get("role") == "student":
        applied = db.execute("SELECT * FROM applications WHERE job_id=? AND student_id=?",
                             (job_id, session["user_id"])).fetchone()
        profile_text = student_profile_text()
        if profile_text:
            all_open = db.execute("""SELECT j.* FROM jobs j JOIN companies c ON c.user_id = j.company_id
                                     WHERE c.approved = 1 AND j.flagged = 0""").fetchall()
            match_info = next((m for j, m in ai.recommend(profile_text, all_open) if j["id"] == job_id), None)
    return render_template("job_detail.html", job=job, applied=applied, match=match_info)


# ------------------------------------------------------------------ auth
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        f = request.form
        role = f.get("role")
        name, email, pw = f.get("name", "").strip(), f.get("email", "").strip().lower(), f.get("password", "")
        if role not in ("student", "company") or not name or not email:
            flash("Please fill in all fields.", "danger")
            return render_template("register.html", form=f)
        if password_problem(pw):
            flash(password_problem(pw), "danger")
            return render_template("register.html", form=f)
        reg = None
        if role == "company":
            reg, _, error = check_reg_number(f.get("reg_number"))
            if error:
                flash(error, "danger")
                return render_template("register.html", form=f)
        db = get_db()
        if db.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
            flash("That email is already registered.", "danger")
            return render_template("register.html", form=f)
        cur = db.execute("INSERT INTO users (name,email,password,role) VALUES (?,?,?,?)",
                         (name, email, generate_password_hash(pw), role))
        uid = cur.lastrowid
        if role == "student":
            db.execute("INSERT INTO students (user_id,course,institution,skills) VALUES (?,?,?,?)",
                       (uid, f.get("course"), f.get("institution"), f.get("skills")))
            flash("Account created! Please log in.", "success")
        else:
            db.execute("INSERT INTO companies (user_id,company_name,industry,location,reg_number) VALUES (?,?,?,?,?)",
                       (uid, f.get("company_name") or name, f.get("industry"), f.get("location"), reg))
            flash("Company registered! An admin must approve your account before you can post jobs.", "info")
        db.commit()
        return redirect(url_for("login"))
    return render_template("register.html", form={})


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        db = get_db()
        email = request.form.get("email", "").strip().lower()
        attempt = db.execute("SELECT * FROM login_attempts WHERE email=?", (email,)).fetchone()
        if attempt and attempt["locked_until"] and attempt["locked_until"] > time.time():
            minutes = int((attempt["locked_until"] - time.time()) // 60) + 1
            flash(f"Too many wrong passwords. This account is locked for {minutes} more minute(s).", "danger")
            return render_template("login.html")
        user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password"], request.form.get("password", "")):
            db.execute("DELETE FROM login_attempts WHERE email=?", (email,))
            db.commit()
            session.clear()
            session.update(user_id=user["id"], role=user["role"], name=user["name"], last_active=time.time())
            flash(f"Welcome back, {user['name']}!", "success")
            return redirect(url_for("dashboard"))
        failed = (attempt["failed"] if attempt else 0) + 1
        if failed >= MAX_FAILED_LOGINS:
            db.execute("INSERT OR REPLACE INTO login_attempts (email, failed, locked_until) VALUES (?, 0, ?)",
                       (email, time.time() + LOCKOUT_MINUTES * 60))
            flash(f"Too many wrong passwords. For your safety this account is locked for {LOCKOUT_MINUTES} minutes.",
                  "danger")
        else:
            db.execute("INSERT OR REPLACE INTO login_attempts (email, failed, locked_until) VALUES (?, ?, NULL)",
                       (email, failed))
            flash(f"Incorrect email or password. {MAX_FAILED_LOGINS - failed} attempt(s) left before the account "
                  "is locked.", "danger")
        db.commit()
    return render_template("login.html")


# ------------------------------------------------------------------ forgot password
RESET_MINUTES = 30  # a reset link works for 30 minutes and only once


def hash_token(token):
    """Only a SHA-256 hash of the reset token is stored, so a stolen database cannot be used to reset passwords."""
    return hashlib.sha256(token.encode()).hexdigest()


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        db = get_db()
        user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user:
            token = secrets.token_urlsafe(32)
            db.execute("DELETE FROM password_resets WHERE user_id=? OR expires < ?", (user["id"], time.time()))
            db.execute("INSERT INTO password_resets (token_hash, user_id, expires) VALUES (?,?,?)",
                       (hash_token(token), user["id"], time.time() + RESET_MINUTES * 60))
            db.commit()
            link = url_for("reset_password", token=token, _external=True)
            text = (f"Hi {user['name']},\n\nSomeone asked to reset your CareerLink SA password.\n"
                    f"Open this link to choose a new password (it works once, for {RESET_MINUTES} minutes):\n\n{link}\n\n"
                    "If this wasn't you, ignore this email. Your password stays the same.\n\nCareerLink SA")
            html = (f"<p>Hi {escape(user['name'])},</p><p>Someone asked to reset your CareerLink SA password.</p>"
                    f'<p><a href="{link}" style="background:#0d6efd;color:#fff;padding:10px 18px;border-radius:6px;'
                    f'text-decoration:none">Choose a new password</a></p>'
                    f"<p>The link works once, for {RESET_MINUTES} minutes. If this wasn't you, ignore this email. "
                    "Your password stays the same.</p>")
            ok, info = send_email(user["email"], "Reset your CareerLink SA password", text, html)
            if not ok:  # e.g. no internet or email not set up: the link is shown only in the server window
                print(f"\n[Password reset] Email not sent ({info}). Reset link for {email}:\n{link}\n", flush=True)
        # Same message whether the email exists or not, so nobody can find out who has an account
        flash("If that email is registered, we've sent a password reset link to it. "
              f"The link works for {RESET_MINUTES} minutes. Check your spam folder too.", "info")
        return redirect(url_for("login"))
    return render_template("forgot_password.html")


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    db = get_db()
    row = db.execute("""SELECT r.user_id, r.expires, u.email, u.name FROM password_resets r
                        JOIN users u ON u.id = r.user_id WHERE r.token_hash=?""", (hash_token(token),)).fetchone()
    if not row or row["expires"] < time.time():
        flash("This reset link is invalid or has expired. Please ask for a new one.", "danger")
        return redirect(url_for("forgot_password"))
    if request.method == "POST":
        pw, confirm = request.form.get("password", ""), request.form.get("confirm", "")
        problem = password_problem(pw) or (None if pw == confirm else "The two passwords do not match.")
        if problem:
            flash(problem, "danger")
            return render_template("reset_password.html", token=token, name=row["name"])
        db.execute("UPDATE users SET password=? WHERE id=?", (generate_password_hash(pw), row["user_id"]))
        db.execute("DELETE FROM password_resets WHERE user_id=?", (row["user_id"],))  # link can't be reused
        db.execute("DELETE FROM login_attempts WHERE email=?", (row["email"],))     # also unlocks the account
        db.commit()
        send_email(row["email"], "Your CareerLink SA password was changed",
                   f"Hi {row['name']},\n\nYour CareerLink SA password was just changed. If this wasn't you, "
                   "reset it again straight away and tell the admin.\n\nCareerLink SA")
        session.clear()
        flash("Your password has been changed. Please log in with your new password.", "success")
        return redirect(url_for("login"))
    return render_template("reset_password.html", token=token, name=row["name"])


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required()
def dashboard():
    return redirect(url_for({"student": "student_dashboard",
                             "company": "company_dashboard",
                             "admin": "admin_dashboard"}[session["role"]]))


# ------------------------------------------------------------------ student
@app.route("/student")
@login_required("student")
def student_dashboard():
    db = get_db()
    apps = db.execute("""SELECT a.*, j.title, j.type, c.company_name FROM applications a
                         JOIN jobs j ON j.id = a.job_id
                         JOIN companies c ON c.user_id = j.company_id
                         WHERE a.student_id = ? ORDER BY a.id DESC""",
                      (session["user_id"],)).fetchall()
    profile = db.execute("SELECT * FROM students WHERE user_id=?", (session["user_id"],)).fetchone()
    inbox = db.execute("SELECT * FROM notifications WHERE user_id=? ORDER BY id DESC LIMIT 10",
                       (session["user_id"],)).fetchall()
    open_jobs = db.execute("""SELECT j.*, c.company_name, c.reg_number FROM jobs j JOIN companies c ON c.user_id = j.company_id
                              WHERE c.approved = 1 AND j.flagged = 0 AND j.deadline >= date('now')
                              AND j.id NOT IN (SELECT job_id FROM applications WHERE student_id = ?)""",
                           (session["user_id"],)).fetchall()
    student_text = student_profile_text()
    recs = [(j, m) for j, m in ai.recommend(student_text, open_jobs, top_n=3) if m["score"] > 0]
    gaps = ai.skill_gaps(student_text, open_jobs) if profile and profile["skills"] else []
    return render_template("student_dashboard.html", apps=apps, profile=profile, inbox=inbox, recs=recs, gaps=gaps)


@app.route("/student/profile", methods=["GET", "POST"])
@login_required("student")
def student_profile():
    db = get_db()
    uid = session["user_id"]
    if request.method == "POST":
        f = request.form
        db.execute("UPDATE students SET course=?, institution=?, skills=? WHERE user_id=?",
                   (f.get("course"), f.get("institution"), f.get("skills"), uid))
        cv = request.files.get("cv")
        if cv and cv.filename:
            if not allowed_file(cv.filename):
                flash("CV must be a PDF or Word document.", "danger")
                return redirect(url_for("student_profile"))
            fname = secure_filename(f"cv_{uid}_{cv.filename}")
            cv.save(os.path.join(UPLOAD_FOLDER, fname))
            db.execute("UPDATE students SET cv_file=? WHERE user_id=?", (fname, uid))
        db.commit()
        flash("Profile updated.", "success")
        return redirect(url_for("student_dashboard"))
    profile = db.execute("SELECT * FROM students WHERE user_id=?", (uid,)).fetchone()
    return render_template("student_profile.html", profile=profile)


@app.route("/jobs/<int:job_id>/apply", methods=["POST"])
@login_required("student")
def apply(job_id):
    db = get_db()
    job = db.execute("SELECT * FROM jobs WHERE id=? AND flagged = 0 AND deadline >= date('now')", (job_id,)).fetchone()
    if not job:
        flash("This job is closed or does not exist.", "danger")
        return redirect(url_for("jobs"))
    try:
        cur = db.execute("INSERT INTO applications (job_id,student_id,cover_note,applied_at) VALUES (?,?,?,?)",
                         (job_id, session["user_id"], request.form.get("cover_note"),
                          datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    except sqlite3.IntegrityError:
        flash("You have already applied for this job.", "warning")
        return redirect(url_for("job_detail", job_id=job_id))

    a = load_application(cur.lastrowid)
    ref = app_reference(a)
    subject = f"Application received: {a['title']} at {a['company_name']} (Ref {ref})"
    text = (f"Dear {a['student_name']},\n\nThank you for applying for the {a['title']} position at "
            f"{a['company_name']}. Your application was submitted successfully.\n\n"
            f"Application reference: {ref}\n\nYour application confirmation is attached as a PDF. "
            f"We will email you when the company updates your application.\n\nKind regards,\nCareerLink SA")
    html = (f"<div style='font-family:Arial,sans-serif;max-width:560px;border:1px solid #ddd;border-radius:8px;overflow:hidden'>"
            f"<div style='background:#0b5d4b;color:#fff;padding:14px 20px;font-size:18px;font-weight:bold'>CareerLink SA</div>"
            f"<div style='padding:20px'><p>Dear {a['student_name']},</p>"
            f"<p>Thank you for applying for the <b>{a['title']}</b> position at <b>{a['company_name']}</b>. "
            f"Your application was <b style='color:#198754'>submitted successfully</b>.</p>"
            f"<p style='font-size:16px'>Application reference: <b>{ref}</b></p>"
            f"<p>Your application confirmation is attached as a PDF. We will email you when the company "
            f"updates your application.</p><p>Kind regards,<br>CareerLink SA</p></div></div>")
    ok, _ = notify(a["student_id"], a["student_email"], subject, text, html,
                   [(f"Application-Confirmation-{ref}.pdf", confirmation_pdf_bytes(a))])
    db.commit()
    flash(f"Application submitted! Your reference number is {ref}."
          + (" A confirmation PDF was emailed to you." if ok else " Download your confirmation PDF below."), "success")
    return redirect(url_for("job_detail", job_id=job_id))


@app.route("/applications/<int:app_id>/confirmation.pdf")
@login_required()
def confirmation(app_id):
    a = load_application(app_id)
    if not a:
        abort(404)
    role, uid = session["role"], session["user_id"]
    if not (role == "admin" or (role == "student" and a["student_id"] == uid)
            or (role == "company" and a["company_id"] == uid)):
        abort(403)
    name = f"Application-Confirmation-{app_reference(a)}.pdf"
    return Response(confirmation_pdf_bytes(a), mimetype="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{name}"'})


# ------------------------------------------------------------------ company
def current_company():
    return get_db().execute("SELECT * FROM companies WHERE user_id=?", (session["user_id"],)).fetchone()


@app.route("/company")
@login_required("company")
def company_dashboard():
    db = get_db()
    jobs_list = db.execute("""SELECT j.*, (SELECT COUNT(*) FROM applications a WHERE a.job_id=j.id) AS applicants
                              FROM jobs j WHERE company_id=? ORDER BY j.id DESC""",
                           (session["user_id"],)).fetchall()
    return render_template("company_dashboard.html", company=current_company(), jobs=jobs_list)


@app.route("/company/post", methods=["GET", "POST"])
@login_required("company")
def post_job():
    company = current_company()
    if not company["approved"]:
        flash("Your company is waiting for admin approval.", "warning")
        return redirect(url_for("company_dashboard"))
    if request.method == "POST":
        f = request.form
        if not all([f.get("title"), f.get("type"), f.get("location"), f.get("description"), f.get("deadline")]):
            flash("Please fill in all required fields.", "danger")
            return render_template("post_job.html", form=f)
        p, reasons = ai.detector.score(job_ad_text(f))
        flagged = 1 if p >= ai.SCAM_THRESHOLD else 0
        get_db().execute("""INSERT INTO jobs (company_id,title,type,location,description,requirements,deadline,
                                             scam_score,scam_reasons,flagged)
                            VALUES (?,?,?,?,?,?,?,?,?,?)""",
                         (session["user_id"], f["title"], f["type"], f["location"], f["description"],
                          f.get("requirements"), f["deadline"], p, ", ".join(reasons), flagged))
        get_db().commit()
        if flagged:
            flash(f"Your job was held for review by our AI fraud check ({p:.0%} risk). An admin will review it "
                  f"before it is published.", "warning")
        else:
            flash("Job posted successfully! It passed the AI fraud check.", "success")
        return redirect(url_for("company_dashboard"))
    return render_template("post_job.html", form={})


@app.route("/company/jobs/<int:job_id>/delete", methods=["POST"])
@login_required("company")
def delete_job(job_id):
    db = get_db()
    db.execute("DELETE FROM jobs WHERE id=? AND company_id=?", (job_id, session["user_id"]))
    db.commit()
    flash("Job deleted.", "info")
    return redirect(url_for("company_dashboard"))


@app.route("/company/jobs/<int:job_id>/applicants")
@login_required("company")
def applicants(job_id):
    db = get_db()
    job = db.execute("SELECT * FROM jobs WHERE id=? AND company_id=?", (job_id, session["user_id"])).fetchone()
    if not job:
        abort(404)
    apps = db.execute("""SELECT a.*, u.name, u.email, s.course, s.institution, s.skills, s.cv_file
                         FROM applications a
                         JOIN users u ON u.id = a.student_id
                         JOIN students s ON s.user_id = a.student_id
                         WHERE a.job_id = ? ORDER BY a.id""", (job_id,)).fetchall()
    # AI ranking: score every applicant against this job
    all_jobs = db.execute("SELECT * FROM jobs").fetchall()
    index = ai.TfidfIndex([ai.job_text(j) for j in all_jobs])
    matches = {a["id"]: ai.match(f"{a['course'] or ''} {a['skills'] or ''}", job, index) for a in apps}
    sort = request.args.get("sort", "match")
    if sort == "match":
        apps = sorted(apps, key=lambda a: matches[a["id"]]["score"], reverse=True)
    return render_template("applicants.html", job=job, apps=apps, matches=matches, sort=sort)


@app.route("/company/applications/<int:app_id>/status", methods=["POST"])
@login_required("company")
def update_status(app_id):
    f = request.form
    status = f.get("status")
    if status not in ("Pending", "Shortlisted", "Accepted", "Rejected"):
        abort(400)
    db = get_db()
    row = db.execute("""SELECT a.*, j.title, c.company_name, u.name AS student_name, u.email AS student_email
                        FROM applications a
                        JOIN jobs j ON j.id = a.job_id
                        JOIN companies c ON c.user_id = j.company_id
                        JOIN users u ON u.id = a.student_id
                        WHERE a.id=? AND j.company_id=?""", (app_id, session["user_id"])).fetchone()
    if not row:
        abort(404)

    iv = {c: (f.get(c) or "").strip() or None for c in INTERVIEW_COLUMNS}
    if status == "Shortlisted":
        if bool(iv["interview_date"]) != bool(iv["interview_time"]):
            flash("Please give both an interview date and a time (or leave both empty).", "danger")
            return redirect(url_for("applicants", job_id=row["job_id"]))
    else:
        iv = {c: row[c] for c in INTERVIEW_COLUMNS}  # keep existing interview details

    changed = status != row["status"] or any(iv[c] != row[c] for c in INTERVIEW_COLUMNS)
    db.execute("""UPDATE applications SET status=?, interview_date=?, interview_time=?, interview_type=?,
                  interview_location=?, interview_notes=? WHERE id=?""",
               (status, iv["interview_date"], iv["interview_time"], iv["interview_type"],
                iv["interview_location"], iv["interview_notes"], app_id))

    msg = f"Status updated to {status}."
    category = "success"
    content = build_status_email(status, row["student_name"], row["title"], row["company_name"], iv) if changed else None
    if content:
        db.commit()  # save first so the attached PDF shows the new status
        a = load_application(app_id)
        ok, info = notify(row["student_id"], row["student_email"], *content,
                          [(f"Application-Status-{app_reference(a)}.pdf", confirmation_pdf_bytes(a))])
        if ok:
            msg += f" 📧 Email sent to {row['student_email']}."
        else:
            msg += f" The student was notified on their dashboard, but the email was not sent ({info})."
            category = "warning"
    db.commit()
    flash(msg, category)
    return redirect(url_for("applicants", job_id=row["job_id"]))


@app.route("/admin/test-email", methods=["POST"])
@login_required("admin")
def test_email():
    to = request.form.get("to", "").strip()
    ok, info = send_email(to, "CareerLink SA test email",
                          "If you can read this, CareerLink SA email notifications are working.")
    flash(f"Test email sent to {to}." if ok else f"Email failed: {info}", "success" if ok else "danger")
    return redirect(url_for("admin_dashboard"))


@app.route("/uploads/<path:filename>")
@login_required()
def uploaded_file(filename):
    if session["role"] == "student":
        own = get_db().execute("SELECT 1 FROM students WHERE user_id=? AND cv_file=?",
                               (session["user_id"], filename)).fetchone()
        if not own:
            abort(403)
    return send_from_directory(UPLOAD_FOLDER, filename)


# ------------------------------------------------------------------ admin
@app.route("/admin")
@login_required("admin")
def admin_dashboard(ai_check=None):
    db = get_db()
    count = lambda sql: db.execute(sql).fetchone()[0]
    stats = {
        "students": count("SELECT COUNT(*) FROM students"),
        "companies": count("SELECT COUNT(*) FROM companies"),
        "jobs": count("SELECT COUNT(*) FROM jobs"),
        "applications": count("SELECT COUNT(*) FROM applications"),
    }
    by_status = db.execute("SELECT status, COUNT(*) n FROM applications GROUP BY status").fetchall()
    companies = db.execute("""SELECT c.*, u.email, u.name FROM companies c
                              JOIN users u ON u.id = c.user_id ORDER BY c.approved, c.company_name""").fetchall()
    all_jobs = db.execute("""SELECT j.*, c.company_name, c.reg_number FROM jobs j
                             JOIN companies c ON c.user_id = j.company_id ORDER BY j.id DESC""").fetchall()
    students = db.execute("""SELECT u.id, u.name, u.email, s.course, s.institution FROM users u
                             JOIN students s ON s.user_id = u.id ORDER BY u.name""").fetchall()
    cfg = mail_settings()
    email_ready = bool(cfg["username"] and cfg["password"] and not cfg["username"].startswith("your"))
    flagged = [j for j in all_jobs if j["flagged"]]
    feedback_count = count("SELECT COUNT(*) FROM ml_feedback")
    # Active learning: show the live jobs the AI is least sure about, so the admin labels the most useful ones first
    labelled = {r[0] for r in db.execute("SELECT text FROM ml_feedback")}
    unsure = []
    for j in all_jobs:
        text = job_ad_text(dict(j))
        if j["flagged"] or text in labelled:
            continue
        p, reasons = ai.detector.score(text)
        if ai.uncertainty(p) >= 0.25:  # between about 12% and 88%
            unsure.append({"job": j, "p": p, "u": ai.uncertainty(p), "reasons": reasons})
    unsure = sorted(unsure, key=lambda x: -x["u"])[:5]
    return render_template("admin_dashboard.html", unsure=unsure, stats=stats, by_status=by_status,
                           companies=companies, jobs=all_jobs, students=students,
                           email_ready=email_ready, email_from=cfg["username"],
                           flagged=flagged, ml=ai.detector.metrics, feedback_count=feedback_count,
                           threshold=ai.SCAM_THRESHOLD, ai_check=ai_check,
                           indicators=ai.detector.model.top_indicators(n=12))


@app.route("/admin/ai/check", methods=["POST"])
@login_required("admin")
def ai_check():
    text = request.form.get("advert", "").strip()
    if not text:
        return redirect(url_for("admin_dashboard"))
    p, reasons = ai.detector.score(text)
    return admin_dashboard(ai_check={"text": text, "p": p, "reasons": reasons})


@app.route("/admin/ai/jobs/<int:job_id>/<decision>", methods=["POST"])
@login_required("admin")
def ai_review(job_id, decision):
    """Admin confirms the AI's decision. The answer becomes new training data (the model learns)."""
    if decision not in ("legit", "scam"):
        abort(400)
    db = get_db()
    job = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not job:
        abort(404)
    text = job_ad_text(dict(job))
    db.execute("INSERT INTO ml_feedback (text, label, source) VALUES (?,?,?)", (text, decision, "admin review"))
    if decision == "legit":
        db.execute("UPDATE jobs SET flagged = 0 WHERE id=?", (job_id,))
        msg = f"'{job['title']}' confirmed as genuine."
    else:
        db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        msg = f"'{job['title']}' removed as a scam."
    db.commit()
    m = train_ai(db)
    flash(f"{msg} The AI model was retrained with your feedback "
          f"({m['train_samples']} training examples).", "success")
    return redirect(url_for("admin_dashboard") + "#ai")


@app.route("/admin/ai/retrain", methods=["POST"])
@login_required("admin")
def ai_retrain():
    m = train_ai(get_db())
    flash(f"Model retrained on {m['train_samples']} examples. Cross-validation accuracy "
          f"{m['cv']['accuracy']:.0%}, test accuracy {m['test']['accuracy']:.0%}.", "success")
    return redirect(url_for("admin_dashboard") + "#ai")


@app.route("/admin/companies/<int:cid>/toggle", methods=["POST"])
@login_required("admin")
def toggle_company(cid):
    db = get_db()
    db.execute("UPDATE companies SET approved = 1 - approved WHERE user_id=?", (cid,))
    db.commit()
    flash("Company approval updated.", "success")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/jobs/<int:job_id>/delete", methods=["POST"])
@login_required("admin")
def admin_delete_job(job_id):
    db = get_db()
    db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
    db.commit()
    flash("Job removed.", "info")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/users/<int:uid>/delete", methods=["POST"])
@login_required("admin")
def admin_delete_user(uid):
    db = get_db()
    db.execute("DELETE FROM users WHERE id=? AND role!='admin'", (uid,))
    db.commit()
    flash("User removed.", "info")
    return redirect(url_for("admin_dashboard"))


@app.errorhandler(403)
def forbidden(e):
    return render_template("error.html", code=403, msg="You don't have access to this page."), 403


@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", code=404, msg="Page not found."), 404


init_db()
ai.detector.warm_up()

if __name__ == "__main__":
    # Debug mode shows code details on errors, so it is OFF unless you ask for it: set FLASK_DEBUG=1
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")

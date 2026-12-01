# CareerLink SA – Student Job & Internship Portal

A web system that connects students and graduates with verified companies offering jobs, internships and learnerships.

**Stack:** Python (Flask) · SQLite · HTML + Bootstrap 5 · Jinja2 · GitHub · Render

## Features
| Role | What they can do |
|---|---|
| **Student** | Register, build profile, upload CV, search/filter jobs, apply, track application status |
| **Company** | Register (needs admin approval), post/delete jobs, view applicants + CVs, update status (Pending → Shortlisted → Accepted/Rejected) |
| **Admin** | Approve/suspend companies, remove jobs and users, view system statistics |

## Demo accounts (password for all: `password123`)
| Role | Email |
|---|---|
| Student | lerato@student.ac.za |
| Company | hr@techsa.co.za |
| Admin | admin@portal.com |
| Company (not yet approved) | info@newstartup.co.za |

---

## 1. Run it on your laptop (Windows Command Prompt)

**Install first (once):**
- Python 3: https://www.python.org/downloads/ → tick **"Add Python to PATH"** during install
- Git: https://git-scm.com/download/win

Unzip the project, then open **Command Prompt** and run:

```cmd
cd %USERPROFILE%\Downloads\job-portal
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open your browser at **http://127.0.0.1:5000**

- Stop the server: `Ctrl + C`
- Next time you only need:
  ```cmd
  cd %USERPROFILE%\Downloads\job-portal
  venv\Scripts\activate
  python app.py
  ```
- **Reset all data** to the demo data: stop the server, run `del portal.db`, start again.

---

## 🤖 Artificial Intelligence / Machine Learning

**Research title:** *AI-Based Detection of Fraudulent Job Adverts Targeting South African Students*

**Research question:** Can a machine-learning text classifier reliably tell genuine job adverts from scams,
and which algorithm works best on adverts it has never seen?

All AI code is in `ai.py` (plain Python, no extra libraries). Open **AI Lab** in the menu to see the results and charts.

### 1. Fake-job detector (supervised machine learning)
- **Problem:** job scams targeting students are common in South Africa (fake "registration fees", WhatsApp-only recruiters, "no interview").
- **Data:** `ml/job_posts_dataset.csv` (152 labelled adverts: 82 genuine, 70 scam) and `ml/test_set.csv`
  (30 adverts that are **never** used for training).
- **Features:** cleaned words + two-word phrases (bigrams). Rand amounts, phone numbers and emails become general tokens
  (`R amount`, `phone number`) so the model learns the *pattern*, not one number.
- **Experiment – 3 algorithms compared on the same data:**

  | Algorithm | A. 5-fold CV | B. Test set | C. New-style adverts | C. F1 |
  |---|---|---|---|---|
  | Naive Bayes | 100% | 100% | 88.2% | 85.7% |
  | **Logistic Regression (chosen)** | 99.3% | 100% | **97.1%** | **95.7%** |
  | k-Nearest Neighbours (k=5) | 99.3% | 100% | 85.3% | 82.8% |

  Test C trains on the first 118 adverts and tests on 34 later adverts written in a different style
  (genuine adverts with salaries, subtler scams). It shows how each model copes with unseen styles.
  **Logistic Regression** generalised best, so it is the production model.
- **Calibration:** Platt scaling (fitted on cross-validation scores) turns the model's score into an honest probability.
- **Learning curve:** accuracy as the training set grows from 10 to 120 adverts (shown in the AI Lab).
- **In the app:**
  - Anyone can paste an advert on the **home page** ("Is this job advert a scam?") and get a probability + warning signs.
  - Every new job a company posts is scored. **≥ 60%** → hidden and sent to the admin's **AI Fraud Detection** tab;
    40–59% → "suspicious".
  - When the admin marks a job genuine or scam, the decision is stored in `ml_feedback` and the model is
    **retrained** (human-in-the-loop learning).
- **Active learning (experiment 2):** a simulated admin labels adverts 4 at a time. When the model picks the adverts it is
  *least sure about* instead of random ones, it reaches **98.4% accuracy with 26 labels vs 89.1%** for random labelling
  (95% after 26 labels instead of 38). The admin dashboard therefore shows **"The AI is unsure – please label these"**.
- **Clustering (tried):** k-means on scam adverts gave overlapping groups (silhouette ≈ 0.02), because most scams share
  the same tactics (upfront fee, unrealistic pay, WhatsApp-only contact).
- **Explainability:** the words/phrases with the biggest learned weights are shown for every prediction.
- **Limitation:** the dataset is small and was compiled to reflect known SA scam patterns, so real-world accuracy
  will be lower. Future work: a large real dataset (e.g. EMSCAD, 17 880 adverts) and deep-learning models (BERT).

Show the training report in Command Prompt:
```cmd
python ml_report.py
python ml_report.py "Earn R5000 weekly from home, pay R200 registration fee"
```

### 2. CareerBot – AI agent (`agent.py`, page: **CareerBot** in the menu)
An agent that works in a loop: **perceive → decide → act → respond**.
- **Decide:** an ML **intent classifier** (Multinomial Naive Bayes on words + 2-word phrases, trained on example
  questions for 9 intents) predicts what the student wants. Simple rules extract the city, job type and keywords.
- **Act:** the agent chooses and uses a **tool** by itself: the fake-job detector, job search, the TF-IDF recommender,
  or the application/interview tracker.
- **Memory:** if it asks "paste the advert", it remembers it is waiting for one.
- **Safety:** if it is less than 40% sure, or most words are unfamiliar, it asks instead of guessing;
  off-topic questions (weather, jokes) are politely refused.
- **Transparency:** every answer shows the agent's reasoning steps ("Show agent reasoning").
- Runs fully offline – no paid AI service needed.

### 3. Job recommender (NLP)
- **TF-IDF** vectors for each job and for the student's profile (course + skills), compared with **cosine similarity**.
- **Match score** = 60% requirement coverage + 40% TF-IDF similarity, with the skills the student **has** and is **missing**.
- Students see **"Recommended for you"**, an **AI match %** on every job and can sort by **Best AI match**.
- Companies see applicants **ranked by AI match**.

### 4. Skill-gap advisor
Compares the student's skills with the requirements of every open job and shows **which skills to learn next**
(e.g. "Learn Excel: +2 jobs"). Shown on the student dashboard, and CareerBot answers "What skills should I learn?".

## Student safety features
- **CIPC registration number:** companies must enter their CIPC number (format `2015/123456/07`) when they register.
  The system checks the format (year, 6 digits, a known company-type code such as 07 = (Pty) Ltd, 23 = CC);
  the admin verifies it on CIPC/BizPortal before approving. Jobs show **Registered company ✓** or **Not verified**.
- **Warn your friends on WhatsApp:** when an advert is scam or suspicious, one click creates a ready-made WhatsApp
  warning with the scam probability and warning signs, so warnings spread in the same WhatsApp groups as the scams.

## Application confirmation PDF

Every application gets a reference number (e.g. `CL-2026-00005`) and a one-page
**Application Confirmation PDF** (applicant, position, company, submission date and time, status,
and interview details when scheduled). Students download it from the job page or their dashboard,
and it is attached to the emails they receive. The PDF is generated by `confirmation_pdf.py`
in plain Python, so no extra library is needed.

## Email notifications (interview invitations)

When a company changes an application to **Shortlisted** it can add an interview date, time, type
(in person / online / phone), venue or meeting link, and notes. The student then:
- gets an **email** (with an "Add to Google Calendar" button), and
- sees the interview and a notification on their dashboard.

Accepted and Rejected also send an email. If email is not set up, the student still sees the
notification on their dashboard.

**Set up Gmail sending (once):**
1. Google Account → **Security** → turn on **2-Step Verification**.
2. Go to https://myaccount.google.com/apppasswords → name it `CareerLink` → **Create** → copy the 16-letter password.
3. In the project folder, copy the example file:
   ```cmd
   copy email_settings.example.json email_settings.json
   notepad email_settings.json
   ```
4. Put your Gmail address and the app password in, save, and restart the app (`Ctrl + C`, then `python app.py`).
5. Log in as admin. The dashboard shows "Email notifications: Set up", and you can send a test email.

`email_settings.json` is in `.gitignore`, so your password is never uploaded to GitHub.
On Render, add `MAIL_USERNAME` and `MAIL_PASSWORD` under **Environment** instead.

---

## 2. Put the code on GitHub

1. Go to https://github.com → **New repository** → name it `job-portal` → **Public** → do NOT add a README → **Create**.
2. In Command Prompt (inside the project folder):

```cmd
git init
git add .
git commit -m "Initial version of CareerLink SA job portal"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/job-portal.git
git push -u origin main
```

(First time only, Git may ask you to log in to GitHub in a browser window. Also set your name once:
`git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"`)

**Every time you change something:**
```cmd
git add .
git commit -m "Describe what you changed"
git push
```

---

## 3. Put it online with Render (free)

1. Go to https://render.com → **Sign up with GitHub**.
2. **New +** → **Web Service** → choose your `job-portal` repo.
3. Settings:
   - Runtime: **Python**
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`
   - Instance type: **Free**
4. **Create Web Service**. After 2–5 minutes you get a link like `https://job-portal-xxxx.onrender.com`.

Every `git push` now updates the live site automatically.

**Notes about the free plan**
- The site sleeps after 15 minutes of no use. Open it **3 minutes before presenting** to wake it.
- The free plan resets the database when the site restarts, so it goes back to the demo data. That's fine for a demo.

---

## Database design
```
users        (id, name, email, password[hashed], role)
students     (user_id → users, course, institution, skills, cv_file)
companies    (user_id → users, company_name, industry, location, approved)
jobs         (id, company_id → companies, title, type, location, description, requirements, deadline, created_at)
applications (id, job_id → jobs, student_id → students, status, cover_note, date_applied)
              UNIQUE(job_id, student_id) – a student can apply only once per job
```

## Security
- **Login lockout:** 5 wrong passwords lock the account for 15 minutes (stops password guessing / brute force)
- **Forgot password:** a one-time reset link is emailed and expires after 30 minutes; only a SHA-256 hash of the link is stored; the same message is shown whether or not the email exists (no account guessing); resetting also unlocks a locked account and emails a "password changed" alert
- **CSRF protection:** every form and CareerBot request carries a secret per-session token; requests without it are rejected
- **Strong passwords:** at least 8 characters with letters and numbers
- **Automatic logout** after 30 minutes without activity (shared campus computers)
- **Secret key:** random, created automatically in `secret_key.txt` (not uploaded to GitHub) or from the `SECRET_KEY` environment variable
- **Security headers:** Content-Security-Policy, X-Frame-Options DENY (no clickjacking), X-Content-Type-Options nosniff; cookies are HttpOnly and SameSite=Lax
- **Debug mode off** by default (turn on for development with `set FLASK_DEBUG=1`)
- Passwords are hashed (Werkzeug PBKDF2), never stored as plain text
- Role-based access: each page checks the logged-in user's role
- SQL queries use parameters, which protects against SQL injection
- CV uploads limited to PDF/Word, max 5 MB, with safe file names
- Companies must be approved by an admin before posting (blocks fake job scams)

## Future work
Larger real-world dataset · deep-learning models (BERT) · browser extension that checks adverts on social media · mobile app · PostgreSQL for production

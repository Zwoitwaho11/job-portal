"""
CareerLink SA - Artificial Intelligence / Machine Learning module
=================================================================

1. Fake-job detector (supervised machine learning)
   - Model: Multinomial Naive Bayes text classifier with Laplace smoothing
   - Features: word unigrams + bigrams after text cleaning
   - Training data: ml/job_posts_dataset.csv (labelled "legit" / "scam")
                    + admin feedback stored in the database (the model learns from the admin's decisions)
   - Evaluation: stratified 5-fold cross-validation -> accuracy, precision, recall, F1, confusion matrix
   - Explainability: shows the words/phrases that pushed the prediction towards "scam"

2. Job recommender (natural language processing / information retrieval)
   - TF-IDF vectors for every job and for the student's profile (course + skills)
   - Cosine similarity measures how close the student's profile is to each job
   - Combined with requirement coverage (which required skills the student has / is missing)

Everything is written in plain Python (no external libraries), so it runs on any Python version.
"""
import csv
import math
import os
import random
import re
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "ml", "job_posts_dataset.csv")
TEST_SET_PATH = os.path.join(BASE_DIR, "ml", "test_set.csv")  # never used for training

SCAM_THRESHOLD = 0.60  # jobs with scam probability >= 60% are held for admin review

STOPWORDS = set("""
a an the and or of to in on for with at by from as is are be been this that these those it its you your we our
us they their will can may must have has had not but if all any per into about who what when where how which
also than then there here such so do does did very just only more most other some each every out up over under
""".split())

# Words that appear in many requirements but say nothing about a specific skill
GENERIC = STOPWORDS | set("""
requirements requirement experience years year good strong advantage plus skills skill knowledge ability
willing minimum least basic interest relevant related equivalent valid apply including include candidate
candidates required preferred similar must sound excellent proven
diploma degree bachelor bachelors honours masters national certificate qualification qualifications
graduate graduates intern internship junior senior trainee portfolio work person people team
""".split())

PRETTY = {"moneyamount": "R amount", "phonenumber": "phone number", "emailaddress": "email address",
          "onceoff": "once-off", "ewallet": "eWallet", "whatsapp": "WhatsApp", "infotech": "IT", "powerbi": "Power BI", "csharp": "C#", "cplusplus": "C++", "dotnet": ".NET",
          "nodejs": "Node.js", "msoffice": "MS Office", "sql": "SQL", "html": "HTML", "css": "CSS",
          "php": "PHP", "aws": "AWS", "bcom": "BCom", "beng": "BEng", "llb": "LLB", "ui": "UI", "ux": "UX",
          "autocad": "AutoCAD", "javascript": "JavaScript", "github": "GitHub", "matlab": "MATLAB"}


# ------------------------------------------------------------------ text cleaning
def normalise(text):
    """Clean text and turn common patterns into general tokens the model can learn from."""
    text = text or ""
    text = re.sub(r"\bIT\b", " infotech ", text)                       # "IT" (not the word "it")
    text = text.lower()
    text = re.sub(r"information technology", " infotech ", text)
    replacements = {"c#": " csharp ", "c++": " cplusplus ", ".net": " dotnet ", "node.js": " nodejs ",
                    "power bi": " powerbi ", "ms office": " msoffice ", "microsoft office": " msoffice ",
                    "once-off": " onceoff ", "e-wallet": " ewallet ", "whats app": " whatsapp "}
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"\b0\d{2}\s?\d{3}\s?\d{4}\b", " phonenumber ", text)      # SA phone numbers
    text = re.sub(r"\br\s?\d[\d\s,]*\b", " moneyamount ", text)             # Rand amounts e.g. R5000
    text = re.sub(r"\b\d+%", " percentage ", text)
    text = re.sub(r"\S+@\S+", " emailaddress ", text)
    return text


def tokens(text):
    words = re.findall(r"[a-z][a-z0-9]*", normalise(text))
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def features(text):
    """Unigrams + bigrams, e.g. 'registration', 'fee', 'registration_fee'."""
    t = tokens(text)
    return t + [f"{a}_{b}" for a, b in zip(t, t[1:])]


def pretty(token):
    words = [PRETTY.get(w, w) for w in token.split("_")]
    text = " ".join(words)
    return text[0].upper() + text[1:] if text else text


# ------------------------------------------------------------------ 1. Naive Bayes fake-job detector
class NaiveBayesClassifier:
    """Multinomial Naive Bayes: P(class | words) is proportional to P(class) * product of P(word | class)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing so unseen words don't give zero probability

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        self.vocab = set()
        word_counts = {c: Counter() for c in self.classes}
        doc_counts = Counter(labels)
        for text, label in zip(texts, labels):
            f = features(text)
            word_counts[label].update(f)
            self.vocab.update(f)
        n_docs, v = len(labels), len(self.vocab)
        self.log_prior = {c: math.log(doc_counts[c] / n_docs) for c in self.classes}
        self.log_likelihood = {}
        for c in self.classes:
            total = sum(word_counts[c].values())
            denom = total + self.alpha * v
            self.log_likelihood[c] = {w: math.log((word_counts[c][w] + self.alpha) / denom) for w in self.vocab}
        self.n_train = n_docs
        self.class_counts = dict(doc_counts)
        return self

    def predict_proba(self, text):
        f = [w for w in features(text) if w in self.vocab]
        scores = {c: self.log_prior[c] + sum(self.log_likelihood[c][w] for w in f) for c in self.classes}
        top = max(scores.values())
        exp = {c: math.exp(s - top) for c, s in scores.items()}
        total = sum(exp.values())
        return {c: exp[c] / total for c in self.classes}

    def predict(self, text):
        probs = self.predict_proba(text)
        return max(probs, key=probs.get)

    def explain(self, text, n=5):
        """Words in this text that most strongly indicate 'scam' (log-likelihood ratio)."""
        found = {w for w in features(text) if w in self.vocab}
        weights = {w: self.log_likelihood["scam"][w] - self.log_likelihood["legit"][w] for w in found}
        strong = [w for w in weights if weights[w] > 1.0]
        # phrases (two words) first because they are easier to understand, then single words not already covered
        phrases = sorted((w for w in strong if "_" in w), key=weights.get, reverse=True)
        chosen = []
        for w in phrases:
            if len(chosen) < 3 and not any(set(w.split("_")) & set(c.split("_")) for c in chosen):
                chosen.append(w)
        covered = {part for c in chosen for part in c.split("_")}
        singles = sorted((w for w in strong if "_" not in w and w not in covered), key=weights.get, reverse=True)
        chosen += singles[: max(0, n - len(chosen))]
        return [pretty(w) for w in chosen]

    def top_indicators(self, label="scam", n=15):
        other = [c for c in self.classes if c != label][0]
        ratio = {w: self.log_likelihood[label][w] - self.log_likelihood[other][w] for w in self.vocab}
        return [(pretty(w), round(r, 2)) for w, r in sorted(ratio.items(), key=lambda x: x[1], reverse=True)[:n]]


def load_dataset(extra=None, path=DATASET_PATH):
    texts, labels = [], []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            texts.append(row["text"])
            labels.append(row["label"].strip())
    for text, label in extra or []:
        texts.append(text)
        labels.append(label)
    return texts, labels


def metrics_from_counts(tp, fp, tn, fn):
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"samples": total, "accuracy": (tp + tn) / total if total else 0, "precision": precision,
            "recall": recall, "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def evaluate_holdout(model, path=TEST_SET_PATH):
    """Test on adverts the model has never seen during training."""
    texts, labels = load_dataset(path=path)
    tp = fp = tn = fn = 0
    mistakes = []
    for text, label in zip(texts, labels):
        p = model.predict_proba(text)["scam"]
        pred = "scam" if p >= 0.5 else "legit"
        if pred != label:
            mistakes.append((label, round(p, 2), text))
        tp += pred == "scam" and label == "scam"
        fp += pred == "scam" and label == "legit"
        tn += pred == "legit" and label == "legit"
        fn += pred == "legit" and label == "scam"
    result = metrics_from_counts(tp, fp, tn, fn)
    result["mistakes"] = mistakes
    return result


def evaluate(texts, labels, k=5, seed=42):
    """Stratified k-fold cross-validation. Positive class = scam."""
    rnd = random.Random(seed)
    by_class = {}
    for i, lab in enumerate(labels):
        by_class.setdefault(lab, []).append(i)
    folds = [[] for _ in range(k)]
    for idxs in by_class.values():
        rnd.shuffle(idxs)
        for j, i in enumerate(idxs):
            folds[j % k].append(i)
    tp = fp = tn = fn = 0
    for f in range(k):
        test = set(folds[f])
        train = [i for i in range(len(texts)) if i not in test]
        model = NaiveBayesClassifier().fit([texts[i] for i in train], [labels[i] for i in train])
        for i in test:
            pred = "scam" if model.predict_proba(texts[i])["scam"] >= 0.5 else "legit"
            if pred == "scam" and labels[i] == "scam":
                tp += 1
            elif pred == "scam":
                fp += 1
            elif labels[i] == "scam":
                fn += 1
            else:
                tn += 1
    result = metrics_from_counts(tp, fp, tn, fn)
    result["k"] = k
    return result


class FakeJobDetector:
    def __init__(self):
        self.model = None
        self.metrics = None

    def train(self, feedback=None):
        texts, labels = load_dataset(feedback)
        self.model = NaiveBayesClassifier().fit(texts, labels)
        self.metrics = {"cv": evaluate(texts, labels), "test": evaluate_holdout(self.model),
                        "train_samples": len(labels), "feedback_samples": len(feedback or []),
                        "legit": labels.count("legit"), "scam": labels.count("scam")}
        return self.metrics

    def score(self, text):
        """Returns (scam probability 0-1, list of reasons)."""
        p = self.model.predict_proba(text)["scam"]
        p = min(max(p, 0.001), 0.999)  # Naive Bayes is over-confident; never claim 0% or 100% certainty
        return p, (self.model.explain(text) if p >= 0.35 else [])


detector = FakeJobDetector()


# ------------------------------------------------------------------ 2. TF-IDF job recommender
class TfidfIndex:
    def __init__(self, documents):
        self.n = len(documents)
        df = Counter()
        for d in documents:
            df.update(set(tokens(d)))
        self.idf = {w: math.log((1 + self.n) / (1 + c)) + 1 for w, c in df.items()}

    def vector(self, text):
        tf = Counter(tokens(text))
        vec = {w: c * self.idf.get(w, math.log(1 + self.n) + 1) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1
        return {w: x / norm for w, x in vec.items()}

    @staticmethod
    def cosine(a, b):
        if len(a) > len(b):
            a, b = b, a
        return sum(x * b.get(w, 0) for w, x in a.items())


def job_text(job):
    # title counted twice: it is the strongest signal of what the job is about
    return f"{job['title']} {job['title']} {job['requirements'] or ''} {job['description']}"


def requirement_keywords(job):
    words = [w for w in tokens(job["requirements"] or job["title"]) if w not in GENERIC]
    return list(dict.fromkeys(words))  # unique, keep order


def match(student_text, job, index):
    """Match score 0-100 = 60% requirement coverage + 40% TF-IDF cosine similarity."""
    have_tokens = set(tokens(student_text))
    req = requirement_keywords(job)
    have = [w for w in req if w in have_tokens]
    missing = [w for w in req if w not in have_tokens]
    coverage = len(have) / len(req) if req else 0
    similarity = TfidfIndex.cosine(index.vector(student_text), index.vector(job_text(job)))
    score = round(100 * (0.6 * coverage + 0.4 * min(1.0, similarity * 2.5)))
    return {"score": min(score, 99), "have": [pretty(w) for w in have][:6], "missing": [pretty(w) for w in missing][:5],
            "similarity": round(similarity, 3), "coverage": round(coverage, 2)}


def recommend(student_text, jobs, top_n=None):
    """Rank jobs for a student profile. Returns list of (job, match_info) sorted best first."""
    if not jobs or not (student_text or "").strip():
        return []
    index = TfidfIndex([job_text(j) for j in jobs])
    ranked = sorted(((j, match(student_text, j, index)) for j in jobs), key=lambda x: x[1]["score"], reverse=True)
    return ranked[:top_n] if top_n else ranked

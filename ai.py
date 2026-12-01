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
import threading
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "ml", "job_posts_dataset.csv")
TEST_SET_PATH = os.path.join(BASE_DIR, "ml", "test_set.csv")  # never used for training

SUSPICIOUS_THRESHOLD = 0.40  # 40-59% shown as "suspicious"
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

    def __init__(self, alpha=1.0, featurize=None):
        self.alpha = alpha  # Laplace smoothing so unseen words don't give zero probability
        self.featurize = featurize or features

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        self.vocab = set()
        word_counts = {c: Counter() for c in self.classes}
        doc_counts = Counter(labels)
        for text, label in zip(texts, labels):
            f = self.featurize(text)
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
        f = [w for w in self.featurize(text) if w in self.vocab]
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
        found = {w for w in self.featurize(text) if w in self.vocab}
        weights = {w: self.log_likelihood["scam"][w] - self.log_likelihood["legit"][w] for w in found}
        return explain_from_weights(weights, n, min_weight=1.0)

    def top_indicators(self, label="scam", n=15):
        other = [c for c in self.classes if c != label][0]
        ratio = {w: self.log_likelihood[label][w] - self.log_likelihood[other][w] for w in self.vocab}
        return [(pretty(w), round(r, 2)) for w, r in sorted(ratio.items(), key=lambda x: x[1], reverse=True)[:n]]


def explain_from_weights(weights, n=5, min_weight=0.0):
    """Turn feature weights into readable reasons: strongest phrases first, then single words."""
    if True:
        strong = [w for w in weights if weights[w] > min_weight]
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


class LogisticRegressionClassifier:
    """Logistic Regression trained with gradient descent and L2 regularisation.
    P(scam) = sigmoid(w . x + b), where x = binary bag of words + bigrams."""

    def __init__(self, epochs=150, learning_rate=0.5, l2=0.001):
        self.epochs, self.lr, self.l2 = epochs, learning_rate, l2

    def _x(self, text):
        return {f for f in features(text) if f in self.weights}

    def fit(self, texts, labels):
        docs = [set(features(t)) for t in texts]
        ys = [1.0 if l == "scam" else 0.0 for l in labels]
        self.weights = {f: 0.0 for d in docs for f in d}
        self.vocab = set(self.weights)
        self.bias = 0.0
        n = len(docs)
        for _ in range(self.epochs):
            grad = {}
            grad_b = 0.0
            for d, y in zip(docs, ys):
                z = self.bias + sum(self.weights[f] for f in d)
                p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
                err = p - y
                grad_b += err
                for f in d:
                    grad[f] = grad.get(f, 0.0) + err
            for f, g in grad.items():
                self.weights[f] -= self.lr * (g / n + self.l2 * self.weights[f])
            self.bias -= self.lr * grad_b / n
        return self

    def decision(self, text):
        """Raw score z (before the sigmoid)."""
        return self.bias + sum(self.weights[f] for f in self._x(text))

    def predict_proba(self, text):
        z = self.decision(text)
        p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
        return {"scam": p, "legit": 1 - p}

    def top_indicators(self, label="scam", n=15):
        sign = 1 if label == "scam" else -1
        ranked = sorted(self.weights.items(), key=lambda x: sign * x[1], reverse=True)[:n]
        return [(pretty(w), round(sign * v, 2)) for w, v in ranked]

    def explain(self, text, n=5):
        """Features in this advert with the biggest positive (towards scam) weights."""
        return explain_from_weights({f: self.weights[f] for f in self._x(text)}, n, min_weight=0.15)

    def highlight(self, text, min_weight=0.2):
        """Split the advert into pieces and give each word its contribution to the decision.
        A word's contribution = its own weight + half the weight of each 2-word phrase it is part of.
        Returns a list of (piece, 'scam' | 'genuine' | '', weight) so the page can colour the words."""
        full = tokens(text)
        contrib = []
        for i, tok in enumerate(full):
            w = self.weights.get(tok, 0.0)
            if i > 0:
                w += 0.5 * self.weights.get(f"{full[i - 1]}_{tok}", 0.0)
            if i + 1 < len(full):
                w += 0.5 * self.weights.get(f"{tok}_{full[i + 1]}", 0.0)
            contrib.append(w)
        out, ptr = [], 0
        for piece in re.split(r"(\s+)", text):
            w = 0.0
            ct = tokens(piece) if piece.strip() else []
            if ct and full[ptr:ptr + len(ct)] == ct:
                w = sum(contrib[ptr:ptr + len(ct)])
                ptr += len(ct)
            kind = "scam" if w >= min_weight else "genuine" if w <= -min_weight else ""
            out.append((piece, kind, round(w, 2)))
        return out


class KNearestNeighboursClassifier:
    """k-NN: find the k most similar training adverts (TF-IDF + cosine similarity) and let them vote."""

    def __init__(self, k=5):
        self.k = k

    def _vec(self, text):
        tf = Counter(features(text))
        vec = {w: c * self.idf[w] for w, c in tf.items() if w in self.idf}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1
        return {w: x / norm for w, x in vec.items()}

    def fit(self, texts, labels):
        n = len(texts)
        df = Counter()
        for t in texts:
            df.update(set(features(t)))
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vocab = set(self.idf)
        self.train = [(self._vec(t), l) for t, l in zip(texts, labels)]
        return self

    def predict_proba(self, text):
        v = self._vec(text)
        sims = sorted(((sum(x * tv.get(w, 0) for w, x in v.items()), l) for tv, l in self.train), reverse=True)[: self.k]
        total = sum(s for s, _ in sims) or 1e-9
        p = sum(s for s, l in sims if l == "scam") / total
        return {"scam": p, "legit": 1 - p}


ALGORITHMS = {
    "Naive Bayes": NaiveBayesClassifier,
    "Logistic Regression": LogisticRegressionClassifier,
    "k-Nearest Neighbours (k=5)": KNearestNeighboursClassifier,
}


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


def evaluate_holdout(model, path=TEST_SET_PATH, texts=None, labels=None):
    """Test on adverts the model has never seen during training."""
    if texts is None:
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


def evaluate(texts, labels, k=5, seed=42, algorithm=NaiveBayesClassifier):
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
        model = algorithm().fit([texts[i] for i in train], [labels[i] for i in train])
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


ORIGINAL_STYLE_ROWS = 118  # first 118 training adverts; the remaining ones were written later in a different style


def compare_algorithms(feedback=None):
    """Run every algorithm through the same three experiments so they can be compared fairly."""
    texts, labels = load_dataset(feedback)
    test_texts, test_labels = load_dataset(path=TEST_SET_PATH)
    old_t, old_l = texts[:ORIGINAL_STYLE_ROWS], labels[:ORIGINAL_STYLE_ROWS]
    new_t, new_l = texts[ORIGINAL_STYLE_ROWS:len(texts) - len(feedback or [])], labels[ORIGINAL_STYLE_ROWS:len(labels) - len(feedback or [])]
    results = []
    for name, algo in ALGORITHMS.items():
        import time
        start = time.time()
        model = algo().fit(texts, labels)
        train_time = time.time() - start
        results.append({
            "name": name,
            "cv": evaluate(texts, labels, algorithm=algo),
            "test": evaluate_holdout(model, texts=test_texts, labels=test_labels),
            "shift": evaluate_holdout(algo().fit(old_t, old_l), texts=new_t, labels=new_l),
            "train_time": train_time,
        })
    return results


def learning_curve(algorithm=NaiveBayesClassifier, sizes=(10, 20, 40, 60, 80, 100, 120), repeats=5, seed=7):
    """Accuracy on the unseen test set when training on more and more adverts."""
    texts, labels = load_dataset()
    test_texts, test_labels = load_dataset(path=TEST_SET_PATH)
    idx_scam = [i for i, l in enumerate(labels) if l == "scam"]
    idx_legit = [i for i, l in enumerate(labels) if l == "legit"]
    points = []
    for size in sizes:
        accs = []
        for r in range(repeats):
            rnd = random.Random(seed + r * 101 + size)
            pick = rnd.sample(idx_scam, size // 2) + rnd.sample(idx_legit, size - size // 2)
            m = algorithm().fit([texts[i] for i in pick], [labels[i] for i in pick])
            accs.append(evaluate_holdout(m, texts=test_texts, labels=test_labels)["accuracy"])
        points.append((size, sum(accs) / len(accs)))
    return points


def uncertainty(p):
    """1.0 = the model has no idea (p = 50%), 0.0 = the model is completely sure."""
    return 1 - abs(2 * p - 1)


def active_learning_experiment(algorithm=None, seeds=5, start=6, batch=4, max_labels=62):
    """Active learning vs random labelling.

    Simulates an admin who labels adverts one batch at a time, starting from 6 labelled adverts.
    - random:      the next adverts to label are picked at random
    - uncertainty: the model picks the adverts it is LEAST sure about (closest to 50%)
    After every batch the model is retrained and tested on 64 adverts it never saw
    (the 30-advert test set + the 34 new-style adverts)."""
    algorithm = algorithm or LogisticRegressionClassifier
    texts, labels = load_dataset()
    test_t, test_l = load_dataset(path=TEST_SET_PATH)
    pool_t, pool_l = texts[:ORIGINAL_STYLE_ROWS], labels[:ORIGINAL_STYLE_ROWS]
    eval_t, eval_l = test_t + texts[ORIGINAL_STYLE_ROWS:], test_l + labels[ORIGINAL_STYLE_ROWS:]
    n = len(pool_t)
    sizes = list(range(start, max_labels + 1, batch))
    results = {}
    for strategy in ("random", "uncertainty"):
        runs = []
        for seed in range(seeds):
            rnd = random.Random(seed)
            scam = [i for i in range(n) if pool_l[i] == "scam"]
            legit = [i for i in range(n) if pool_l[i] == "legit"]
            labelled = rnd.sample(scam, start // 2) + rnd.sample(legit, start - start // 2)
            accs = []
            for size in sizes:
                model = algorithm().fit([pool_t[i] for i in labelled], [pool_l[i] for i in labelled])
                accs.append(evaluate_holdout(model, texts=eval_t, labels=eval_l)["accuracy"])
                rest = [i for i in range(n) if i not in labelled]
                if strategy == "random":
                    labelled += rnd.sample(rest, batch)
                else:
                    rest.sort(key=lambda i: -uncertainty(model.predict_proba(pool_t[i])["scam"]))
                    labelled += rest[:batch]
            runs.append(accs)
        results[strategy] = [sum(r[i] for r in runs) / seeds for i in range(len(sizes))]
    return {"sizes": sizes, "random": results["random"], "uncertainty": results["uncertainty"],
            "eval_samples": len(eval_t), "seeds": seeds}


# The production model was chosen by experiment: Logistic Regression generalised best to adverts written
# in a new style (see compare_algorithms / the AI Lab page).
def fit_platt(texts, labels, k=5, seed=1, algorithm=None):
    """Platt scaling: learn p = sigmoid(a*z + b) from out-of-fold scores, so the
    displayed probabilities are calibrated (not too timid, not over-confident)."""
    algorithm = algorithm or LogisticRegressionClassifier
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    zs = [0.0] * len(texts)
    for f in range(k):
        test = set(idx[f::k])
        train = [i for i in idx if i not in test]
        m = algorithm().fit([texts[i] for i in train], [labels[i] for i in train])
        for i in test:
            zs[i] = m.decision(texts[i])
    pos = labels.count("scam")
    neg = len(labels) - pos
    targets = [(pos + 1) / (pos + 2) if y == "scam" else 1 / (neg + 2) for y in labels]
    a, b = 1.0, 0.0
    for _ in range(2000):
        ga = gb = 0.0
        for z, t in zip(zs, targets):
            p = 1 / (1 + math.exp(-(a * z + b)))
            ga += (p - t) * z
            gb += p - t
        a -= 0.1 * ga / len(zs)
        b -= 0.1 * gb / len(zs)
    return a, b


PRODUCTION_NAME = "Logistic Regression"
PRODUCTION_ALGORITHM = ALGORITHMS[PRODUCTION_NAME]


class FakeJobDetector:
    def __init__(self):
        self.model = None
        self.metrics = None
        self.comparison = None
        self._curve = None
        self._active = None
        self._lock = threading.Lock()
        self.platt = (1.0, 0.0)

    def train(self, feedback=None):
        texts, labels = load_dataset(feedback)
        self.model = PRODUCTION_ALGORITHM().fit(texts, labels)
        self.platt = fit_platt(texts, labels)
        self.comparison = compare_algorithms(feedback)
        prod = next(r for r in self.comparison if r["name"] == PRODUCTION_NAME)
        self.metrics = {"name": PRODUCTION_NAME, "cv": prod["cv"], "test": prod["test"], "shift": prod["shift"],
                        "train_samples": len(labels), "feedback_samples": len(feedback or []),
                        "legit": labels.count("legit"), "scam": labels.count("scam"),
                        "features": len(self.model.vocab)}
        return self.metrics

    def learning_curves(self):
        with self._lock:
            if self._curve is None:  # slow-ish, so calculate once and remember
                self._curve = {name: learning_curve(algo, repeats=3) for name, algo in ALGORITHMS.items()}
        return self._curve

    def active_learning(self):
        with self._lock:
            if self._active is None:
                self._active = active_learning_experiment(PRODUCTION_ALGORITHM)
        return self._active

    def warm_up(self):
        """Run the slow AI Lab experiments in the background so the page opens quickly."""
        def work():
            self.learning_curves()
            self.active_learning()
        threading.Thread(target=work, daemon=True).start()

    def score(self, text):
        """Returns (scam probability 0-1, list of reasons)."""
        a, b = self.platt
        z = a * self.model.decision(text) + b
        p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
        p = min(max(p, 0.001), 0.999)  # never claim 0% or 100% certainty
        return p, (self.model.explain(text) if p >= SUSPICIOUS_THRESHOLD else [])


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


# ------------------------------------------------------------------ skill-gap advisor
# qualifications / fields of study are not "skills you can learn this month", so the advisor skips them
NOT_SKILLS = {"moneyamount", "phonenumber", "emailaddress", "matric", "grade", "n4", "n5", "n6", "nqf",
              "infotech", "bcom", "bsc", "ba", "btech", "diploma", "degree", "or", "and", "level", "field",
              "engineering", "accounting", "finance", "business", "science", "commerce", "studies", "student",
              "students", "final", "completed", "studying", "own", "transport", "drivers", "licence", "license"}
def skill_gaps(student_text, jobs, top_n=5):
    """Which missing skills would open up the most jobs for this student?
    For every open job we take its requirement keywords, remove the ones the student already has,
    and count how many jobs ask for each missing skill. Returns the top skills with the jobs they unlock."""
    have = set(tokens(student_text))
    counts = Counter()
    unlocks = {}
    for job in jobs:
        for skill in requirement_keywords(job):
            if skill in have or skill in NOT_SKILLS or len(skill) < 2:
                continue
            counts[skill] += 1
            unlocks.setdefault(skill, []).append(job["title"])
    return [{"skill": pretty(s), "jobs": n, "titles": unlocks[s][:4]} for s, n in counts.most_common(top_n)]

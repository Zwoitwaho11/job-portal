"""
CareerBot - an AI agent for students (CareerLink SA).

How it works (perceive -> decide -> act -> respond):
  1. PERCEIVE  read the student's message (and remember what the agent asked last time).
  2. DECIDE    an ML intent classifier (Multinomial Naive Bayes, trained on example questions below)
               predicts what the student wants. Simple rules extract details (city, job type, keywords).
  3. ACT       the agent chooses and calls a TOOL of the system:
                 - check_advert      the fake-job detector (Logistic Regression)
                 - search_jobs       the job database
                 - recommend_jobs    the TF-IDF recommender (student's skills vs jobs)
                 - my_applications   the student's applications and interviews
  4. RESPOND   it turns the tool result into an answer and shows its reasoning (the "agent trace").

No internet or paid AI service is needed: everything runs inside this project.
"""
import random
import re

import ai

# ------------------------------------------------------------------ training data for the intent classifier
INTENT_EXAMPLES = {
    "greeting": [
        "hi", "hello", "hey", "good morning", "good afternoon", "hello there", "hi bot", "hey careerbot",
        "howzit", "sawubona", "good evening", "hi there can you help me", "hello who are you",
        "dumela", "molo", "aweh", "hi how are you", "what can you do", "who are you", "help",
    ],
    "check_advert": [
        "is this job real", "is this a scam", "check this advert", "can you check a job post for me",
        "someone sent me a job on whatsapp", "they want me to pay a fee is it legit", "verify this job offer",
        "is this job offer legit", "i got a job offer on facebook is it fake", "check if this vacancy is genuine",
        "they asked me to pay for registration", "is this company real", "scan this job advert",
        "i saw a job on whatsapp group can you check it", "is it safe to apply for this job",
        "fake or real job", "they said i must pay for uniform is that normal", "check this",
        "please check this job", "is this legit", "can i trust this job", "is this vacancy legit",
    ],
    "search_jobs": [
        "find internships in johannesburg", "show me jobs", "any learnerships in durban", "search for it jobs",
        "are there engineering internships", "i am looking for work in cape town", "jobs in pretoria",
        "show me internships", "find me a learnership", "any vacancies for accounting",
        "i need a job", "looking for a software developer job", "what jobs are available",
        "list open positions", "find data jobs", "any marketing internships", "show learnerships",
        "graduate programmes available", "find work for me in durban", "search jobs for electrical engineering",
        "i want a job in software development", "i want an internship", "do you have jobs for teachers",
        "any it jobs in johannesburg", "where can i find work", "jobs for nursing students",
        "are companies hiring", "part time jobs for students", "is anyone hiring in durban",
        "which companies are hiring in pretoria", "who is hiring interns", "jobs near me",
    ],
    "recommend": [
        "what jobs match my skills", "recommend jobs for me", "which jobs suit me", "best jobs for my profile",
        "what should i apply for", "suggest jobs for my course", "which internship fits me best",
        "jobs that match my cv", "recommend something for me", "what is a good match for me",
        "based on my skills what can i do", "personal recommendations", "match me with a job",
        "which jobs am i qualified for", "find jobs that fit my profile", "what do you recommend for me",
    ],
    "skill_gap": [
        "what should i learn", "which skills do i need", "what skills am i missing", "how can i improve my cv",
        "what course should i do next", "which skills will get me more jobs", "skills to learn",
        "how do i become more employable", "what am i missing for these jobs", "skill gap",
        "what should i study to get a job", "which skills are in demand",
    ],
    "my_applications": [
        "what is the status of my application", "did i get shortlisted", "do i have an interview",
        "show my applications", "where are my applications", "have i been accepted", "when is my interview",
        "track my application", "any updates on my applications", "was i rejected", "my interview date",
        "check my application status", "did the company reply", "how is my application going",
        "have i heard back", "my status",
    ],
    "scam_tips": [
        "how do i spot a fake job", "tips to avoid scams", "how do i know if a job is fake",
        "warning signs of job scams", "how to avoid job scams", "how do scammers trick students",
        "what are signs of a fake job", "how can i protect myself from fake jobs", "teach me about job scams",
        "should i ever pay for a job", "what should i do if i was scammed",
    ],
    "how_to_apply": [
        "how do i apply", "how to upload my cv", "how does this website work", "how to register",
        "how do i create an account", "how do i update my profile", "how can i apply for a job here",
        "where do i add my skills", "how do i download my confirmation pdf", "how do companies post jobs",
    ],
    "out_of_scope": [
        "what is the weather", "tell me a joke", "who won the soccer", "what is 2 plus 2", "who is the president",
        "write my assignment", "what time is it", "play music", "what is the news today", "i am bored",
        "can you do my homework", "what is your favourite food", "recipe for pap", "load shedding schedule",
    ],
    "thanks": [
        "thank you", "thanks", "bye", "great thanks a lot", "ok thanks", "cool thank you", "ngiyabonga",
        "goodbye", "that helped thanks", "awesome", "see you", "ndo livhuwa", "enkosi", "thank you so much",
        "cheers", "ok bye", "perfect",
    ],
}

INTENT_LABELS = {
    "greeting": "Greeting", "check_advert": "Check a job advert", "search_jobs": "Search jobs",
    "recommend": "Recommend jobs", "my_applications": "My applications", "scam_tips": "Scam safety tips",
    "how_to_apply": "How to use the portal", "skill_gap": "Skill-gap advice", "thanks": "Thanks / goodbye", "out_of_scope": "Not about jobs",
}

TOOLS = {
    "check_advert": "check_advert (fake-job detector, Logistic Regression)",
    "search_jobs": "search_jobs (job database)",
    "recommend": "recommend_jobs (TF-IDF recommender)",
    "my_applications": "my_applications (application tracker)",
    "skill_gap": "skill_gaps (skill-gap advisor)",
}

CONFIDENCE_THRESHOLD = 0.40
JOB_TYPES = {"internship": "Internship", "internships": "Internship", "intern": "Internship",
             "learnership": "Learnership", "learnerships": "Learnership",
             "job": "Job", "jobs": "Job", "permanent": "Job", "graduate": "Graduate Programme",
             "programme": "Graduate Programme", "programmes": "Graduate Programme"}

# words that describe the request itself, not the kind of job the student wants
REQUEST_WORDS = set("""
find show search looking look need want any list open available vacancies vacancy positions position
me i my please there something some get give work job jobs internship internships intern learnership
learnerships graduate programme programmes career careers opportunities opportunity apply hiring can you
help am im would like new latest all near
""".split())

SUGGESTIONS = ["Is this job a scam?", "Find internships in Johannesburg", "Recommend jobs for me",
               "What skills should I learn?", "Check my applications", "How do I spot a fake job?"]


def intent_features(text):
    """For questions, small words like 'how', 'what', 'my' and 'when' matter, so keep every word
    (no stop-word removal) and add 2-word phrases, e.g. 'how_do', 'my_application'."""
    words = re.findall(r"[a-z]+", ai.normalise(text))
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _train_intent_model():
    texts, labels = [], []
    for intent, examples in INTENT_EXAMPLES.items():
        texts += examples
        labels += [intent] * len(examples)
    return ai.NaiveBayesClassifier(alpha=0.1, featurize=intent_features).fit(texts, labels)


intent_model = _train_intent_model()


def evaluate_intents(k=5, seed=3):
    """5-fold cross-validation accuracy of the intent classifier (shown in the AI Lab)."""
    data = [(t, i) for i, ex in INTENT_EXAMPLES.items() for t in ex]
    random.Random(seed).shuffle(data)
    correct = 0
    for f in range(k):
        test = data[f::k]
        train = [d for j, d in enumerate(data) if j % k != f]
        m = ai.NaiveBayesClassifier(alpha=0.1, featurize=intent_features).fit([t for t, _ in train], [l for _, l in train])
        correct += sum(m.predict(t) == l for t, l in test)
    return {"accuracy": correct / len(data), "examples": len(data), "intents": len(INTENT_EXAMPLES)}


# ------------------------------------------------------------------ topic guard (careers only)
# STRONG words make a message clearly about careers. WEAK words (e.g. "recommend", "learn") are only
# trusted when every other word in the message is also familiar, so "recommend a good movie" is refused.
STRONG_TOPIC = re.compile(
    r"^(jobs?|intern\w*|learnership\w*|vacanc\w*|career\w*|cv|cvs|resume|employ\w*|recruit\w*|hir(e|ing|ed)|"
    r"appl(y|ied|ying|ication|ications)|interview\w*|shortlist\w*|skills?|qualif\w*|salary|salaries|wage\w*|"
    r"scam\w*|fake|legit\w*|fraud\w*|advert\w*|ads?|vacancy|offer|offers|positions?|opportunit\w*|graduate\w*|"
    r"programmes?|compan\w*|employer\w*|work|working|portal|cipc|registration|uniform|fees?|whatsapp|"
    r"accepted|rejected|status|profile|register|account|upload|courses?|study|studying|employable|"
    r"internships?|trainee\w*|bursar\w*|pdf|confirmation)$")
WEAK_TOPIC = re.compile(r"^(recommend\w*|suggest\w*|match\w*|suit\w*|fits?|learn\w*|check|verify|scan|real|"
                        r"genuine|safe|trust|pay|paid|tips?|improve|demand|trick\w*|protect|signs?|teach|heard|reply|replied)$")


def topic_check(message):
    """Returns 'strong', 'weak' or None (not about careers)."""
    words = re.findall(r"[a-z]+", message.lower())
    if any(STRONG_TOPIC.match(w) for w in words):
        return "strong"
    if any(WEAK_TOPIC.match(w) for w in words) and known_word_share(message) == 1.0:
        return "weak"
    return None


def known_word_share(message):
    """Share of the message's words that the intent model has seen in training.
    If almost nothing is familiar, the agent should not trust its guess."""
    words = re.findall(r"[a-z]+", ai.normalise(message))
    content = [w for w in words if len(w) > 1 and w not in ai.STOPWORDS and w not in ("me", "my", "please")]
    if not content:
        return 1.0
    return sum(w in intent_model.vocab for w in content) / len(content)


def classify(message):
    probs = intent_model.predict_proba(message)
    intent = max(probs, key=probs.get)
    return intent, probs[intent]


def looks_like_advert(message):
    """A long message, or one with a Rand amount / phone number, is probably a pasted advert."""
    words = len(message.split())
    toks = set(ai.tokens(message))
    return words >= 25 or (words >= 10 and bool(toks & {"moneyamount", "phonenumber", "emailaddress"}))


def extract_details(message, cities):
    """Rule-based entity extraction: city, job type and topic keywords."""
    low = message.lower()
    city = next((c for c in cities if re.search(r"\b" + re.escape(c.lower()) + r"\b", low)), None)
    words = re.findall(r"[a-z][a-z0-9+#]*", low)
    job_type = next((JOB_TYPES[w] for w in words if w in JOB_TYPES and JOB_TYPES[w] != "Job"), None)
    city_words = set(city.lower().split()) if city else set()
    keywords = [w for w in ai.tokens(message) if w not in REQUEST_WORDS and w not in city_words and w not in JOB_TYPES]
    return city, job_type, keywords


SCAM_TIPS = ("Here are the main warning signs of a fake job:\n"
             "1. They ask you to PAY anything: registration, training, uniform, ID card or 'processing' fees. "
             "Real employers never charge you to get a job.\n"
             "2. Contact is only via WhatsApp or a cellphone number, with no company email or office address.\n"
             "3. 'No interview', 'no experience', 'start tomorrow', 'guaranteed placement'.\n"
             "4. Pay that is too good to be true, e.g. R5000 a week for typing from home.\n"
             "5. They pressure you: 'only 3 spots left', 'pay before Friday'.\n"
             "If you were scammed: stop paying, keep the messages as evidence, report it to your bank and the "
             "SAPS, and warn your friends. You can paste any advert here and I will check it for you.")

HOW_TO = ("How to use CareerLink SA:\n"
          "1. Register as a Student (top right), then open My Profile to add your course, skills and CV.\n"
          "2. Browse Jobs, or ask me to find jobs for you. Open a job and click Apply.\n"
          "3. You get an email and a PDF confirmation for every application.\n"
          "4. When a company shortlists you, the interview date and time appear on your dashboard and in your email.\n"
          "Companies register, wait for admin approval, then post jobs. Every new job is checked by the AI for scams.")


def respond(message, state, tools):
    """Main agent loop for one message.
    state: dict remembered between messages (e.g. what the agent is waiting for).
    tools: dict of functions given by the web app: check_advert, search_jobs, recommend_jobs,
           my_applications, cities, user_role, user_name.
    Returns a dict: text, intent, confidence, trace (reasoning steps), jobs, check, suggestions."""
    message = (message or "").strip()[:3000]
    trace = [f"Perceive: received a message of {len(message.split())} words"]
    out = {"text": "", "jobs": [], "check": None, "suggestions": [], "trace": trace}

    # 1. DECIDE: is the agent waiting for an advert, does the message look like an advert, or classify it
    if state.get("awaiting") == "advert" and len(message.split()) >= 6:
        intent, conf = "check_advert", 1.0
        trace.append("Decide: I asked for an advert in my last message, so this must be the advert")
    elif looks_like_advert(message):
        intent, conf = "check_advert", 1.0
        trace.append("Decide: long text with money/phone patterns, so this looks like a pasted job advert")
    else:
        intent, conf = classify(message)
        ranked = sorted(intent_model.predict_proba(message).items(), key=lambda x: -x[1])[:3]
        trace.append("Decide: intent classifier (Naive Bayes) -> " +
                     ", ".join(f"{INTENT_LABELS[i]} {p * 100:.0f}%" for i, p in ranked))
    state.pop("awaiting", None)
    out["intent"], out["confidence"] = intent, round(conf, 2)

    # Topic guard: the agent only works on careers. Greetings/thanks are allowed when they are short.
    small_talk = intent in ("greeting", "thanks") and len(message.split()) <= 5
    if conf < 1 and not small_talk and intent != "out_of_scope" and topic_check(message) is None:
        trace.append("Decide: no career-related words found (jobs, CV, interview, scam, skills...), "
                     "so this is outside my job")
        intent = "out_of_scope"
        out["intent"] = intent
    familiar = known_word_share(message) if intent != "check_advert" or conf < 1 else 1.0
    if familiar < 0.5 and conf < 1:
        trace.append(f"Decide: only {familiar * 100:.0f}% of the words are familiar to me, so I don't trust the guess")
        conf = min(conf, 0.3)
    if intent == "out_of_scope":
        out["text"] = ("I'm CareerBot, so I can only help with jobs, internships, applications and job scams. "
                       "Try one of these:")
        out["suggestions"] = SUGGESTIONS
        trace.append("Respond: politely stayed within my job (out-of-scope question)")
        return out

    if conf < CONFIDENCE_THRESHOLD:
        trace.append(f"Decide: confidence {conf * 100:.0f}% is below {CONFIDENCE_THRESHOLD * 100:.0f}%, "
                     "so I ask instead of guessing")
        out["text"] = ("Sorry, I'm not sure what you mean. I can check if a job advert is a scam, find jobs, "
                       "recommend jobs that match your skills, or show your applications. Try one of these:")
        out["suggestions"] = SUGGESTIONS
        return out

    # 2. ACT: run the tool for this intent
    if intent in TOOLS:
        trace.append(f"Act: using tool {TOOLS[intent]}")

    if intent == "greeting":
        name = tools["user_name"]()
        out["text"] = (f"Hi{' ' + name.split()[0] if name else ''}! I'm CareerBot, the CareerLink SA AI agent. "
                       "I can check if a job advert is a scam, find jobs and internships, recommend jobs that "
                       "match your skills, and track your applications. What do you need?")
        out["suggestions"] = SUGGESTIONS

    elif intent == "check_advert":
        if not looks_like_advert(message) and len(message.split()) < 15:
            state["awaiting"] = "advert"
            trace.append("Act: no advert text yet, so I ask for it and remember that I'm waiting")
            out["text"] = ("Sure! Paste the full job advert here (copy it from WhatsApp, Facebook or the website) "
                           "and I'll check it.")
        else:
            check = tools["check_advert"](message)
            out["check"] = check
            trace.append(f"Observe: scam probability {check['pct']}% -> {check['level']}")
            if check["level"] == "scam":
                out["text"] = ("Warning: this looks like a SCAM. Do NOT pay any money or send your ID. "
                               "Real employers never ask for fees.")
            elif check["level"] == "suspicious":
                out["text"] = ("This advert is suspicious. Check that the company is real (website, office "
                               "address, company email) before you apply, and never pay anything.")
            else:
                out["text"] = ("This advert looks genuine to me. Still, never pay any fee, and apply through "
                               "official company channels.")
            out["suggestions"] = ["How do I spot a fake job?", "Find internships", "Check another advert"]

    elif intent == "search_jobs":
        city, job_type, keywords = extract_details(message, tools["cities"]())
        trace.append(f"Act: extracted details -> city: {city or 'any'}, type: {job_type or 'any'}, "
                     f"keywords: {', '.join(keywords) or 'none'}")
        jobs = tools["search_jobs"](keywords, city, job_type)
        relaxed = False
        if not jobs and keywords:
            jobs = tools["search_jobs"]([], city, job_type)
            relaxed = True
            trace.append("Observe: no exact results, so I searched again without the keywords")
        trace.append(f"Observe: found {len(jobs)} job(s)")
        what = job_type.lower() if job_type else "opportunity"
        if len(jobs) != 1 or relaxed:
            what = what + "s" if job_type else "opportunities"
        where = f" in {city}" if city else ""
        if jobs:
            out["text"] = (f"I couldn't find {' '.join(keywords)} {what}{where}, but here are other open "
                           f"{what}{where}:" if relaxed else f"I found {len(jobs)} open {what}{where}:")
        else:
            out["text"] = f"There are no open {what}{where} right now. Try another city or type."
        out["jobs"] = jobs[:5]
        out["suggestions"] = ["Recommend jobs for me", "Find learnerships", "Is this job a scam?"]

    elif intent == "recommend":
        if tools["user_role"]() != "student":
            trace.append("Observe: the user is not logged in as a student, so there is no profile to match")
            out["text"] = ("To recommend jobs I need your course and skills. Please log in as a student "
                           "(and fill in My Profile), then ask me again.")
            out["suggestions"] = ["Find internships", "How do I register?"]
        else:
            recs = tools["recommend_jobs"]()
            trace.append(f"Observe: TF-IDF recommender ranked {len(recs)} job(s) against your profile")
            if recs:
                out["text"] = "Based on your course and skills, these are your best matches:"
                out["jobs"] = recs[:4]
            else:
                out["text"] = ("I couldn't find a good match yet. Add more skills in My Profile so I can "
                               "match you better.")
            out["suggestions"] = ["Check my applications", "Find internships"]

    elif intent == "my_applications":
        if tools["user_role"]() != "student":
            trace.append("Observe: the user is not logged in as a student")
            out["text"] = "Please log in as a student and I'll show your applications and interviews."
        else:
            apps = tools["my_applications"]()
            trace.append(f"Observe: found {len(apps)} application(s)")
            if not apps:
                out["text"] = "You haven't applied for any jobs yet. Want me to recommend some?"
                out["suggestions"] = ["Recommend jobs for me"]
            else:
                lines = []
                for a in apps:
                    line = f"- {a['title']} at {a['company_name']}: {a['status']}"
                    if a["interview_date"]:
                        line += (f" (interview {a['interview_date']} at {a['interview_time'] or 'time TBC'}, "
                                 f"{a['interview_type'] or ''})")
                    lines.append(line)
                interviews = sum(1 for a in apps if a["interview_date"])
                if "interview" in message.lower() and not interviews:
                    lines.append("No interview has been scheduled yet. I'll show it here (and you'll get an "
                                 "email) as soon as a company shortlists you.")
                out["text"] = (f"You have {len(apps)} application(s)"
                               f"{f' and {interviews} interview(s)' if interviews else ''}:\n" + "\n".join(lines))
                out["suggestions"] = ["Recommend jobs for me", "How do I spot a fake job?"]

    elif intent == "skill_gap":
        if tools["user_role"]() != "student":
            trace.append("Observe: the user is not logged in as a student, so there is no profile to compare")
            out["text"] = "Log in as a student (and add your skills in My Profile), and I'll tell you which skills to learn next."
        else:
            gaps = tools["skill_gaps"]()
            trace.append(f"Observe: compared your skills with all open jobs, found {len(gaps)} useful skill(s) to learn")
            if gaps:
                out["text"] = "Learning these skills would make you a match for more open jobs:\n" + "\n".join(
                    f"- {g['skill']}: asked for by {g['jobs']} job{'s' if g['jobs'] != 1 else ''} "
                    f"({', '.join(g['titles'][:3])})" for g in gaps)
            else:
                out["text"] = "You already have the skills that the open jobs ask for. Nice work!"
            out["suggestions"] = ["Recommend jobs for me", "Find internships"]

    elif intent == "scam_tips":
        out["text"] = SCAM_TIPS
        out["suggestions"] = ["Check an advert for me", "Find internships"]

    elif intent == "how_to_apply":
        out["text"] = HOW_TO
        out["suggestions"] = ["Find internships", "Recommend jobs for me"]

    else:  # thanks
        out["text"] = "You're welcome! Good luck with your job search, and remember: never pay to get a job."

    trace.append("Respond: answer sent")
    return out

"""
CareerLink SA - AI model training and evaluation report.

Run in Command Prompt:   python ml_report.py
Test your own advert:    python ml_report.py "Earn R5000 weekly, pay R200 registration fee"
"""
import os
import sqlite3
import sys
import time

import ai

LINE = "=" * 66


def pct(x):
    return f"{x * 100:5.1f}%"


def main():
    print(LINE)
    print(" CareerLink SA - AI Fake-Job Detector: training report")
    print(LINE)

    feedback = []
    db_path = os.path.join(ai.BASE_DIR, "portal.db")
    if os.path.exists(db_path):
        try:
            with sqlite3.connect(db_path) as db:
                feedback = db.execute("SELECT text, label FROM ml_feedback").fetchall()
        except sqlite3.Error:
            pass

    start = time.time()
    m = ai.detector.train(feedback)
    took = time.time() - start

    print(" Experiment: 3 algorithms, same data, 3 tests")
    print("   A = 5-fold cross-validation   B = separate test set   C = new-style adverts")
    print(f" {'Algorithm':<28}{'A acc':>8}{'B acc':>8}{'C acc':>8}{'C F1':>8}")
    for r in ai.detector.comparison:
        star = " <- chosen" if r["name"] == m["name"] else ""
        print(f" {r['name']:<28}{pct(r['cv']['accuracy']):>8}{pct(r['test']['accuracy']):>8}"
              f"{pct(r['shift']['accuracy']):>8}{pct(r['shift']['f1']):>8}{star}")
    print(LINE)
    print(f" Production model: {m['name']} (unigrams + bigrams, Platt-calibrated probabilities)")
    print(f" Training data  : {m['train_samples']} labelled adverts  ({m['legit']} genuine / {m['scam']} scam)")
    print(f" Admin feedback : {m['feedback_samples']} extra examples learned from admin decisions")
    print(f" Vocabulary     : {len(ai.detector.model.vocab)} features")
    print(f" Training time  : {took:.2f} seconds (3 algorithms x 3 experiments + calibration)")
    print(LINE)
    print(f" {'Metric':<12}{'A. 5-fold CV':>16}{'B. Test set':>16}{'C. New-style':>16}")
    for key, label in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]:
        print(f" {label:<12}{pct(m['cv'][key]):>16}{pct(m['test'][key]):>16}{pct(m['shift'][key]):>16}")
    print(LINE)
    cv = m["cv"]
    print(" Confusion matrix (cross-validation, positive class = scam)")
    print(f"                     Predicted scam   Predicted genuine")
    print(f"   Actual scam       {cv['tp']:>10}       {cv['fn']:>10}")
    print(f"   Actual genuine    {cv['fp']:>10}       {cv['tn']:>10}")
    mistakes = m["test"]["mistakes"] + m["shift"]["mistakes"]
    if mistakes:
        print(LINE)
        print(" Mistakes on unseen adverts (tests B and C):")
        for label, p, text in mistakes:
            print(f"   actual={label:<6} scam prob={p:.2f}  {text[:60]}...")
    print(LINE)
    print(" Strongest scam indicators learned:")
    print("   " + ", ".join(w for w, _ in ai.detector.model.top_indicators("scam", 12)))
    print(LINE)

    examples = sys.argv[1:] or [
        "Junior Python Developer. Requirements: Diploma in IT, Git, SQL. Send your CV before the closing date.",
        "Earn R4000 weekly from home! Pay R200 registration fee. WhatsApp 0821234567 now.",
        "Cashier needed at our store. Matric, customer service experience. Apply in store.",
        "Congratulations, you are selected. Send R300 for your uniform and start tomorrow, no interview.",
    ]
    print(" Predictions:")
    for text in examples:
        p, reasons = ai.detector.score(text)
        verdict = "SCAM      " if p >= ai.SCAM_THRESHOLD else "SUSPICIOUS" if p >= ai.SUSPICIOUS_THRESHOLD else "GENUINE   "
        print(f"   [{verdict}] {p * 100:5.1f}%  {text[:58]}")
        if reasons:
            print(f"        warning signs: {', '.join(reasons)}")
    print(LINE)


if __name__ == "__main__":
    main()

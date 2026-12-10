"""Data-quality review, step 1: mechanical candidate selection over ALL answers (ASAP, Mohler, Powergrading).
Candidates are then read and labelled by Claude (pass 1: non-error / error / unsure; pass 2: unsure items re-judged with the
detailed rubric), and finally decided by the team. AI grading outputs are NOT used anywhere in this review.
Rules (a row can match several):
  T  truncation : gold > 0, answer ends without . ! ? " ) and its last word is a function/connective word
  S  short+high : gold >= 50% of max, word count below the 10th percentile of answers with the same question and gold
                  (not applied to Powergrading: civics answers are short by design)
  D  disagreement: ASAP |r1-r2| >= 2 ; Mohler |r1-r2| / max >= 0.6 ; Powergrading rater_1 differs from rater_2 == rater_3
Output: data/quality/candidates_v1.csv (refuses to overwrite)."""
import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data" / "quality" / "candidates_v1.csv"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
a = pd.read_csv(ROOT / "data" / "processed" / "answers.csv", encoding="utf-8-sig")
a["answer"] = a.answer.fillna(""); a["words"] = a.answer.str.split().str.len(); t = a.answer.str.strip()
FUNC = {"because","and","to","the","of","that","so","but","or","a","an","is","are","they","it","with","in","for","then","which","when",
        "their","this","be","was","as","by","on","if","need","will","would","can","could","from","at","than","also","like","its","there",
        "what","how","you","we","i"}
last = t.str.split().str[-1].fillna("").str.lower().str.strip(",;:")
T = (a.gold > 0) & ~t.str[-1].isin(list('.!?")')) & last.isin(FUNC)
p10 = a.groupby(["question_id", "gold"]).words.transform(lambda s: s.quantile(.10))
S = (a.dataset != "powergrading") & (a.gold >= 0.5 * a.score_max) & (a.gold > 0) & (a.words < p10)
d = (a.rater_1 - a.rater_2).abs()
D = ((a.dataset == "asap") & (d >= 2)) | ((a.dataset == "mohler") & (d / a.score_max >= 0.6)) | \
    ((a.dataset == "powergrading") & (a.rater_2 == a.rater_3) & (a.rater_1 != a.rater_2))
a["rules"] = (T.map({True: "T", False: ""}) + S.map({True: "S", False: ""}) + D.map({True: "D", False: ""}))
c = a[a.rules != ""][["dataset", "question_id", "answer_id", "rules", "score_max", "rater_1", "rater_2", "rater_3", "gold", "words", "answer"]]
c.to_csv(OUT, index=False, encoding="utf-8-sig")
print(c.groupby("dataset").size().to_dict(), "total", len(c), "->", OUT)
print(c.groupby(["dataset", "question_id"]).size().to_string())

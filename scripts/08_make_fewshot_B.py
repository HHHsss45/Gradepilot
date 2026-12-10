"""Step 6-1 (few-shot B): pick scored example answers from ASAP training data for each pilot question.
Rule: not in the pilot sample, both raters gave the same score, 2 per score level, random (seed 1710).
Output: data/fewshot/examples_B_v1.csv (refuses to overwrite)."""
import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "fewshot" / "examples_B_v1.csv"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
SETS, PER_LEVEL, SEED = ["asap_1", "asap_3", "asap_10"], 2, 1710
a = pd.read_csv(ROOT / "data" / "processed" / "1. ASAP-SAS" / "answers.csv", encoding="utf-8-sig")
pilot = set(pd.read_csv(ROOT / "data" / "pilot" / "pilot_sample.csv").answer_id)
pool = a[a.question_id.isin(SETS) & ~a.answer_id.isin(pilot) & (a.rater_1 == a.rater_2)]
ex = (pool.groupby(["question_id", "gold"], group_keys=False).apply(lambda g: g.sample(PER_LEVEL, random_state=SEED))
          [["question_id", "answer_id", "gold", "answer"]].rename(columns={"gold": "score"}).sort_values(["question_id", "score"]))
OUT.parent.mkdir(parents=True, exist_ok=True); ex.to_csv(OUT, index=False, encoding="utf-8-sig")
print(ex.groupby("question_id").size().to_dict(), "->", OUT)

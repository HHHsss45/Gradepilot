"""Pilot sample: ASAP Sets 1, 3, 10; 30 answers per set, stratified equally across gold score levels.
Output: data/pilot/pilot_sample.csv (answers joined with question text)."""
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data" / "processed" / "1. ASAP-SAS"
OUT = ROOT / "data" / "pilot"; OUT.mkdir(parents=True, exist_ok=True)
SETS, N_PER_SET, SEED = ["asap_1", "asap_3", "asap_10"], 30, 1710

a = pd.read_parquet(P / "answers.parquet"); q = pd.read_parquet(P / "questions.parquet")
parts = []
for qid in SETS:
    g = a[a.question_id == qid]
    levels = sorted(g.gold.unique()); per = N_PER_SET // len(levels); extra = N_PER_SET - per * len(levels)
    for i, lv in enumerate(levels):
        n = per + (1 if i < extra else 0)          # spread the remainder over the lowest levels
        parts.append(g[g.gold == lv].sample(n, random_state=SEED))
s = pd.concat(parts).merge(q[["question_id", "question", "reference"]], on="question_id")
s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)   # shuffle order
s.to_csv(OUT / "pilot_sample.csv", index=False, encoding="utf-8-sig")
print(s.groupby(["question_id", "gold"]).size().unstack(fill_value=0))
print("rows:", len(s), "| human exact agreement in sample:", round((s.rater_1 == s.rater_2).mean(), 3))

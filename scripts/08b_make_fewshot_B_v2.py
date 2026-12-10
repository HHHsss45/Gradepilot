"""Step 6-1 few-shot B, version 2. Same rule as v1 (not in pilot, both raters agree, 2 per score level, seed 1710),
plus manual screening: an example is excluded only if its visible text cannot support its score
(e.g. text cut off by transcription but scored high). Short or unfinished answers whose score matches the text are kept.
Excluded after manual review: see EXCLUDE (reasons recorded in the research log, which is not part of this repository). Replacement = next answer in the same random order.
Output: data/fewshot/examples_B_v2.csv (refuses to overwrite)."""
import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "fewshot" / "examples_B_v2.csv"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
SETS, PER_LEVEL, SEED = ["asap_1", "asap_3", "asap_10"], 2, 1710
EXCLUDE = {"asap_99": "Set 1, score 3 (both raters), text ends mid-sentence 'They need to' (12 words): text cannot support score 3"}
a = pd.read_csv(ROOT / "data" / "processed" / "1. ASAP-SAS" / "answers.csv", encoding="utf-8-sig")
pilot = set(pd.read_csv(ROOT / "data" / "pilot" / "pilot_sample.csv").answer_id)
pool = a[a.question_id.isin(SETS) & ~a.answer_id.isin(pilot) & (a.rater_1 == a.rater_2)]
parts = []
for (q, lv), g in pool.groupby(["question_id", "gold"]):
    order = g.sample(frac=1, random_state=SEED)            # same random order as v1's first picks
    parts.append(order[~order.answer_id.isin(EXCLUDE)].head(PER_LEVEL))
ex = pd.concat(parts)[["question_id", "answer_id", "gold", "answer"]].rename(columns={"gold": "score"}).sort_values(["question_id", "score"])
ex.to_csv(OUT, index=False, encoding="utf-8-sig"); print(ex.groupby("question_id").size().to_dict(), "->", OUT)

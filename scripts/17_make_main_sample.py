"""Step 7 (main experiment) sample + few-shot B examples + opus subset. No API calls.
Pool = all answers minus transcription errors (data/quality/exclude_transcription_v1.csv).
Few-shot examples are drawn first and removed from the evaluation sample (no overlap).
  ASAP (10 sets): examples = examples_B_v2 for Sets 1, 3, 10 (pilot, already screened); other sets: 2 per score level,
                  both raters agree, not flagged by quality review (qc_claude_label != E), >= 5 words, random (seed 1710).
                  evaluation = 200 random answers per set from the rest.
  Mohler (E01-E10, 62 questions, ~27 answers each): examples = 3 per question (high = gold 5, mid = 3-4, low = 0-2;
                  if a band is empty take the next band), preferring raters-agree & unflagged; evaluation = all the rest.
  Powergrading (10 questions): examples = 2 correct + 2 incorrect per question, all 3 judges agree;
                  evaluation = 100 random per question from the rest.
  Opus subset (upper-tier reference): ASAP 30/set (300), Mohler 100, Powergrading 100, random from evaluation.
Quality flags (qc_*) are carried into the sample so results can be reported with/without flagged answers.
Outputs (refuse to overwrite): data/main/sample_v1.csv, data/main/opus_subset_v1.csv, data/fewshot/examples_main_B_v1.csv"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; SEED = 1710
OUT_S, OUT_O, OUT_E = ROOT/"data/main/sample_v1.csv", ROOT/"data/main/opus_subset_v1.csv", ROOT/"data/fewshot/examples_main_B_v1.csv"
for p in (OUT_S, OUT_O, OUT_E):
    if p.exists(): sys.exit(f"STOP: {p} exists")
a = pd.read_csv(ROOT/"data/processed/answers.csv", encoding="utf-8-sig")
q = pd.read_csv(ROOT/"data/processed/questions.csv", encoding="utf-8-sig")
f = pd.read_csv(ROOT/"data/quality/quality_flags_v2.csv", encoding="utf-8-sig")
qc = [c for c in f.columns if c.startswith("qc_")]
a = a.merge(f[["answer_id"] + qc], on="answer_id")
a["words"] = a.answer.fillna("").str.split().str.len()
pool = a[~a.qc_exclude_transcription].copy()
clean = (pool.qc_claude_label != "E")
rng = np.random.default_rng(SEED)
ex_parts = []
# ---- ASAP ----
old = pd.read_csv(ROOT/"data/fewshot/examples_B_v2.csv", encoding="utf-8-sig"); old["source"] = "examples_B_v2"
ex_parts.append(old[["question_id", "answer_id", "score", "answer", "source"]])
P = pool[(pool.dataset == "asap") & ~pool.question_id.isin(old.question_id) & (pool.rater_1 == pool.rater_2) & clean & (pool.words >= 5)]
for (qid, lv), g in P.groupby(["question_id", "gold"]):
    s = g.sample(min(2, len(g)), random_state=SEED)
    ex_parts.append(s[["question_id", "answer_id", "gold", "answer"]].rename(columns={"gold": "score"}).assign(source="asap_rule"))
# ---- Mohler ----
M = pool[(pool.dataset == "mohler") & (pool.question_id.str.extract(r"_(E\d\d)")[0] <= "E10")].copy()
bands = [("high", lambda g: g == 5), ("mid", lambda g: (g >= 3) & (g < 5)), ("low", lambda g: g < 3)]
for qid, g in M.groupby("question_id"):
    g = g.sample(frac=1, random_state=SEED); g["pref"] = (~((g.rater_1 == g.rater_2) & (g.qc_claude_label != "E"))).astype(int)
    taken = []
    for name, fn in bands:
        cand = g[fn(g.gold) & ~g.answer_id.isin(taken)].sort_values("pref", kind="stable")
        if len(cand): taken.append(cand.answer_id.iloc[0])
    rest = g[~g.answer_id.isin(taken)].sort_values("pref", kind="stable")
    while len(taken) < 3 and len(rest): taken.append(rest.answer_id.iloc[0]); rest = rest.iloc[1:]
    s = g[g.answer_id.isin(taken)]
    ex_parts.append(s[["question_id", "answer_id", "gold", "answer"]].rename(columns={"gold": "score"}).assign(source="mohler_rule"))
# ---- Powergrading ----
G = pool[(pool.dataset == "powergrading") & (pool.rater_1 == pool.rater_2) & (pool.rater_2 == pool.rater_3)]
for (qid, lv), g in G.groupby(["question_id", "gold"]):
    s = g.sample(min(2, len(g)), random_state=SEED)
    ex_parts.append(s[["question_id", "answer_id", "gold", "answer"]].rename(columns={"gold": "score"}).assign(source="pg_rule"))
ex = pd.concat(ex_parts).sort_values(["question_id", "score"], kind="stable")
exids = set(ex.answer_id)
# ---- evaluation sample ----
E = pool[~pool.answer_id.isin(exids)]
parts = [E[E.dataset == "asap"].groupby("question_id", group_keys=False).apply(lambda g: g.sample(200, random_state=SEED)),
         E[(E.dataset == "mohler") & E.answer_id.isin(M.answer_id)],
         E[E.dataset == "powergrading"].groupby("question_id", group_keys=False).apply(lambda g: g.sample(100, random_state=SEED))]
S = pd.concat(parts).merge(q[["question_id", "question", "reference"]], on="question_id")
assert not set(S.answer_id) & exids
S = S.sample(frac=1, random_state=SEED).reset_index(drop=True)
O = pd.concat([S[S.dataset == "asap"].groupby("question_id", group_keys=False).apply(lambda g: g.sample(30, random_state=SEED)),
               S[S.dataset == "mohler"].sample(100, random_state=SEED), S[S.dataset == "powergrading"].sample(100, random_state=SEED)])
OUT_S.parent.mkdir(parents=True, exist_ok=True)
S.to_csv(OUT_S, index=False, encoding="utf-8-sig"); O.to_csv(OUT_O, index=False, encoding="utf-8-sig"); ex.to_csv(OUT_E, index=False, encoding="utf-8-sig")
print("evaluation:", S.groupby("dataset").size().to_dict(), "questions:", S.question_id.nunique(), "| opus subset:", O.groupby("dataset").size().to_dict())
print("examples:", ex.assign(ds=ex.question_id.str.split("_").str[0]).groupby("ds").size().to_dict(), "| per question min/max:", ex.groupby("question_id").size().agg(["min","max"]).to_dict())
print("flags in evaluation sample:", S.groupby("dataset").qc_human_issue.value_counts().to_dict())

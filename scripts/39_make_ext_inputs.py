"""Rebuild the input files of the extension API runs (they were first created before this script existed).
Default mode = VERIFY: rebuild in memory and check that each existing file has the same answers in the same order
(nothing is written). Mode 'write' writes only files that do not exist yet.
  data/main/opus_mohler_ext_v1.csv : Mohler answers of sample_v1 not in opus_subset_v1 (1,435), sample order
  data/main/opus_asap_ext_v1.csv   : per ASAP question, 100 - (existing opus answers) random answers (seed 1710, questions in
                                     sorted order, one generator), interleaved by rank then question (700)
  data/main/opus_pg_ext_v1.csv     : Powergrading answers not in opus_subset_v1, random order (seed 1710) (900)
  data/main/retest_v1.csv          : 500 random answers of sample_v1 (seed 1710)
  data/main/sc_v1.csv              : all ASAP + Mohler answers of sample_v1 (3,535)"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; M = ROOT / "data/main"
S = pd.read_csv(M / "sample_v1.csv", encoding="utf-8-sig"); O = pd.read_csv(M / "opus_subset_v1.csv", encoding="utf-8-sig")
B = {}
B["opus_mohler_ext_v1"] = S[(S.dataset == "mohler") & (~S.answer_id.isin(O.answer_id))]
A = S[(S.dataset == "asap") & (~S.answer_id.isin(O.answer_id))]; have = O[O.answer_id.str.startswith("asap")].question_id.value_counts()
rng = np.random.default_rng(1710); parts = []
for q, g in A.groupby("question_id"):
    n = 100 - int(have.get(q, 0)); g = g.iloc[rng.permutation(len(g))[:n]].copy(); g["_r"] = range(len(g)); parts.append(g)
B["opus_asap_ext_v1"] = pd.concat(parts).sort_values(["_r", "question_id"]).drop(columns="_r")
X = S[(S.dataset == "powergrading") & (~S.answer_id.isin(O.answer_id))]; B["opus_pg_ext_v1"] = X.iloc[np.random.default_rng(1710).permutation(len(X))]
B["retest_v1"] = S.iloc[np.random.default_rng(1710).permutation(len(S))[:500]]
B["sc_v1"] = S[S.dataset.isin(["asap", "mohler"])]
write = len(sys.argv) > 1 and sys.argv[1] == "write"; bad = 0
for name, df in B.items():
    p = M / f"{name}.csv"
    if p.exists():
        old = pd.read_csv(p, encoding="utf-8-sig"); same = old.answer_id.tolist() == df.answer_id.tolist()
        print(f"{name}: rebuilt {len(df)} rows, existing {len(old)} rows, same answers and order = {same}"); bad += not same
    elif write: df.to_csv(p, index=False, encoding="utf-8-sig"); print(f"{name}: written {len(df)}")
    else: print(f"{name}: missing (run with 'write')")
sys.exit(1 if bad else 0)

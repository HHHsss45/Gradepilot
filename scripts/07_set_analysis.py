"""Pilot analysis by question (ASAP set): accuracy/bias by gold level, human-disagreement items, how many models were wrong per answer.
Usage: python3 scripts/07_set_analysis.py <run_glob> <out_txt>   e.g. "data/llm_runs/pilot_zs_*" data/llm_runs/set_analysis_pilot_zs_v1.txt"""
import sys, glob, io, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
runs, out = sys.argv[1], Path(sys.argv[2])
if out.exists(): sys.exit(f"STOP: {out} exists")
s = pd.read_csv("data/pilot/pilot_sample.csv")[["answer_id", "answer"]]
fr = []
for f in sorted(glob.glob(runs + "/graded.csv")):
    d = pd.read_csv(f); d["m"] = Path(f).parent.name; fr.append(d)
g = pd.concat(fr).merge(s, on="answer_id"); g = g[g.parse_ok == True]
g["err"] = g.ai_score != g.gold; g["diff"] = g.ai_score - g.gold; g["human_disagree"] = g.gold != g.rater_2
buf = io.StringIO(); pd.set_option("display.width", 220)
with redirect_stdout(buf):
    print("== pooled over models: n, accuracy, mean(AI-gold) by set x gold ==")
    print(g.groupby(["question_id", "gold"]).agg(n=("err", "size"), acc=("err", lambda x: 1 - x.mean()), bias=("diff", "mean")).round(2).to_string())
    print("\n== accuracy by model, set x gold ==")
    print(g.pivot_table(index=["question_id", "gold"], columns="m", values="err", aggfunc=lambda x: round(1 - x.mean(), 2)).to_string())
    print("\n== accuracy when the two humans disagree vs agree ==")
    print(g.groupby(["question_id", "human_disagree"]).err.agg(n="size", acc=lambda x: round(1 - x.mean(), 2)).to_string())
    w = g.pivot_table(index=["answer_id", "question_id", "gold"], columns="m", values="ai_score").reset_index()
    mc = [c for c in w.columns if c not in ("answer_id", "question_id", "gold")]
    w["n_wrong"] = w[mc].ne(w.gold, axis=0).sum(1)
    print(f"\n== number of models (of {len(mc)}) wrong per answer ==")
    print(w.groupby("question_id").n_wrong.value_counts().unstack(fill_value=0).to_string())
out.write_text(buf.getvalue()); print(buf.getvalue())

"""Compare several graded runs on the same sample (per question, next to the human baseline).
Usage: python3 scripts/06_compare_runs.py <out_prefix> data/llm_runs/<tag1> data/llm_runs/<tag2> ...
Writes <out_prefix>_by_question.csv and <out_prefix>_overall.csv (new files; refuses to overwrite)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def auroc(score, y):  # P(score of an error > score of a correct one); ties count 1/2
    s1, s0 = score[y == 1], score[y == 0]
    if len(s1) == 0 or len(s0) == 0: return np.nan
    return ((s1[:, None] > s0[None, :]).mean() + 0.5 * (s1[:, None] == s0[None, :]).mean())
out = Path(sys.argv[1]); runs = sys.argv[2:]
for p in (Path(f"{out}_by_question.csv"), Path(f"{out}_overall.csv")):
    if p.exists(): sys.exit(f"STOP: {p} exists; choose a new out_prefix")
byq, overall = [], []
for r in runs:
    g = pd.read_csv(Path(r) / "graded.csv"); model = g.model.iloc[0]; ok = g[g.parse_ok == True].copy()
    ok["err"] = (ok.ai_score != ok.gold).astype(int)
    for q, d in ok.groupby("question_id"):
        hi = int(d.score_max.iloc[0])
        byq.append(dict(model=model, question=q, n=len(d), human_exact=(d.gold == d.rater_2).mean(), ai_exact=1 - d.err.mean(),
                        human_qwk=qwk(d.gold, d.rater_2, hi), ai_qwk=qwk(d.gold, d.ai_score, hi), ai_minus_gold=(d.ai_score - d.gold).mean()))
    overall.append(dict(model=model, parsed=f"{len(ok)}/{len(g)}", cost_usd=g.cost_usd.sum(), latency_s=g.latency_s.mean(),
                        ai_exact=1 - ok.err.mean(), ai_minus_gold=(ok.ai_score - ok.gold).mean(),
                        conf_median=ok.confidence.median(), conf_min=ok.confidence.min(), conf_n_unique=ok.confidence.nunique(),
                        auroc_lowconf_predicts_error=auroc(-ok.confidence.values, ok.err.values)))
b = pd.DataFrame(byq).round(3); o = pd.DataFrame(overall).round(4)
b.to_csv(f"{out}_by_question.csv", index=False); o.to_csv(f"{out}_overall.csv", index=False)
pd.set_option("display.width", 200)
print(o.to_string(index=False)); print(); print(b.pivot(index="model", columns="question", values=["ai_qwk", "ai_minus_gold"]).to_string())
print("\nhuman baseline:", b.drop_duplicates("question")[["question", "human_exact", "human_qwk"]].to_string(index=False))

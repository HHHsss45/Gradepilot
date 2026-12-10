"""Summarize a graded run: parse rate, AI vs human agreement (per question, next to the human baseline), confidence, cost.
Usage: python3 scripts/05_pilot_report.py data/llm_runs/<tag>/graded.csv"""
import sys, numpy as np, pandas as pd
def qwk(x, y, lo, hi):
    cats = np.arange(lo, hi + 1); k = len(cats)
    O = np.zeros((k, k)); np.add.at(O, (np.searchsorted(cats, x), np.searchsorted(cats, y)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
g = pd.read_csv(sys.argv[1]); ok = g[g.parse_ok == True].copy()
print(f"rows {len(g)} | parsed ok {len(ok)} ({len(ok)/len(g):.0%}) | notes: {g.note.fillna('').replace('', 'ok').value_counts().to_dict()}")
print(f"cost total ${g.cost_usd.sum():.4f} | per call ${g.cost_usd.mean():.5f} | mean latency {g.latency_s.mean():.1f}s")
rows = []
for q, d in ok.groupby("question_id"):
    hi = int(d.score_max.iloc[0])
    rows.append(dict(question=q, n=len(d), human_exact=round((d.gold == d.rater_2).mean(), 3), ai_exact=round((d.gold == d.ai_score).mean(), 3),
                     human_qwk=round(qwk(d.gold.astype(int), d.rater_2.astype(int), 0, hi), 3), ai_qwk=round(qwk(d.gold.astype(int), d.ai_score.astype(int), 0, hi), 3),
                     ai_minus_gold_mean=round((d.ai_score - d.gold).mean(), 2), ai_error_rate=round((d.gold != d.ai_score).mean(), 3)))
print(pd.DataFrame(rows).to_string(index=False))
ok["correct"] = ok.gold == ok.ai_score
print("\nconfidence distribution:", ok.confidence.describe()[["min", "25%", "50%", "75%", "max"]].to_dict())
print("accuracy by confidence band:")
print(ok.groupby(pd.cut(ok.confidence, [0, 70, 80, 90, 95, 100], include_lowest=True), observed=True).correct.agg(["count", "mean"]).round(3).to_string())
print("\nconfusion (rows gold, cols AI):")
for q, d in ok.groupby("question_id"): print(q); print(pd.crosstab(d.gold, d.ai_score).to_string())

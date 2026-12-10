"""Direct paired comparison few-shot A (pilot_fsA_v1) vs few-shot B (pilot_fsB_v2), same 90 answers.
Bootstrap CI resamples answers within question (2,000 draws, seed 1710). Also pooled over the 4 models.
Usage: python3 scripts/11_compare_A_vs_B.py <out_csv>   (refuses to overwrite)"""
import sys, numpy as np, pandas as pd
from pathlib import Path
out = Path(sys.argv[1])
if out.exists(): sys.exit(f"STOP: {out} exists")
MODELS = ["claude-haiku-5.5", "gpt-6-luna", "deepseek-v4.1-flash-1017", "claude-opus-5.5"]
fr = []
for c, pre in {"B": "pilot_fsB_v2_", "A": "pilot_fsA_v1_"}.items():
    for m in MODELS:
        d = pd.read_csv(f"data/llm_runs/{pre}{m}/graded.csv"); d["cond"] = c; d["m"] = m; fr.append(d)
g = pd.concat(fr); g["correct"] = np.where(g.parse_ok == True, (g.ai_score == g.gold).astype(float), np.nan)
rng = np.random.default_rng(1710); rows = []
def boot(v):
    diff = (v.A - v.B).values; qs = v.question_id.values; b = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(np.where(qs == q)[0], (qs == q).sum()) for q in np.unique(qs)]); b.append(diff[idx].mean())
    return diff.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
w = g.pivot_table(index=["m", "answer_id", "question_id"], columns="cond", values="correct").reset_index().dropna(subset=["A", "B"])
for m in MODELS + ["ALL 4 (pooled)"]:
    v0 = w if m.startswith("ALL") else w[w.m == m]
    for scope in ["all", "asap_1", "asap_10", "asap_3"]:
        v = v0 if scope == "all" else v0[v0.question_id == scope]
        if m.startswith("ALL"):   # resample answers within question; keep the 4 models' results of an answer together
            v = v.groupby(["answer_id", "question_id"])[["A", "B"]].mean().reset_index()
        d, lo, hi = boot(v)
        a_only = int(((v.A > v.B)).sum()) if not m.startswith("ALL") else None
        b_only = int(((v.B > v.A)).sum()) if not m.startswith("ALL") else None
        rows.append(dict(model=m, scope=scope, n_answers=len(v), A_minus_B=d, ci_lo=lo, ci_hi=hi, A_right_B_wrong=a_only, B_right_A_wrong=b_only))
r = pd.DataFrame(rows).round(3); r.to_csv(out, index=False); pd.set_option("display.width", 200); print(r.to_string(index=False))

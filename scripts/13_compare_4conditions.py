"""Compare zero-shot / few-shot B / few-shot A / few-shot A+B on the same 90 pilot answers (4 models).
Paired differences with bootstrap CI (answers resampled within question, 2,000 draws, seed 1710).
Usage: python3 scripts/13_compare_4conditions.py <out_prefix>  -> <out_prefix>.txt, _summary.csv, _by_question.csv, _paired.csv, _by_gold.csv"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
CONDS = {"zs": "pilot_zs_", "B": "pilot_fsB_v2_", "A": "pilot_fsA_v1_", "AB": "pilot_fsAB_v1_"}
MODELS = ["claude-haiku-5.5", "gpt-6-luna", "deepseek-v4.1-flash-1017", "claude-opus-5.5"]
out = sys.argv[1]
for suf in [".txt", "_summary.csv", "_by_question.csv", "_paired.csv", "_by_gold.csv"]:
    if Path(out + suf).exists(): sys.exit(f"STOP: {out+suf} exists")
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def auroc(score, y):
    s1, s0 = score[y == 1], score[y == 0]
    return np.nan if len(s1) == 0 or len(s0) == 0 else (s1[:, None] > s0[None, :]).mean() + 0.5 * (s1[:, None] == s0[None, :]).mean()
fr = []
for c, pre in CONDS.items():
    for m in MODELS:
        d = pd.read_csv(f"data/llm_runs/{pre}{m}/graded.csv"); d["cond"] = c; d["m"] = m; fr.append(d)
g = pd.concat(fr); g["ok"] = g.parse_ok == True
g["correct"] = np.where(g.ok, (g.ai_score == g.gold).astype(float), np.nan)
S, Q = [], []
for (m, c), d in g.groupby(["m", "cond"]):
    k = d[d.ok]
    S.append(dict(model=m, cond=c, parsed=len(k), cost_usd=d.cost_usd.sum(), exact=k.correct.mean(), ai_minus_gold=(k.ai_score - k.gold).mean(),
                  conf_median=k.confidence.median(), auroc_conf=auroc(-k.confidence.values, 1 - k.correct.values)))
    for q, e in k.groupby("question_id"):
        Q.append(dict(model=m, cond=c, question=q, exact=e.correct.mean(), qwk=qwk(e.gold, e.ai_score, int(e.score_max.iloc[0])),
                      ai_minus_gold=(e.ai_score - e.gold).mean(), human_qwk=qwk(e.gold, e.rater_2, int(e.score_max.iloc[0]))))
S, Q = pd.DataFrame(S), pd.DataFrame(Q)
rng = np.random.default_rng(1710); P = []
w = g.pivot_table(index=["m", "answer_id", "question_id"], columns="cond", values="correct").reset_index()
def boot(diff, qs):
    b = [diff[np.concatenate([rng.choice(np.where(qs == q)[0], (qs == q).sum()) for q in np.unique(qs)])].mean() for _ in range(2000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
for x, y in [("AB", "zs"), ("AB", "A"), ("AB", "B")]:
    for m in MODELS + ["ALL"]:
        v = (w if m == "ALL" else w[w.m == m]).dropna(subset=[x, y])
        for scope in ["all", "asap_1", "asap_10", "asap_3"]:
            vv = v if scope == "all" else v[v.question_id == scope]
            if m == "ALL": vv = vv.groupby(["answer_id", "question_id"])[[x, y]].mean().reset_index()
            diff = (vv[x] - vv[y]).values; lo, hi = boot(diff, vv.question_id.values)
            P.append(dict(compare=f"{x}-{y}", model=m, scope=scope, n=len(vv), diff=diff.mean(), ci_lo=lo, ci_hi=hi))
P = pd.DataFrame(P)
G = g[g.ok].assign(diff=lambda d: d.ai_score - d.gold).groupby(["cond", "question_id", "gold"]).agg(acc=("correct", "mean"), bias=("diff", "mean")).reset_index()
for df, suf in [(S, "_summary.csv"), (Q, "_by_question.csv"), (P, "_paired.csv"), (G, "_by_gold.csv")]: df.round(4).to_csv(out + suf, index=False)
co = ["zs", "B", "A", "AB"]; buf = io.StringIO(); pd.set_option("display.width", 230)
with redirect_stdout(buf):
    print("== exact by model x condition =="); print(S.pivot(index="model", columns="cond", values="exact")[co].round(3).to_string())
    print("\n== cost (USD) =="); print(S.pivot(index="model", columns="cond", values="cost_usd")[co].round(3).to_string())
    print("\n== AUROC (low confidence -> error) =="); print(S.pivot(index="model", columns="cond", values="auroc_conf")[co].round(3).to_string())
    print("\n== mean(AI - gold) =="); print(S.pivot(index="model", columns="cond", values="ai_minus_gold")[co].round(3).to_string())
    print("\n== QWK by question =="); print(Q.pivot_table(index="model", columns=["question", "cond"], values="qwk")[[(q, c) for q in ["asap_1", "asap_10", "asap_3"] for c in co]].round(3).to_string())
    print("\n== human QWK:", Q.drop_duplicates("question").set_index("question").human_qwk.round(3).to_dict())
    print("\n== paired differences in exact agreement (95% CI) — overall =="); print(P[P.scope == "all"].round(3).to_string(index=False))
    print("\n== pooled over 4 models, by question =="); print(P[(P.model == "ALL") & (P.scope != "all")].round(3).to_string(index=False))
    print("\n== pooled 4 models: accuracy by question x gold =="); print(G.pivot_table(index=["question_id", "gold"], columns="cond", values="acc")[co].round(2).to_string())
Path(out + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

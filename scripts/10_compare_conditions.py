"""Compare prompt conditions (zero-shot vs few-shot B vs few-shot A) for the same models on the same 90 pilot answers.
Paired by answer. Bootstrap CI for accuracy differences resamples answers within each question (2,000 draws, seed 1710).
Usage: python3 scripts/10_compare_conditions.py <out_prefix>
Writes <out_prefix>_summary.csv, _by_question.csv, _by_gold.csv, _paired.csv and <out_prefix>.txt (refuses to overwrite)."""
import sys, glob, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
CONDS = {"zs": "pilot_zs_", "fsB": "pilot_fsB_v2_", "fsA": "pilot_fsA_v1_"}
MODELS = ["claude-haiku-5.5", "gpt-6-luna", "deepseek-v4.1-flash-1017", "claude-opus-5.5"]
out = sys.argv[1]
for suf in ["_summary.csv", "_by_question.csv", "_by_gold.csv", "_paired.csv", ".txt"]:
    if Path(out + suf).exists(): sys.exit(f"STOP: {out+suf} exists")
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def auroc(score, y):
    s1, s0 = score[y == 1], score[y == 0]
    if len(s1) == 0 or len(s0) == 0: return np.nan
    return (s1[:, None] > s0[None, :]).mean() + 0.5 * (s1[:, None] == s0[None, :]).mean()
fr = []
for c, pre in CONDS.items():
    for m in MODELS:
        d = pd.read_csv(f"data/llm_runs/{pre}{m}/graded.csv"); d["cond"] = c; d["m"] = m; fr.append(d)
g = pd.concat(fr); g["ok"] = g.parse_ok == True
g["correct"] = np.where(g.ok, (g.ai_score == g.gold).astype(float), np.nan)   # parse failure = missing
summ, byq, paired = [], [], []
for (m, c), d in g.groupby(["m", "cond"]):
    k = d[d.ok]; err = 1 - k.correct.values
    summ.append(dict(model=m, cond=c, parsed=f"{len(k)}/{len(d)}", cost_usd=d.cost_usd.sum(), exact=k.correct.mean(),
                     ai_minus_gold=(k.ai_score - k.gold).mean(), conf_median=k.confidence.median(),
                     auroc_conf=auroc(-k.confidence.values, err)))
    for q, e in k.groupby("question_id"):
        byq.append(dict(model=m, cond=c, question=q, n=len(e), exact=e.correct.mean(), qwk=qwk(e.gold, e.ai_score, int(e.score_max.iloc[0])),
                        ai_minus_gold=(e.ai_score - e.gold).mean(), human_qwk=qwk(e.gold, e.rater_2, int(e.score_max.iloc[0]))))
rng = np.random.default_rng(1710)
for m in MODELS:
    w = g[g.m == m].pivot_table(index=["answer_id", "question_id"], columns="cond", values="correct").reset_index()
    for c in ["fsB", "fsA"]:
        for scope, ww in [("all", w)] + list(w.groupby("question_id")):
            v = ww.dropna(subset=["zs", c]); diff = (v[c] - v.zs).values; qs = v.question_id.values
            boots = []
            for _ in range(2000):
                idx = np.concatenate([rng.choice(np.where(qs == q)[0], (qs == q).sum()) for q in np.unique(qs)])
                boots.append(diff[idx].mean())
            paired.append(dict(model=m, compare=f"{c} - zs", scope=scope, n=len(v), diff_exact=diff.mean(),
                               ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5),
                               fixed=int(((v.zs == 0) & (v[c] == 1)).sum()), broken=int(((v.zs == 1) & (v[c] == 0)).sum())))
bygold = g[g.ok].groupby(["cond", "question_id", "gold"]).agg(n=("correct", "size"), acc=("correct", "mean"),
                                                             bias=("ai_score", lambda s: (s - g.loc[s.index, "gold"]).mean())).reset_index()
S, Q, P = pd.DataFrame(summ), pd.DataFrame(byq), pd.DataFrame(paired)
S.round(4).to_csv(out + "_summary.csv", index=False); Q.round(3).to_csv(out + "_by_question.csv", index=False)
bygold.round(3).to_csv(out + "_by_gold.csv", index=False); P.round(3).to_csv(out + "_paired.csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 230); order = {"zs": 0, "fsB": 1, "fsA": 2}
with redirect_stdout(buf):
    print("== summary (model x condition) =="); print(S.sort_values(["model", "cond"], key=lambda s: s.map(order) if s.name == "cond" else s).round(3).to_string(index=False))
    print("\n== QWK by question =="); print(Q.pivot_table(index="model", columns=["question", "cond"], values="qwk").round(3)[[(q, c) for q in ["asap_1", "asap_10", "asap_3"] for c in ["zs", "fsB", "fsA"]]].to_string())
    print("\n== mean(AI-gold) by question =="); print(Q.pivot_table(index="model", columns=["question", "cond"], values="ai_minus_gold").round(2)[[(q, c) for q in ["asap_1", "asap_10", "asap_3"] for c in ["zs", "fsB", "fsA"]]].to_string())
    print("\n== human baseline (rater2 vs rater1) QWK:", Q.drop_duplicates("question").set_index("question").human_qwk.round(3).to_dict())
    print("\n== paired accuracy difference vs zero-shot (95% bootstrap CI, answers resampled within question) ==")
    print(P[P.scope == "all"].round(3).to_string(index=False))
    print("\n== by question =="); print(P[P.scope != "all"].round(3).to_string(index=False))
    print("\n== pooled over 4 models: accuracy by condition x question x gold =="); print(bygold.pivot_table(index=["question_id", "gold"], columns="cond", values="acc").round(2)[["zs", "fsB", "fsA"]].to_string())
Path(out + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

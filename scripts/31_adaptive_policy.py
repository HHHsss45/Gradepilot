"""Step 3b: can past questions tell us whether to FIX (route) or FIX+LEARN (route + Bayesian correction)? (no API calls)
Selection = uncertainty (top P(error) by the combined classifier trained on the other questions).
Adaptive policy for a new question q: simulate both usages on every PAST question q' (prior and classifier built without q'
and without q), compare pooled squared error gain, choose the better usage for q. Leakage note: none of q's labels are used.
Bootstrap over questions (1000) for: adaptive - fix, fix+bayes - fix.
Outputs: data/analysis/adaptive_v1{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/adaptive_v1")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
KS = {"asap": [5, 10, 20, 40], "mohler": [3, 5, 10], "powergrading": [5, 10, 20]}
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
ROWS, PERQ = [], []
rng = np.random.default_rng(1710)
for ds, D0 in S.groupby("dataset"):
    hi_all = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        o = "gpt" if m == "haiku" else "haiku"
        cols = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
        D = D0.dropna(subset=cols + [f"ai_{m}"]).reset_index(drop=True)
        D["l"] = D[f"ai_{m}"].astype(int); D["z"] = D.gold.astype(int); D["err"] = (D.l != D.z).astype(int)
        qs = list(D.question_id.unique()); Q = {q: D[D.question_id == q] for q in qs}
        # selection order for each question: classifier trained on all other questions
        order = {}
        for q in qs:
            tr = D[D.question_id != q]; sc = StandardScaler().fit(tr[cols]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(tr[cols]), tr.err)
            order[q] = np.argsort(-lr.predict_proba(sc.transform(Q[q][cols]))[:, 1], kind="stable")
        cnt = {}
        for q in qs:
            K = int(Q[q].score_max.iloc[0]) + 1; C = np.zeros((K, K)); np.add.at(C, (Q[q].l.values, Q[q].z.values), 1); cnt[q] = C
        def outcome(q, k, usage, excl):
            g = Q[q]; K = int(g.score_max.iloc[0]) + 1; l, z = g.l.values, g.z.values; lab = order[q][:min(k, len(g) - 1)]
            f = l.copy()
            if usage == "fix+bayes":
                base = np.ones((K, K))
                for q2 in qs:
                    if q2 not in excl and Q[q2].score_max.iloc[0] == g.score_max.iloc[0]: base += cnt[q2]
                base /= base.sum(1, keepdims=True); C = np.zeros((K, K)); np.add.at(C, (l[lab], z[lab]), 1)
                f = np.argmax(5.0 * base + C, axis=1)[l]
            f[lab] = z[lab]; return f
        for k in KS[ds]:
            res = {"fix": {}, "fix+bayes": {}, "adaptive": {}}; choice = {}
            for q in qs:
                for u in ["fix", "fix+bayes"]: res[u][q] = outcome(q, k, u, {q})
                gain = 0.0
                for q2 in qs:
                    if q2 == q: continue
                    z2 = Q[q2].z.values
                    gain += ((outcome(q2, k, "fix", {q, q2}) - z2) ** 2).sum() - ((outcome(q2, k, "fix+bayes", {q, q2}) - z2) ** 2).sum()
                choice[q] = "fix+bayes" if gain > 0 else "fix"; res["adaptive"][q] = res[choice[q]][q]
            gz = np.concatenate([Q[q].z.values for q in qs]); val = {u: qwk(np.concatenate([res[u][q] for q in qs]), gz, hi_all) for u in res}
            bs = {"adaptive-fix": [], "fix+bayes-fix": []}
            for _ in range(1000):
                qb = rng.choice(qs, len(qs)); gb = np.concatenate([Q[q].z.values for q in qb])
                v = {u: qwk(np.concatenate([res[u][q] for q in qb]), gb, hi_all) for u in res}
                bs["adaptive-fix"].append(v["adaptive"] - v["fix"]); bs["fix+bayes-fix"].append(v["fix+bayes"] - v["fix"])
            r = dict(dataset=ds, model=m, k=k, raw=qwk(D.l, D.z, hi_all), **{f"qwk_{u}": v for u, v in val.items()},
                     share_learn=np.mean([c == "fix+bayes" for c in choice.values()]))
            for kk, v in bs.items(): r[kk] = np.mean(v); r[kk + "_lo"] = np.percentile(v, 2.5); r[kk + "_hi"] = np.percentile(v, 97.5)
            ROWS.append(r)
Rd = pd.DataFrame(ROWS); Rd.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 250)
with redirect_stdout(buf):
    print("selection = uncertainty; QWK vs rater_1; share_learn = share of questions where the adaptive policy chose fix+bayes; 95% CI by question bootstrap")
    print(Rd.round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

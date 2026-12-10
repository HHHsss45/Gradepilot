"""Step 3 (B3 + B4): which k answers should the TA grade, and how should the labels be used? (no API calls)
Selection (per new question, k answers): random | uncertainty (top P(error), classifier trained on past questions) |
  committee (cheap models + Jev disagree, then P(error)) | stratified (equal per LLM score level) |
  diversity (k-means on answer embeddings, closest to each centroid) | hybrid (half uncertainty, half diversity).
Usage of the labels: fix (labelled answers take the TA score) | fix+bayes (also Dirichlet P(true|LLM score) posterior mode,
  prior = past questions; selection bias ignored, see note) | fix+knn (also propagate residuals z-l of labelled answers to
  unlabelled answers with the SAME LLM score, weighted by embedding similarity: pred = sum w r / (lambda + sum w),
  w = exp((cos-1)/h); change score if |pred| >= 0.5; h = 0.1, lambda = 1 fixed a priori) | fix+both (bayes then knn).
Evaluation: pooled QWK vs rater_1 over all answers. Random selections: 20 reps; k-means: 5 seeds.
Outputs: data/analysis/select_v1{.txt,.csv}"""
import sys, io, json, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/select_v1")
TEST = len(sys.argv) > 1
if not TEST:
    for s in [".txt", ".csv"]:
        if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_score"]], on="answer_id", how="left")
S["jev"] = S.jev_score.round().clip(0, S.score_max)
V = {}
for l in open(ROOT / "data/analysis/emb_v1/vectors.jsonl"):
    j = json.loads(l)
    if j["id"].startswith("ans:"): V[j["id"][4:]] = np.asarray(j["v"], float)
KS = {"asap": [5, 10, 20, 40], "mohler": [3, 5, 10], "powergrading": [5, 10, 20]}
DS = ["asap", "mohler"] if TEST else ["asap", "mohler", "powergrading"]
REP = {"random": 20, "stratified": 20, "diversity": 5, "hybrid": 5, "uncertainty": 1, "committee": 1}
if TEST: REP = {k: min(v, 2) for k, v in REP.items()}
rng = np.random.default_rng(1710)
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def select(name, k, P, seed):
    n = P["n"]; g = np.random.default_rng(seed)
    if name == "random": return g.choice(n, k, replace=False)
    if name == "uncertainty": return P["order_err"][:k]
    if name == "committee": return P["order_com"][:k]
    if name == "stratified":
        lv = P["l"]; levels = np.unique(lv); per = [g.permutation(np.where(lv == v)[0]) for v in levels]; out = []
        i = 0
        while len(out) < k:
            for p in per:
                if i < len(p) and len(out) < k: out.append(p[i])
            i += 1
        return np.array(out)
    if name in ("diversity", "hybrid"):
        kd = k if name == "diversity" else k - k // 2
        X = P["E"]; km = KMeans(kd, n_init=3, random_state=seed).fit(X); out = []
        for c in range(kd):
            idx = np.where(km.labels_ == c)[0]; out.append(idx[np.argmin(((X[idx] - km.cluster_centers_[c]) ** 2).sum(1))])
        out = list(dict.fromkeys(out))
        if name == "hybrid":
            for i in P["order_err"]:
                if len(out) >= k: break
                if i not in out: out.append(i)
        g2 = np.random.default_rng(seed + 99)
        while len(out) < k:
            i = g2.integers(n)
            if i not in out: out.append(i)
        return np.array(out[:k])
def use(lab, P, mode):
    l, z, K = P["l"], P["z"], P["K"]; f = l.copy()
    if "bayes" in mode or "both" in mode:
        C = np.zeros((K, K)); np.add.at(C, (l[lab], z[lab]), 1); post = P["alpha"] * P["base"] + C
        f = np.argmax(post[l], 1)
    if "knn" in mode or "both" in mode:
        X = P["E"]; r = z[lab] - l[lab]; sim = X @ X[lab].T
        for i in range(P["n"]):
            msk = l[lab] == l[i]
            if not msk.any(): continue
            w = np.exp((sim[i, msk] - 1) / 0.1); pred = (w * r[msk]).sum() / (1 + w.sum())
            if abs(pred) >= 0.5: f[i] = int(np.clip(l[i] + np.rint(pred), 0, K - 1))
    f[lab] = z[lab]; return f
ROWS = []
for ds in DS:
    D0 = S[S.dataset == ds]; hi_all = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        o = "gpt" if m == "haiku" else "haiku"
        cols = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
        D = D0.dropna(subset=cols + [f"ai_{m}", f"ai_{o}"]).reset_index(drop=True)
        D["l"] = D[f"ai_{m}"].astype(int); D["z"] = D.gold.astype(int); D["err"] = (D.l != D.z).astype(int)
        pre = {}
        for q in D.question_id.unique():
            tr, te = D[D.question_id != q], D[D.question_id == q]; K = int(te.score_max.iloc[0]) + 1
            sc = StandardScaler().fit(tr[cols]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(tr[cols]), tr.err)
            pe = lr.predict_proba(sc.transform(te[cols]))[:, 1]
            same = tr[tr.score_max == te.score_max.iloc[0]]
            base = np.full((K, K), 1.0); np.add.at(base, (same.l.values, same.z.values), 1); base /= base.sum(1, keepdims=True)
            com = (te[f"ai_{o}"].values != te.l.values).astype(int) + (te.jev.values != te.l.values).astype(int)
            E = np.vstack([V[a] for a in te.answer_id]); E /= np.linalg.norm(E, axis=1, keepdims=True)
            pre[q] = dict(n=len(te), K=K, l=te.l.values, z=te.z.values, E=E, base=base, alpha=5.0,
                          order_err=np.argsort(-pe, kind="stable"), order_com=np.lexsort((-pe, -com)))
        for k in KS[ds]:
            for sel in REP:
                for r in range(REP[sel]):
                    res = {u: [] for u in ["fix", "fix+bayes", "fix+knn", "fix+both"]}; gz = []
                    for qi, (q, P) in enumerate(pre.items()):
                        kk = min(k, P["n"] - 1); lab = select(sel, kk, P, 1000 * r + qi)
                        for u in res: res[u].append(use(lab, P, u))
                        gz.append(P["z"])
                    gz = np.concatenate(gz)
                    for u, v in res.items(): ROWS.append(dict(dataset=ds, model=m, k=k, selection=sel, usage=u, rep=r, qwk=qwk(np.concatenate(v), gz, hi_all)))
        ROWS.append(dict(dataset=ds, model=m, k=0, selection="none", usage="raw", rep=0, qwk=qwk(D.l, D.z, hi_all)))
Rd = pd.DataFrame(ROWS)
if not TEST: Rd.round(5).to_csv(OUT + ".csv", index=False)
agg = Rd.groupby(["dataset", "model", "k", "usage", "selection"]).qwk.mean().unstack("selection").reset_index()
buf = io.StringIO(); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
with redirect_stdout(buf):
    print("pooled QWK vs rater_1 (rows: k x usage; columns: selection). raw (k=0) per dataset/model:")
    print(Rd[Rd.k == 0][["dataset", "model", "qwk"]].round(3).to_string(index=False))
    print(agg.round(3).to_string(index=False))
if not TEST: Path(OUT + ".txt").write_text(buf.getvalue())
print(buf.getvalue())

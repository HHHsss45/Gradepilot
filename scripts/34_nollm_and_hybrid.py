"""Step 5a (B5): grading WITHOUT the LLM vs with it, learning from k TA labels per question (no API calls).
Per question, k random labelled answers (rater_1); predict the rest; labelled answers take the TA score.
  emb_only : multinomial logistic regression on answer embeddings (768-d, L2, C=1), trained on the k labels of this question
  llm      : cheap LLM score (fix only)
  hybrid   : logistic regression on [LLM score one-hot, embedding PCA-10 of the question's answers], trained on the k labels;
             falls back to the LLM score when the k labels contain one class only
k = ASAP 10/20/40/80, Mohler 5/10 (about 25 answers per question), Powergrading 10/20/40; 10 random reps.
Outputs: data/analysis/nollm_v1{.txt,.csv}"""
import sys, io, json, warnings, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/nollm_v1")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
V = {}
for l in open(ROOT / "data/analysis/emb_v1/vectors.jsonl"):
    j = json.loads(l)
    if j["id"].startswith("ans:"): V[j["id"][4:]] = np.asarray(j["v"], float)
KS = {"asap": [10, 20, 40, 80], "mohler": [5, 10], "powergrading": [10, 20, 40]}
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def fitpred(Xtr, ytr, Xte, fallback):
    if len(np.unique(ytr)) < 2: return fallback
    return LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ytr).predict(Xte)
rng = np.random.default_rng(1710); ROWS = []
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        D = D0.dropna(subset=[f"ai_{m}"]).reset_index(drop=True); D["l"] = D[f"ai_{m}"].astype(int); D["z"] = D.gold.astype(int)
        Q = {q: (g, np.vstack([V[a] for a in g.answer_id])) for q, g in D.groupby("question_id")}
        for k in KS[ds]:
            for r in range(10):
                out = {"emb_only": [], "llm": [], "hybrid": []}; zz = []
                for q, (g, E) in Q.items():
                    n = len(g); kk = min(k, n - 2); lab = rng.choice(n, kk, replace=False); te = np.setdiff1d(np.arange(n), lab)
                    z, l = g.z.values, g.l.values; K = int(g.score_max.iloc[0]) + 1
                    f = l.copy(); f[lab] = z[lab]; out["llm"].append(f)
                    f = np.zeros(n, int); f[lab] = z[lab]; f[te] = fitpred(E[lab], z[lab], E[te], l[te]); out["emb_only"].append(f)
                    P = PCA(min(10, n - 1)).fit_transform(E); H = np.hstack([np.eye(K)[l] * 3.0, P])
                    f = np.zeros(n, int); f[lab] = z[lab]; f[te] = fitpred(H[lab], z[lab], H[te], l[te]); out["hybrid"].append(f)
                    zz.append(z)
                zz = np.concatenate(zz)
                for meth, v in out.items(): ROWS.append(dict(dataset=ds, model=m, k=k, rep=r, method=meth, qwk=qwk(np.concatenate(v), zz, hi)))
Rd = pd.DataFrame(ROWS); Rd.round(5).to_csv(OUT + ".csv", index=False)
agg = Rd.groupby(["dataset", "model", "k", "method"]).qwk.agg(["mean", "std"]).unstack("method").round(3)
buf = io.StringIO(); pd.set_option("display.width", 220)
with redirect_stdout(buf):
    print("pooled QWK vs rater_1, k random TA labels per question (10 reps); labelled answers take the TA score"); print(agg.to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

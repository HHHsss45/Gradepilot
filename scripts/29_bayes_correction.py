"""Step 2 of the follow-up study: what is a TA label worth? (no API calls)
Setting: a NEW question q arrives, the cheap LLM has graded all its answers, and the TA can grade k answers.
All other questions (leave-question-out) are 'past' questions with full TA grades and LLM scores.
Label = rater_1 (the TA / official score). Evaluation = pooled QWK over all answers of all questions (TA-graded answers
take the TA score), averaged over R random draws; plus AUROC of P(error) on the answers the TA did NOT grade.
Methods (cheap model m; o = the other cheap model):
  raw        : LLM scores, labelled answers replaced (k random)            -> label used to FIX one answer
  route      : k answers with highest P(error) replaced; P(error) from the combined classifier trained on past questions
               (= the current GradePilot routing)                           -> label used to FIX the most suspicious answer
  bayes      : k random labels -> Dirichlet posterior of P(true | LLM score l) for question q, prior = pooled past
               questions (same scale), strength alpha by empirical Bayes; unlabelled answers get round(posterior mean)
                                                                              -> label used to LEARN q's bias
  bayes_pair : same, conditioning on (l_m, l_o) with back-off prior to the bayes posterior
  P(error)   : base = logistic on combined signals (past questions); hier = + question-specific intercept, Gaussian prior
               (variance from past questions), MAP-updated with the k labels.  Compared with self-confidence only.
Outputs: data/analysis/bayescorr_v1{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.special import gammaln, expit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/bayescorr_v1")
R = int(sys.argv[1]) if len(sys.argv) > 1 else 30; TEST = len(sys.argv) > 2
if not TEST:
    for s in [".txt", ".csv"]:
        if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
KS = {"asap": [0, 5, 10, 20, 40], "mohler": [0, 3, 5, 10], "powergrading": [0, 5, 10, 20, 40]}
rng = np.random.default_rng(1710)
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def eb_alpha_w(counts_by_q, base, K):
    Is = np.full((K, K), 0.1 / max(K - 1, 1)); np.fill_diagonal(Is, 0.9); best = (np.inf, 5.0, 0.0)
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        bm = w * Is + (1 - w) * base
        for a in [0.5, 1, 2, 5, 10, 20, 50, 200]:
            t = 0
            for C in counts_by_q:
                for l in range(K):
                    n = C[l]
                    if n.sum() == 0: continue
                    al = a * bm[l] + 1e-6
                    t -= gammaln(al.sum()) - gammaln(al.sum() + n.sum()) + (gammaln(al + n) - gammaln(al)).sum()
            if t < best[0]: best = (t, a, w)
    return best[1], best[2] * Is + (1 - best[2]) * base, best[2]
def eb_alpha(counts_by_q, base):
    """counts_by_q: list of (n_l x K) count arrays per past question; base: (n_l x K) pooled P(z|l). Max Dirichlet-multinomial marginal lik."""
    def nll(la):
        a = np.exp(la); t = 0
        for C in counts_by_q:
            for l in range(C.shape[0]):
                n = C[l]
                if n.sum() == 0: continue
                al = a * base[l] + 1e-6
                t -= gammaln(al.sum()) - gammaln(al.sum() + n.sum()) + (gammaln(al + n) - gammaln(al)).sum()
        return t
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.1), np.log(1000)), method="bounded").x))
ROWS, AUCS = [], []
for ds, D0 in S.groupby("dataset"):
    hi_all = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        o = "gpt" if m == "haiku" else "haiku"
        cols = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
        D = D0.dropna(subset=cols + [f"ai_{m}", f"ai_{o}"]).reset_index(drop=True)
        D["l"] = D[f"ai_{m}"].astype(int); D["lo"] = D[f"ai_{o}"].astype(int); D["z"] = D.gold.astype(int); D["err"] = (D.l != D.z).astype(int)
        qs = D.question_id.unique()
        # per held-out question precompute: P(error) base model, priors
        pre = {}
        for q in qs:
            tr = D[D.question_id != q]; te = D[D.question_id == q]; K = int(te.score_max.iloc[0]) + 1
            sc = StandardScaler().fit(tr[cols]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(tr[cols]), tr.err)
            base_logit = lr.decision_function(sc.transform(te[cols]))
            # question-intercept prior variance: per past question MAP offset spread (method of moments)
            offs = []
            trl = lr.decision_function(sc.transform(tr[cols]))
            for q2, g in tr.groupby("question_id"):
                f = lambda b: -(g.err.values * np.log(expit(trl[g.index.map(tr.index.get_loc)] + b) + 1e-12) + (1 - g.err.values) * np.log(1 - expit(trl[g.index.map(tr.index.get_loc)] + b) + 1e-12)).sum()
                offs.append(minimize_scalar(f, bounds=(-6, 6), method="bounded").x)
            s2 = max(np.var(offs), 0.05)
            same = tr[tr.score_max == te.score_max.iloc[0]]
            base = np.full((K, K), 1.0); np.add.at(base, (same.l.values, same.z.values), 1); base /= base.sum(1, keepdims=True)
            basep = {}
            for (a, b), g in same.groupby(["l", "lo"]):
                v = np.full(K, 0.5); np.add.at(v, g.z.values, 1); basep[(a, b)] = (v / v.sum(), len(g))
            cq = []
            for q2, g in same.groupby("question_id"):
                C = np.zeros((K, K)); np.add.at(C, (g.l.values, g.z.values), 1); cq.append(C)
            alpha = eb_alpha(cq, base) if len(cq) > 1 else 5.0
            a2, pm2, w2 = eb_alpha_w(cq, base, K) if len(cq) > 1 else (5.0, base, 0.0)
            pre[q] = dict(te=te, K=K, base_logit=base_logit, s2=s2, base=base, basep=basep, alpha=alpha, a2=a2, pm2=pm2, w2=w2,
                          conf=te[f"conf_{m}"].values, route_order=np.argsort(-base_logit, kind="stable"))
        for k in KS[ds]:
            for r in range(R if k > 0 else 1):
                fin = {meth: [] for meth in ["raw", "route", "bayes", "bayes_pair", "bayes_mode", "bayes_eb2", "bayes_eb2_mode"]}; gold_all = []
                pe = {"self_conf": [], "base": [], "hier": []}; ye = []
                for q, P in pre.items():
                    te = P["te"]; n = len(te); K = P["K"]; l, lo, z = te.l.values, te.lo.values, te.z.values
                    lab = rng.choice(n, size=min(k, n - 1), replace=False) if k > 0 else np.array([], int)
                    unl = np.setdiff1d(np.arange(n), lab)
                    f = l.copy(); f[lab] = z[lab]; fin["raw"].append(f)
                    f = l.copy(); sel = P["route_order"][:min(k, n - 1)]; f[sel] = z[sel]; fin["route"].append(f)
                    C = np.zeros((K, K)); np.add.at(C, (l[lab], z[lab]), 1)
                    post = P["alpha"] * P["base"] + C; post /= post.sum(1, keepdims=True)
                    f = np.rint(post[l] @ np.arange(K)).astype(int); f[lab] = z[lab]; fin["bayes"].append(f)
                    f = np.argmax(post[l], 1); f[lab] = z[lab]; fin["bayes_mode"].append(f)
                    post2 = P["a2"] * P["pm2"] + C; post2 /= post2.sum(1, keepdims=True)
                    f = np.rint(post2[l] @ np.arange(K)).astype(int); f[lab] = z[lab]; fin["bayes_eb2"].append(f)
                    f = np.argmax(post2[l], 1); f[lab] = z[lab]; fin["bayes_eb2_mode"].append(f)
                    f2 = np.rint(post[l] @ np.arange(K)).astype(int); f2[lab] = z[lab]
                    for i in unl:
                        key = (l[i], lo[i]); pp, npool = P["basep"].get(key, (post[l[i]], 0))
                        prior_mean = 0.5 * pp + 0.5 * post[l[i]]
                        cnt = np.zeros(K); mm = (l[lab] == l[i]) & (lo[lab] == lo[i]); np.add.at(cnt, z[lab][mm], 1)
                        v = P["alpha"] * prior_mean + cnt; f2[i] = int(np.rint((v / v.sum()) @ np.arange(K)))
                    fin["bayes_pair"].append(f2); gold_all.append(z)
                    # P(error) on unlabelled answers
                    bl = P["base_logit"]; e = (l != z).astype(int)
                    if k > 0:
                        g = lambda b: -(e[lab] * np.log(expit(bl[lab] + b) + 1e-12) + (1 - e[lab]) * np.log(1 - expit(bl[lab] + b) + 1e-12)).sum() + b * b / (2 * P["s2"])
                        b = minimize_scalar(g, bounds=(-6, 6), method="bounded").x
                    else: b = 0.0
                    pe["self_conf"].append(-P["conf"][unl]); pe["base"].append(bl[unl]); pe["hier"].append(bl[unl] + b); ye.append(e[unl])
                gz = np.concatenate(gold_all); hi = hi_all
                row = dict(dataset=ds, model=m, k=k, rep=r, eb_w=np.mean([P["w2"] for P in pre.values()]), eb_a=np.mean([P["a2"] for P in pre.values()]))
                for meth, v in fin.items(): row[f"qwk_{meth}"] = qwk(np.concatenate(v), gz, hi)
                yy = np.concatenate(ye)
                for kk, v in pe.items(): row[f"auc_{kk}"] = roc_auc_score(yy, np.concatenate(v))
                ROWS.append(row)
Rd = pd.DataFrame(ROWS)
agg = Rd.groupby(["dataset", "model", "k"]).agg(**{c: (c, "mean") for c in Rd.columns if c.startswith(("qwk_", "auc_"))},
        **{c + "_sd": (c, "std") for c in ["qwk_raw", "qwk_bayes", "qwk_route"]}).reset_index()
if not TEST: Rd.round(5).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 250)
with redirect_stdout(buf):
    print(f"R = {R} random draws per k (k = TA labels per NEW question); pooled QWK vs rater_1; AUROC of P(error) on unlabelled answers")
    print(agg.round(3).to_string(index=False))
if not TEST: Path(OUT + ".txt").write_text(buf.getvalue())
print(buf.getvalue())

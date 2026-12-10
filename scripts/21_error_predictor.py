"""Analysis 3: error predictor + TA review curves (no API calls).
For each dataset and first-stage model m in {haiku, gpt}:
  label  err_m (AI score != gold)
  A) confidence only: logistic regression on conf_m
  B) combined: conf_m, conf_other, dis_hg, pos_extreme_m, s_m, len_pct, tfidf_pct, emb_pct (standardised)
  cross-validation grouped by question (unseen questions): ASAP and Powergrading leave-one-question-out (10 folds),
  Mohler 10 grouped folds over 62 questions. Out-of-fold probabilities only.
  Metrics: AUROC, Brier, ECE (10 equal-width bins); paired bootstrap over questions for AUROC(B) - AUROC(A).
Review curve: TA reviews the k% answers with the highest predicted error probability (ties broken at random).
  Reviewed answers take rater_2's score (main; a second human) or the gold score (upper bound). Final QWK vs gold, pooled.
  Random selection = mean of 50 random orders. Human baseline = QWK(rater_2, gold).
  Report min k to reach (a) human baseline - 0.10 and QWK >= 0.70, (b) the human baseline.
Transfer: combined model trained on all ASAP answers, applied unchanged to Mohler and Powergrading (AUROC).
Outputs: data/analysis/predictor_v1{.txt,_metrics.csv,_curves.csv,_mink.csv,_coef.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/predictor_v1")
for s in [".txt", "_metrics.csv", "_curves.csv", "_mink.csv", "_coef.csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
rng = np.random.default_rng(1710)
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
def feats(m):
    o = "gpt" if m == "haiku" else "haiku"
    return {"A_conf": [f"conf_{m}"], "B_combined": [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]}
def model(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
metrics, curves, mink, coefs, oof_all = [], [], [], [], {}
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max()); human = qwk(D0.rater_2, D0.gold, hi)
    for m in ["haiku", "gpt"]:
        F = feats(m); allc = sorted({c for v in F.values() for c in v})
        D = D0.dropna(subset=allc + [f"ai_{m}", f"err_{m}"]).reset_index(drop=True); y = D[f"err_{m}"].values.astype(int)
        g = D.question_id.values; nf = min(10, len(np.unique(g))); oof = {}
        for name, cols in F.items():
            p = np.zeros(len(D))
            for tr, te in GroupKFold(nf).split(D, y, g):
                mdl = model().fit(D.loc[tr, cols], y[tr]); p[te] = mdl.predict_proba(D.loc[te, cols])[:, 1]
            oof[name] = p
            metrics.append(dict(dataset=ds, model=m, predictor=name, n=len(D), err_rate=y.mean(), auroc=roc_auc_score(y, p), brier=brier_score_loss(y, p), ece=ece(p, y)))
            full = model().fit(D[cols], y); coefs += [dict(dataset=ds, model=m, predictor=name, feature=c, coef=v) for c, v in zip(cols, full[-1].coef_[0])]
        # paired bootstrap over questions: AUROC(B) - AUROC(A)
        qs = np.unique(g); diffs = []
        for _ in range(1000):
            idx = np.concatenate([np.where(g == q)[0] for q in rng.choice(qs, len(qs))])
            if len(np.unique(y[idx])) < 2: continue
            diffs.append(roc_auc_score(y[idx], oof["B_combined"][idx]) - roc_auc_score(y[idx], oof["A_conf"][idx]))
        metrics.append(dict(dataset=ds, model=m, predictor="B-A diff", n=len(D), auroc=np.mean(diffs), auroc_lo=np.percentile(diffs, 2.5), auroc_hi=np.percentile(diffs, 97.5)))
        oof_all[(ds, m)] = (D, oof)
        # review curves
        ai, gold, r2 = D[f"ai_{m}"].values.astype(int), D.gold.values.astype(int), D.rater_2.values.astype(int)
        order = {"random": None, "A_conf": oof["A_conf"], "B_combined": oof["B_combined"]}
        ks = np.arange(0, 101, 5)
        for sel, score in order.items():
            for repl, rv in [("rater2", r2), ("gold", gold)]:
                vals = []
                for k in ks:
                    n = int(round(len(D) * k / 100)); reps = 50 if sel == "random" else 1; qv = []
                    for _ in range(reps):
                        rk = rng.permutation(len(D)) if sel == "random" else np.lexsort((rng.random(len(D)), -score))
                        fin = ai.copy(); fin[rk[:n]] = rv[rk[:n]]; qv.append(qwk(fin, gold, hi))
                    vals.append(np.mean(qv)); curves.append(dict(dataset=ds, model=m, selection=sel, replace_with=repl, k=k, qwk=np.mean(qv), human_qwk=human))
                vals = np.array(vals)
                tA = max(human - 0.10, 0.70); mink.append(dict(dataset=ds, model=m, selection=sel, replace_with=repl, human_qwk=human, ai_only_qwk=vals[0],
                    k_to_human_minus_0_10=next((int(k) for k, v in zip(ks, vals) if v >= tA), None), k_to_human=next((int(k) for k, v in zip(ks, vals) if v >= human - 1e-9), None)))
# transfer: train on ASAP, apply to Mohler/Powergrading
for m in ["haiku", "gpt"]:
    cols = feats(m)["B_combined"]; Da, _ = oof_all[("asap", m)]; mdl = model().fit(Da[cols], Da[f"err_{m}"].astype(int))
    for ds in ["mohler", "powergrading"]:
        D, oof = oof_all[(ds, m)]; y = D[f"err_{m}"].astype(int).values; p = mdl.predict_proba(D[cols])[:, 1]
        metrics.append(dict(dataset=ds, model=m, predictor="B_trained_on_ASAP", n=len(D), err_rate=y.mean(), auroc=roc_auc_score(y, p), brier=brier_score_loss(y, p), ece=ece(p, y)))
M, C, K, CO = map(pd.DataFrame, [metrics, curves, mink, coefs])
M.round(4).to_csv(OUT + "_metrics.csv", index=False); C.round(4).to_csv(OUT + "_curves.csv", index=False); K.round(4).to_csv(OUT + "_mink.csv", index=False); CO.round(4).to_csv(OUT + "_coef.csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 220)
with redirect_stdout(buf):
    print("== error prediction on unseen questions (out-of-fold) =="); print(M.round(3).to_string(index=False))
    print("\n== min review share k (%) to reach target; TA review = rater 2 (main) / gold (upper bound) =="); print(K.round(3).to_string(index=False))
    print("\n== review curve (QWK), replace with rater 2, selected k =="); x = C[(C.replace_with == "rater2") & C.k.isin([0, 10, 20, 30, 50, 100])]
    print(x.pivot_table(index=["dataset", "model", "selection"], columns="k", values="qwk").round(3).to_string())
    print("\n== combined model coefficients (standardised, all data) =="); print(CO[CO.predictor == "B_combined"].pivot_table(index="feature", columns=["dataset", "model"], values="coef").round(2).to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

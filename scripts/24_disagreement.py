"""Analysis 3b: predicting HUMAN rater disagreement and its incremental value (no new API calls).
Label hdis = rater_1 (gold) != rater_2. Features = the same test-time signals as the combined error predictor.
(1) Disagreement predictor: question-grouped CV (as analysis 3) -> AUROC, ECE.
(2) Incremental value for AI-error prediction: nested CV. In each outer fold the disagreement model is fitted on the
    training questions only (inner grouped CV gives its training-fold predictions), and its predicted probability is
    added as one more feature to the combined error predictor. Paired bootstrap over questions: AUROC(B+hdis) - AUROC(B).
(3) Routing view: of the TA review queue (top k% by error probability, k = 10/20/30), what share are answers on which the
    two humans disagree? (= cases a single TA review may not settle). Also AI error rate by predicted-contentious tercile.
Outputs: data/analysis/disagreement_v1{.txt,_metrics.csv,_queue.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/disagreement_v1")
for s in [".txt", "_metrics.csv", "_queue.csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig"); S["hdis"] = (S.gold != S.rater_2).astype(int)
rng = np.random.default_rng(1710)
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
def oof(D, cols, y, g, nf):
    p = np.zeros(len(D))
    for tr, te in GroupKFold(nf).split(D, y, g): p[te] = mk().fit(D.iloc[tr][cols], y[tr]).predict_proba(D.iloc[te][cols])[:, 1]
    return p
M, Qd = [], []
for ds, D0 in S.groupby("dataset"):
    for m in ["haiku", "gpt"]:
        o = "gpt" if m == "haiku" else "haiku"
        cols = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
        D = D0.dropna(subset=cols + [f"err_{m}"]).reset_index(drop=True); g = D.question_id.values; nf = min(10, len(np.unique(g)))
        yd, ye = D.hdis.values, D[f"err_{m}"].astype(int).values
        pd_oof = oof(D, cols, yd, g, nf)
        pB, pBH = np.zeros(len(D)), np.zeros(len(D))
        for tr, te in GroupKFold(nf).split(D, ye, g):
            Dtr, Dte = D.iloc[tr].reset_index(drop=True), D.iloc[te].reset_index(drop=True)
            inner = oof(Dtr, cols, yd[tr], g[tr], min(nf - 1, len(np.unique(g[tr]))))          # disagreement prob for training rows
            hmod = mk().fit(Dtr[cols], yd[tr]); hte = hmod.predict_proba(Dte[cols])[:, 1]
            pB[te] = mk().fit(Dtr[cols], ye[tr]).predict_proba(Dte[cols])[:, 1]
            Xtr = Dtr[cols].assign(p_hdis=inner); Xte = Dte[cols].assign(p_hdis=hte)
            pBH[te] = mk().fit(Xtr, ye[tr]).predict_proba(Xte)[:, 1]
        qs = np.unique(g); diffs = []
        for _ in range(1000):
            idx = np.concatenate([np.where(g == q)[0] for q in rng.choice(qs, len(qs))])
            if len(np.unique(ye[idx])) < 2: continue
            diffs.append(roc_auc_score(ye[idx], pBH[idx]) - roc_auc_score(ye[idx], pB[idx]))
        M.append(dict(dataset=ds, model=m, n=len(D), human_disagree_rate=yd.mean(), auroc_predict_disagree=roc_auc_score(yd, pd_oof), ece_disagree=ece(pd_oof, yd),
                      ai_err_rate_if_humans_disagree=ye[yd == 1].mean(), ai_err_rate_if_humans_agree=ye[yd == 0].mean(),
                      auroc_err_B=roc_auc_score(ye, pB), auroc_err_B_plus_hdis=roc_auc_score(ye, pBH), diff=np.mean(diffs), diff_lo=np.percentile(diffs, 2.5), diff_hi=np.percentile(diffs, 97.5)))
        order = np.lexsort((rng.random(len(D)), -pB))
        for k in [10, 20, 30]:
            sel = order[: int(round(len(D) * k / 100))]
            Qd.append(dict(dataset=ds, model=m, k=k, queue_n=len(sel), ai_error_in_queue=ye[sel].mean(), humans_disagree_in_queue=yd[sel].mean(),
                           ai_error_and_humans_disagree=(ye[sel] & yd[sel]).mean(), base_humans_disagree=yd.mean()))
        terc = pd.qcut(pd_oof, 3, labels=["low", "mid", "high"], duplicates="drop")
        for t in ["low", "mid", "high"]:
            mm = np.asarray(terc == t)
            if mm.any(): Qd.append(dict(dataset=ds, model=m, k=f"pred_contentious_{t}", queue_n=int(mm.sum()), ai_error_in_queue=ye[mm].mean(), humans_disagree_in_queue=yd[mm].mean()))
Md, Qq = pd.DataFrame(M), pd.DataFrame(Qd)
Md.round(4).to_csv(OUT + "_metrics.csv", index=False); Qq.round(4).to_csv(OUT + "_queue.csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 240)
with redirect_stdout(buf):
    print("== (1) predicting human disagreement and (2) incremental value for AI-error prediction =="); print(Md.round(3).to_string(index=False))
    print("\n== (3) TA review queue composition / AI error by predicted-contentious tercile =="); print(Qq.round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

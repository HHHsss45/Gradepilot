"""[v2: copy of 26_robustness.py with signals_v3 + opus_combined_v1 (opus ASAP 999 / Mohler 1,535 / PG 1,000); logic unchanged]
Robustness check of analyses 3 and 4 (+ Jev), no API calls.
Subsets (applied to evaluation only): full | excl_flag (drop answers flagged with a human grading issue, RE/RJ) |
excl_large (drop answers whose two raters differ by a large margin) | agree_only (gold == rater_2).
Main design: error probabilities are out-of-fold (question-grouped CV) on the FULL data, as in deployment (flags and rater_2 are
unknown at test time); they are then evaluated on each subset. Sensitivity design ('refit'): predictor refitted inside the subset.
Reported per dataset x cheap model x subset:
  QWK of human / cheap / opus;  AUROC conf_only, B, B+J; bootstrap CIs for B - conf_only and B+J - B;
  min human share (cheap -> human, 5% steps) for random / conf_only / B / B+J;
  min opus share with 0% human (opus subset, 10% steps) for B / B+J.
Target: QWK >= max(0.70, human - 0.10) of that subset; for agree_only human = 1 by construction, so the target of the full
data is used and human review is not simulated (it would copy gold).
Outputs: data/analysis/robust_v2{.txt,.csv}"""
import sys, io, json, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/robust_v2")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); J = J[J.ok]
def ent(js):
    p = np.array([v for v in json.loads(js).values() if v > 0], float); p = p / p.sum(); return float(-(p * np.log(p)).sum())
J["jev_entropy"] = J.jev_probs.map(ent); J["jev_maxp"] = J.jev_probs.map(lambda js: max(json.loads(js).values()))
S = S.merge(J[["answer_id", "jev_score", "jev_conf", "jev_entropy", "jev_maxp", "jev_haiku_ok", "jev_gpt_ok"]], on="answer_id", how="left")
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
def oof(D, cols, y, g):
    p = np.zeros(len(D))
    for tr, te in GroupKFold(min(10, len(np.unique(g)))).split(D, y, g): p[te] = mk().fit(D.iloc[tr][cols], y[tr]).predict_proba(D.iloc[te][cols])[:, 1]
    return p
SUBS = {"full": lambda D: np.ones(len(D), bool), "excl_flag": lambda D: D.qc_human_issue.isna().values,
        "excl_large": lambda D: ~D.qc_large_disagree.astype(bool).values, "agree_only": lambda D: (D.gold == D.rater_2).values}
rng = np.random.default_rng(1710); R = []
def min_share(order, base, repl, gold, hi, target, steps):
    for k in steps:
        fin = base.copy(); sel = order[: int(round(len(base) * k / 100))]; fin[sel] = repl[sel]
        if qwk(fin, gold, hi) >= target: return k
    return None
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        o = "gpt" if m == "haiku" else "haiku"
        B = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
        D = D0.dropna(subset=B + [f"ai_{m}", f"err_{m}", "jev_score"]).reset_index(drop=True)
        D[f"jev_gap_{m}"] = (D.jev_score - D[f"ai_{m}"]).abs() / D.score_max
        Jc = [f"jev_{m}_ok", "jev_conf", "jev_entropy", "jev_maxp", f"jev_gap_{m}"]
        sets = {"conf_only": [f"conf_{m}"], "B": B, "B+J": B + Jc}
        y = D[f"err_{m}"].astype(int).values; g = D.question_id.values
        Pfull = {k: oof(D, c, y, g) for k, c in sets.items()}
        full_target = max(0.70, qwk(D.rater_2.astype(int), D.gold.astype(int), hi) - 0.10)
        for sub, f in SUBS.items():
            mask = f(D); E = D[mask].reset_index(drop=True); ye, ge = y[mask], g[mask]
            for design in ["fixed", "refit"]:
                if design == "refit" and sub == "full": continue
                P = {k: v[mask] for k, v in Pfull.items()} if design == "fixed" else {k: oof(E, c, ye, ge) for k, c in sets.items()}
                gold, r2, ch = E.gold.astype(int).values, E.rater_2.astype(int).values, E[f"ai_{m}"].astype(int).values
                human = qwk(r2, gold, hi); target = full_target if sub == "agree_only" else max(0.70, human - 0.10)
                r = dict(dataset=ds, model=m, subset=sub, design=design, n=len(E), err_rate=ye.mean(), human_qwk=human, cheap_qwk=qwk(ch, gold, hi), target=target)
                for k, v in P.items(): r[f"auc_{k}"] = roc_auc_score(ye, v)
                qs = np.unique(ge); d1, d2 = [], []
                for _ in range(300):
                    idx = np.concatenate([np.where(ge == q)[0] for q in rng.choice(qs, len(qs))])
                    if len(np.unique(ye[idx])) < 2: continue
                    a = {k: roc_auc_score(ye[idx], v[idx]) for k, v in P.items()}; d1.append(a["B"] - a["conf_only"]); d2.append(a["B+J"] - a["B"])
                for lab, d in [("B-conf", d1), ("BJ-B", d2)]: r[lab] = np.mean(d); r[lab + "_lo"] = np.percentile(d, 2.5); r[lab + "_hi"] = np.percentile(d, 97.5)
                if sub != "agree_only":
                    for lab in ["random", "conf_only", "B", "B+J"]:
                        order = rng.permutation(len(E)) if lab == "random" else np.lexsort((rng.random(len(E)), -P[lab]))
                        r[f"human_pct_{lab}"] = min_share(order, ch, r2, gold, hi, target, range(0, 101, 5))
                X = E.assign(pB=P["B"], pBJ=P["B+J"]).dropna(subset=["ai_opus"]).reset_index(drop=True)
                r["n_opus"] = len(X)
                if len(X):
                    xg, xc, xo = X.gold.astype(int).values, X[f"ai_{m}"].astype(int).values, X.ai_opus.astype(int).values
                    r["opus_qwk"] = qwk(xo, xg, hi); r["cheap_qwk_opus_subset"] = qwk(xc, xg, hi)
                    tX = full_target if sub == "agree_only" else max(0.70, qwk(X.rater_2.astype(int), xg, hi) - 0.10); r["target_opus_subset"] = tX
                    for lab, pc in [("B", "pB"), ("B+J", "pBJ")]:
                        r[f"opus_pct_{lab}"] = min_share(np.lexsort((rng.random(len(X)), -X[pc].values)), xc, xo, xg, hi, tX, range(0, 101, 10))
                R.append(r)
Rd = pd.DataFrame(R); Rd.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 280); pd.set_option("display.max_columns", 50)
with redirect_stdout(buf):
    c1 = ["dataset", "model", "subset", "design", "n", "err_rate", "human_qwk", "cheap_qwk", "auc_conf_only", "auc_B", "auc_B+J", "B-conf", "B-conf_lo", "B-conf_hi", "BJ-B", "BJ-B_lo", "BJ-B_hi"]
    print("== AUROC (fixed = predictor from full data, evaluated on subset; refit = CV inside subset) =="); print(Rd[c1].round(3).to_string(index=False))
    c2 = ["dataset", "model", "subset", "design", "target", "human_pct_random", "human_pct_conf_only", "human_pct_B", "human_pct_B+J", "n_opus", "opus_qwk", "cheap_qwk_opus_subset", "target_opus_subset", "opus_pct_B", "opus_pct_B+J"]
    print("\n== review / cascade shares to reach target =="); print(Rd[c2].round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

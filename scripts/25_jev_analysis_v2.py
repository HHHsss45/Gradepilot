"""[v2: copy of 25_jev_analysis.py with signals_v3 + opus_combined_v1 (opus ASAP 999 / Mohler 1,535 / PG 1,000); logic unchanged]
Jev signals added to analyses 3 and 4 (no new API calls; uses data/llm_runs/main_jev14_v1/parsed.csv).
Jev features for cheap model m: jev_ok_m (P[m's score correct]), jev_conf, jev_entropy, jev_maxp, jev_gap_m = |jev_score - ai_m| / score_max.
(A) Jev as a grader: QWK(round(jev_score), gold) vs human (rater_2) and cheap models, per dataset.
(B) Error prediction, question-grouped CV (as analysis 3): conf-only, B = combined, J = Jev-only, B+J. Paired bootstrap over questions.
(C) Min human review share to reach target (QWK >= max(0.70, human-0.10)), cheap -> human route, ranking by B vs B+J (all answers).
(D) Opus subset: cascade as analysis 4 with B vs B+J ranking; plus a cheap -> Jev route (top x% replaced by Jev's score), human 0%.
Outputs: data/analysis/jev_v2{.txt,_grader.csv,_auroc.csv,_review.csv,_cascade.csv}"""
import sys, io, json, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/jev_v2")
SUF = [".txt", "_grader.csv", "_auroc.csv", "_review.csv", "_cascade.csv"]
for s in SUF:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); J = J[J.ok]
def ent(js):
    p = np.array([v for v in json.loads(js).values() if v > 0], float); p = p / p.sum(); return float(-(p * np.log(p)).sum())
J["jev_entropy"] = J.jev_probs.map(ent); J["jev_maxp"] = J.jev_probs.map(lambda js: max(json.loads(js).values()))
S = S.merge(J[["answer_id", "jev_score", "jev_conf", "jev_entropy", "jev_maxp", "jev_haiku_ok", "jev_gpt_ok"]], on="answer_id", how="left")
S["jev_int"] = S.jev_score.round().clip(0, S.score_max)
cost = {}
for k, t in {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna", "opus": "opus_combined_v1"}.items():
    cost[k] = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv").set_index("answer_id").cost_usd
S["cost_cheap"] = S.answer_id.map(cost["haiku"]).fillna(0) + S.answer_id.map(cost["gpt"]).fillna(0); S["cost_opus"] = S.answer_id.map(cost["opus"])
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
def oof(D, cols, y, g):
    p = np.zeros(len(D))
    for tr, te in GroupKFold(min(10, len(np.unique(g)))).split(D, y, g): p[te] = mk().fit(D.iloc[tr][cols], y[tr]).predict_proba(D.iloc[te][cols])[:, 1]
    return p
rng = np.random.default_rng(1710); GR, AU, RV, CA = [], [], [], []
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max()); Dg = D0.dropna(subset=["jev_int"])
    GR.append(dict(dataset=ds, n=len(Dg), human=qwk(Dg.rater_2, Dg.gold, hi), haiku=qwk(Dg.ai_haiku.dropna().astype(int), Dg.loc[Dg.ai_haiku.notna(), "gold"], hi),
                   gpt=qwk(Dg.ai_gpt.dropna().astype(int), Dg.loc[Dg.ai_gpt.notna(), "gold"], hi), jev=qwk(Dg.jev_int, Dg.gold, hi),
                   jev_exact=(Dg.jev_int == Dg.gold).mean(), jev_smd=(Dg.jev_score.mean() - Dg.gold.mean()) / Dg.gold.std()))
    for m in ["haiku", "gpt"]:
        o = "gpt" if m == "haiku" else "haiku"
        B = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
        D = D0.dropna(subset=B + [f"ai_{m}", f"err_{m}", "jev_score"]).reset_index(drop=True)
        D[f"jev_gap_{m}"] = (D.jev_score - D[f"ai_{m}"]).abs() / D.score_max
        Jc = [f"jev_{m}_ok", "jev_conf", "jev_entropy", "jev_maxp", f"jev_gap_{m}"]
        y = D[f"err_{m}"].astype(int).values; g = D.question_id.values
        P = {"conf_only": oof(D, [f"conf_{m}"], y, g), "B": oof(D, B, y, g), "J": oof(D, Jc, y, g), "B+J": oof(D, B + Jc, y, g)}
        qs = np.unique(g); bs = {"B+J - B": [], "J - conf_only": []}
        for _ in range(500):
            idx = np.concatenate([np.where(g == q)[0] for q in rng.choice(qs, len(qs))])
            if len(np.unique(y[idx])) < 2: continue
            a = {k: roc_auc_score(y[idx], v[idx]) for k, v in P.items()}; bs["B+J - B"].append(a["B+J"] - a["B"]); bs["J - conf_only"].append(a["J"] - a["conf_only"])
        r = dict(dataset=ds, model=m, n=len(D), err_rate=y.mean(), **{f"auc_{k}": roc_auc_score(y, v) for k, v in P.items()}, auc_jev_ok_alone=roc_auc_score(y, 1 - D[f"jev_{m}_ok"]))
        for k, v in bs.items(): r[f"{k}"] = np.mean(v); r[f"{k}_lo"] = np.percentile(v, 2.5); r[f"{k}_hi"] = np.percentile(v, 97.5)
        AU.append(r)
        cheap, r2, gold = D[f"ai_{m}"].astype(int).values, D.rater_2.astype(int).values, D.gold.astype(int).values
        human = qwk(r2, gold, hi); target = max(0.70, human - 0.10)
        for lab in ["random", "conf_only", "B", "B+J"]:
            order = rng.permutation(len(D)) if lab == "random" else np.lexsort((rng.random(len(D)), -P[lab]))
            need = None
            for k in range(0, 101, 5):
                fin = cheap.copy(); sel = order[: int(round(len(D) * k / 100))]; fin[sel] = r2[sel]
                if qwk(fin, gold, hi) >= target: need = k; break
            RV.append(dict(dataset=ds, model=m, n=len(D), human=human, target=target, ranking=lab, min_human_pct=need))
        D["pB"], D["pBJ"] = P["B"], P["B+J"]
        X = D.dropna(subset=["ai_opus", "conf_opus"]).reset_index(drop=True); n = len(X)
        ch, op, jv, r2, gold = (X[c].values.astype(int) for c in [f"ai_{m}", "ai_opus", "jev_int", "rater_2", "gold"])
        human = qwk(r2, gold, hi); target = max(0.70, human - 0.10); u = (100 - X.conf_opus.values) / 100 + (op != ch)
        for lab, pc in [("B", "pB"), ("B+J", "pBJ")]:
            oe = np.lexsort((rng.random(n), -X[pc].values)); best = None
            for xs in range(0, 101, 10):
                nx = int(round(n * xs / 100)); esc, rest = oe[:nx], oe[nx:]; ho = np.concatenate([esc[np.lexsort((rng.random(nx), -u[esc]))], rest])
                for ys in range(0, 101, 5):
                    fin = ch.copy(); fin[esc] = op[esc]; fin[ho[: int(round(n * ys / 100))]] = r2[ho[: int(round(n * ys / 100))]]
                    q = qwk(fin, gold, hi); c = 100 * (X.cost_cheap.sum() + X.cost_opus.values[esc].sum()) / n
                    if q >= target and (best is None or (ys, c) < (best["min_human_pct"], best["api_cost_per_100"])):
                        best = dict(min_human_pct=ys, opus_pct=xs, qwk=q, api_cost_per_100=c)
            CA.append(dict(dataset=ds, model=m, n=n, human=human, target=target, route=f"cheap -> opus -> human, ranked by {lab}", **(best or {})))
            for xs in [0, 20, 40, 60, 80, 100]:
                esc = oe[: int(round(n * xs / 100))]; fin = ch.copy(); fin[esc] = jv[esc]
                CA.append(dict(dataset=ds, model=m, n=n, human=human, target=target, route=f"cheap -> Jev {xs}% (ranked by {lab}), human 0", qwk=qwk(fin, gold, hi), min_human_pct=0, opus_pct=0))
Gd, Ad, Rd, Cd = map(pd.DataFrame, [GR, AU, RV, CA])
for d, s in zip([Gd, Ad, Rd, Cd], SUF[1:]): d.round(4).to_csv(OUT + s, index=False)
buf = io.StringIO(); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
with redirect_stdout(buf):
    print("== (A) Jev as a grader (QWK vs gold) =="); print(Gd.round(3).to_string(index=False))
    print("\n== (B) error-prediction AUROC (leave-question-out) =="); print(Ad.round(3).to_string(index=False))
    print("\n== (C) min human review share to reach target, cheap -> human =="); print(Rd.pivot_table(index=["dataset", "model"], columns="ranking", values="min_human_pct").to_string())
    print("\n== (D) opus subset cascades =="); print(Cd.round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

"""[v2: copy of 22_cascade.py with signals_v3 + opus_combined_v1 (opus ASAP 999 / Mohler 1,535 / PG 1,000); logic unchanged]
Analysis 4: three-stage cascade on the opus subset (no API calls; Jev not included).
Stage 1: cheap model m (haiku or gpt) grades; error probability = out-of-fold combined predictor (same features and
         question-grouped CV as analysis 3, fitted on all 4,535 answers).
Stage 2: the x% answers with the highest error probability go to opus (opus score replaces the cheap score).
Stage 3: y% of all answers go to a human (rater_2's score). Priority: escalated answers ranked by opus uncertainty
         u = (100 - opus confidence)/100 + 1[opus score != cheap score]; if y > x, the rest come from non-escalated answers
         in error-probability order.
Baselines on the same answers: cheap only, opus only, cheap -> human only (x = 0).
Cost per answer: actual API cost from the runs (both cheap models are always paid because the predictor uses both).
Target: QWK >= max(0.70, human - 0.10), human = QWK(rater_2, gold) on the same answers.
Outputs: data/analysis/cascade_v2{.txt,_grid.csv,_best.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/cascade_v2")
for s in [".txt", "_grid.csv", "_best.csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
cost = {}
for k, t in {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna", "opus": "opus_combined_v1"}.items():
    g = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv"); cost[k] = g.set_index("answer_id").cost_usd
S["cost_cheap"] = S.answer_id.map(cost["haiku"]).fillna(0) + S.answer_id.map(cost["gpt"]).fillna(0)
S["cost_opus"] = S.answer_id.map(cost["opus"])
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
rng = np.random.default_rng(1710); grid, best = [], []
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        o = "gpt" if m == "haiku" else "haiku"
        cols = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
        D = D0.dropna(subset=cols + [f"ai_{m}", f"err_{m}"]).reset_index(drop=True); y = D[f"err_{m}"].astype(int).values; g = D.question_id.values
        p = np.zeros(len(D))
        for tr, te in GroupKFold(min(10, len(np.unique(g)))).split(D, y, g):
            p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(D.loc[tr, cols], y[tr]).predict_proba(D.loc[te, cols])[:, 1]
        D["p_err"] = p
        X = D.dropna(subset=["ai_opus", "conf_opus"]).reset_index(drop=True); n = len(X)
        cheap, opus, r2, gold = (X[c].values.astype(int) for c in [f"ai_{m}", "ai_opus", "rater_2", "gold"])
        human = qwk(r2, gold, hi); target = max(0.70, human - 0.10)
        u = (100 - X.conf_opus.values) / 100 + (opus != cheap)
        order_esc = np.lexsort((rng.random(n), -X.p_err.values))
        for xs in range(0, 101, 10):
            nx = int(round(n * xs / 100)); esc = order_esc[:nx]; rest = order_esc[nx:]
            hum_order = np.concatenate([esc[np.lexsort((rng.random(nx), -u[esc]))], rest])
            for ys in range(0, 101, 5):
                ny = int(round(n * ys / 100)); fin = cheap.copy(); fin[esc] = opus[esc]; fin[hum_order[:ny]] = r2[hum_order[:ny]]
                c = X.cost_cheap.sum() + X.cost_opus.values[esc].sum()
                grid.append(dict(dataset=ds, cheap=m, n=n, opus_pct=xs, human_pct=ys, qwk=qwk(fin, gold, hi), human_qwk=human, target=target,
                                 api_cost_per_100=100 * c / n, reached=qwk(fin, gold, hi) >= target))
        G = pd.DataFrame([r for r in grid if r["dataset"] == ds and r["cheap"] == m])
        opus_only = qwk(opus, gold, hi); cheap_only = qwk(cheap, gold, hi)
        def mins(Gs):
            r = Gs[Gs.reached].sort_values(["human_pct", "api_cost_per_100"]).head(1); return r.iloc[0].to_dict() if len(r) else None
        for label, Gs in [("cheap -> human (no opus)", G[G.opus_pct == 0]), ("cheap -> opus -> human (best)", G), ("opus for all, then human", G[G.opus_pct == 100])]:
            r = mins(Gs)
            best.append(dict(dataset=ds, cheap=m, n=n, human_qwk=human, target=target, cheap_only=cheap_only, opus_only=opus_only, strategy=label,
                             min_human_pct=None if r is None else r["human_pct"], opus_pct=None if r is None else r["opus_pct"],
                             qwk=None if r is None else r["qwk"], api_cost_per_100=None if r is None else r["api_cost_per_100"]))
Gd, Bd = pd.DataFrame(grid), pd.DataFrame(best)
Gd.round(4).to_csv(OUT + "_grid.csv", index=False); Bd.round(4).to_csv(OUT + "_best.csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 230)
with redirect_stdout(buf):
    print("== minimum human review share to reach target (QWK >= max(0.70, human - 0.10)) =="); print(Bd.round(3).to_string(index=False))
    print("\n== QWK grid, human_pct = 0 (rows: opus share) =="); print(Gd[Gd.human_pct == 0].pivot_table(index="opus_pct", columns=["dataset", "cheap"], values="qwk").round(3).to_string())
    print("\n== API cost per 100 answers (USD) by opus share =="); print(Gd[Gd.human_pct == 0].pivot_table(index="opus_pct", columns=["dataset", "cheap"], values="api_cost_per_100").round(3).to_string())
    print("\n== ASAP: QWK by opus share (rows) x human share (cols), cheap = gpt =="); a = Gd[(Gd.dataset == "asap") & (Gd.cheap == "gpt") & Gd.human_pct.isin([0, 10, 20, 30, 50])]
    print(a.pivot_table(index="opus_pct", columns="human_pct", values="qwk").round(3).to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

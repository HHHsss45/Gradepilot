"""Analysis 1: AI vs human gold, next to the human-human baseline (rater_2 vs rater_1 = gold).
Metrics per (dataset, question) and pooled per dataset: exact agreement, QWK (binary data: equals Cohen's kappa), SMD.
Success criteria (Williamson, Xi & Breyer 2012 — to be verified against the original): QWK >= 0.70,
  human QWK - AI QWK <= 0.10, |SMD| <= 0.15.
Subsets: all (transcription errors already excluded upstream) / excl. human-issue flags (qc_human_issue RE or RJ) /
  raters agree (rater_1 == rater_2; Powergrading: all 3 agree) -> 'cleaner gold'.
Models: haiku-5.5, gpt-6-luna on 4,535 answers; opus-5.5 on its 500-answer subset (compared with the two on the same subset).
Pooled CI: bootstrap over questions (2,000, seed 1710). Outputs: data/analysis/baseline_v1{.txt,_pooled.csv,_by_question.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/baseline_v1"
for s in [".txt", "_pooled.csv", "_by_question.csv"]:
    if Path(str(OUT) + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig")
S["qc_human_issue"] = S.qc_human_issue.fillna("")
RUNS = {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna", "opus": "main_fsB_v1_claude-opus-5.5"}
for k, t in RUNS.items():
    g = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv")
    S = S.merge(g[["answer_id", "ai_score"]].rename(columns={"ai_score": f"ai_{k}"}), on="answer_id", how="left")
S["rater_agree"] = np.where(S.dataset == "powergrading", (S.rater_1 == S.rater_2) & (S.rater_2 == S.rater_3), S.rater_1 == S.rater_2)
def qwk(x, y, lo, hi):
    x, y = np.asarray(x, float), np.asarray(y, float); m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]
    cats = np.arange(lo, hi + 1); k = len(cats)
    if len(x) == 0: return np.nan
    O = np.zeros((k, k)); np.add.at(O, (np.searchsorted(cats, x), np.searchsorted(cats, y)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum() if (W * E).sum() > 0 else np.nan
def smd(a, g):
    a, g = np.asarray(a, float), np.asarray(g, float); m = ~np.isnan(a); a, g = a[m], g[m]
    sd = np.sqrt((a.var(ddof=1) + g.var(ddof=1)) / 2); return (a.mean() - g.mean()) / sd if sd > 0 else np.nan
def metrics(d, col, hi):
    return dict(n=int(d[col].notna().sum()), exact=float((d[col] == d.gold)[d[col].notna()].mean()), qwk=qwk(d[col], d.gold, 0, hi), smd=smd(d[col], d.gold))
SUB = {"all": lambda d: d, "excl_flagged": lambda d: d[d.qc_human_issue == ""], "raters_agree": lambda d: d[d.rater_agree]}
rng = np.random.default_rng(1710); pooled, byq = [], []
for ds, D in S.groupby("dataset"):
    hi = int(D.score_max.max())
    for sub, fsub in SUB.items():
        for panel, cols in [("full", ["rater_2", "ai_haiku", "ai_gpt"]), ("opus_subset", ["rater_2", "ai_haiku", "ai_gpt", "ai_opus"])]:
            X = fsub(D if panel == "full" else D[D.ai_opus.notna()])
            if len(X) == 0: continue
            qs = X.question_id.unique(); groups = {q: X[X.question_id == q] for q in qs}
            for col in cols:
                r = metrics(X, col, hi); boots = []
                for _ in range(1000):
                    B = pd.concat([groups[q] for q in rng.choice(qs, len(qs))]); boots.append(qwk(B[col], B.gold, 0, hi))
                r.update(dataset=ds, subset=sub, panel=panel, scorer="human_rater2" if col == "rater_2" else col.replace("ai_", ""),
                         qwk_lo=np.nanpercentile(boots, 2.5), qwk_hi=np.nanpercentile(boots, 97.5), n_questions=len(qs))
                pooled.append(r)
    for q, X in D.groupby("question_id"):
        for col in ["rater_2", "ai_haiku", "ai_gpt"]:
            r = metrics(X, col, hi); r.update(dataset=ds, question=q, scorer="human_rater2" if col == "rater_2" else col.replace("ai_", "")); byq.append(r)
P = pd.DataFrame(pooled); Q = pd.DataFrame(byq)
hq = P[P.scorer == "human_rater2"][["dataset", "subset", "panel", "qwk"]].rename(columns={"qwk": "human_qwk"})
P = P.merge(hq, on=["dataset", "subset", "panel"]); P["gap_to_human"] = P.human_qwk - P.qwk
P["pass_qwk70"] = P.qwk >= 0.70; P["pass_gap10"] = P.gap_to_human <= 0.10; P["pass_smd15"] = P.smd.abs() <= 0.15
P.round(4).to_csv(str(OUT) + "_pooled.csv", index=False); Q.round(4).to_csv(str(OUT) + "_by_question.csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 220)
with redirect_stdout(buf):
    c = ["dataset", "subset", "scorer", "n", "n_questions", "exact", "qwk", "qwk_lo", "qwk_hi", "smd", "gap_to_human", "pass_qwk70", "pass_gap10", "pass_smd15"]
    print("== FULL SAMPLE (haiku, gpt; human = rater 2 vs rater 1) =="); print(P[P.panel == "full"][c].round(3).to_string(index=False))
    print("\n== OPUS SUBSET (same answers for all scorers) =="); print(P[(P.panel == "opus_subset") & (P.subset == "all")][c].round(3).to_string(index=False))
    print("\n== QWK by question (all) =="); print(Q.pivot_table(index=["dataset", "question"], columns="scorer", values="qwk").round(3).to_string())
Path(str(OUT) + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

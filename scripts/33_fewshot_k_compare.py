"""Step 4 analysis: the SAME k TA labels per question used three ways (no new API calls; uses fsk_* runs, $5.72).
  fix        : labelled answers take the TA score, the rest keep the original cheap-LLM score (main_fsB_v1 runs)
  fix+bayes  : + Dirichlet P(true | LLM score) posterior mode learned from the k labels (prior = other questions, alpha 5)
  fewshot    : the k labelled answers become the only few-shot examples and the rest are RE-GRADED (fsk runs);
               labelled answers take the TA score; 15 unparseable re-grades fall back to the original score
Conditions: asap_unc_k10, asap_unc_k20, asap_rnd_k10, mohler_unc_k5, mohler_rnd_k5 (labels = data/fewshot_k/*_examples.csv).
Metrics: pooled QWK vs rater_1 over all answers; QWK on the unlabelled answers only; secondary: vs truth_humans (truth_v2).
Paired question bootstrap (1000): fewshot - fix, fewshot - fix+bayes.
Outputs: data/analysis/fewshotk_v1{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/fewshotk_v1")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
T = pd.read_csv(ROOT / "data/analysis/truth_v2_answers.csv")[["answer_id", "truth_humans"]]
S = S.merge(T, on="answer_id", how="left")
TAG = {"haiku": "claude-haiku-5.5", "gpt": "gpt-6-luna"}
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
rng = np.random.default_rng(1710); ROWS = []
for cond in ["asap_unc_k10", "asap_unc_k20", "asap_rnd_k10", "mohler_unc_k5", "mohler_rnd_k5"]:
    ds = cond.split("_")[0]
    for m in ["haiku", "gpt"]:
        D = S[S.dataset == ds].dropna(subset=[f"ai_{m}"]).copy(); hi = int(D.score_max.max())
        ex = pd.read_csv(ROOT / f"data/fewshot_k/{cond}_{m}_examples.csv", encoding="utf-8-sig"); labs = set(ex.answer_id)
        fs = pd.read_csv(ROOT / f"data/llm_runs/fsk_{cond}_{TAG[m]}/graded.csv")[["answer_id", "ai_score", "parse_ok"]]
        D = D.merge(fs.rename(columns={"ai_score": "fs", "parse_ok": "fs_ok"}), on="answer_id", how="left")
        D["l"] = D[f"ai_{m}"].astype(int); D["z"] = D.gold.astype(int); D["lab"] = D.answer_id.isin(labs)
        D["fs"] = np.where(D.fs_ok.fillna(False).astype(bool), D.fs, D.l)
        D["fix"] = np.where(D.lab, D.z, D.l); D["fewshot"] = np.where(D.lab, D.z, D.fs).astype(int)
        D["fixbayes"] = D.fix
        for q, g in D.groupby("question_id"):
            K = int(g.score_max.iloc[0]) + 1; past = D[(D.question_id != q) & (D.score_max == g.score_max.iloc[0])]
            base = np.ones((K, K)); np.add.at(base, (past.l.values, past.z.values), 1); base /= base.sum(1, keepdims=True)
            C = np.zeros((K, K)); gl = g[g.lab]; np.add.at(C, (gl.l.values, gl.z.values), 1)
            f = np.argmax(5.0 * base + C, axis=1)[g.l.values]; f = np.where(g.lab, g.z, f); D.loc[g.index, "fixbayes"] = f
        U = D[~D.lab]; qs = D.question_id.unique()
        r = dict(condition=cond, model=m, n=len(D), n_labelled=int(D.lab.sum()), raw=qwk(D.l, D.z, hi))
        for meth in ["fix", "fixbayes", "fewshot"]:
            r[f"qwk_{meth}"] = qwk(D[meth], D.z, hi); r[f"unl_{meth}"] = qwk(U[meth] if meth != "fix" else U.l, U.z, hi)
            Dt = D.dropna(subset=["truth_humans"]); r[f"truth_{meth}"] = qwk(Dt[meth], Dt.truth_humans.astype(int), hi)
        bs = {"fewshot-fix": [], "fewshot-fixbayes": []}; G = {q: D[D.question_id == q] for q in qs}
        for _ in range(1000):
            qb = rng.choice(qs, len(qs)); B = pd.concat([G[q] for q in qb])
            v = {meth: qwk(B[meth], B.z, hi) for meth in ["fix", "fixbayes", "fewshot"]}
            bs["fewshot-fix"].append(v["fewshot"] - v["fix"]); bs["fewshot-fixbayes"].append(v["fewshot"] - v["fixbayes"])
        for k_, v in bs.items(): r[k_] = np.mean(v); r[k_ + "_lo"] = np.percentile(v, 2.5); r[k_ + "_hi"] = np.percentile(v, 97.5)
        ROWS.append(r)
Rd = pd.DataFrame(ROWS); Rd.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
with redirect_stdout(buf):
    print("== pooled QWK vs rater_1 (all answers; labelled answers take the TA score) ==")
    print(Rd[["condition", "model", "n_labelled", "raw", "qwk_fix", "qwk_fixbayes", "qwk_fewshot", "fewshot-fix", "fewshot-fix_lo", "fewshot-fix_hi", "fewshot-fixbayes", "fewshot-fixbayes_lo", "fewshot-fixbayes_hi"]].round(3).to_string(index=False))
    print("\n== QWK on unlabelled answers only (does the method improve answers the TA did not see?) ==")
    print(Rd[["condition", "model", "unl_fix", "unl_fixbayes", "unl_fewshot"]].round(3).to_string(index=False))
    print("\n== secondary: QWK vs latent truth from humans only (truth_v2) ==")
    print(Rd[["condition", "model", "truth_fix", "truth_fixbayes", "truth_fewshot"]].round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

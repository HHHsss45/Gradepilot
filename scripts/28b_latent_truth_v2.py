"""B2 v2: latent true score (fix for v1: LLM annotators share errors, violating DS conditional independence, so 4 AIs out-voted
2 humans). v2 uses ONE AI vote: ai_consensus = median of haiku, gpt, jev. Evaluating an AI -> truth from humans only;
evaluating a human -> truth from the other humans + ai_consensus.
Original v1 description: with a Bayesian (MAP) Dawid–Skene model, no API calls.
Annotators: rater_1 (= current gold), rater_2, rater_3 (Powergrading only), haiku, gpt, opus (subset), jev (rounded score).
Model: for each answer i, true class z_i ~ Cat(pi_q) (question-level class prior, Dirichlet(1));
annotator j reports l_ij ~ Cat(theta_j[z_i, :]); theta_j shared within (dataset, score scale) groups, Dirichlet prior with
diagonal weight 2 and off-diagonal 0.5 (mild 'mostly right' prior). EM to the posterior mode; missing labels skipped.
Leave-one-annotator-out (LOO): to evaluate annotator j, the truth is re-estimated WITHOUT j, so j is never graded against
itself. Also a 'humans_only' truth where identified (Powergrading, 3 raters).
Outputs: data/analysis/truth_v2{.txt,_answers.csv,_confusion.csv,_eval.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/truth_v2")
SUF = [".txt", "_answers.csv", "_confusion.csv", "_eval.csv"]
for s in SUF:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_score"]], on="answer_id", how="left")
S["jev"] = S.jev_score.round().clip(0, S.score_max)
S["ai_consensus"] = S[["ai_haiku", "ai_gpt", "jev"]].median(axis=1, skipna=True).round()
ANN = {"rater_1": "gold", "rater_2": "rater_2", "rater_3": "rater_3", "ai_consensus": "ai_consensus", "haiku": "ai_haiku", "gpt": "ai_gpt", "opus": "ai_opus", "jev": "jev"}
HUM = ["rater_1", "rater_2", "rater_3"]; AIS = ["haiku", "gpt", "opus", "jev", "ai_consensus"]
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def ds(D, anns, K, iters=200):
    """D: rows of one (dataset, scale) group. Returns posterior (n x K) and confusion dict."""
    L = {a: D[ANN[a]].values for a in anns}; q = pd.factorize(D.question_id)[0]; n = len(D)
    # init: soft majority vote
    T = np.full((n, K), 1e-3)
    for a in anns:
        v = L[a]; m = ~pd.isna(v); T[np.where(m)[0], v[m].astype(int)] += 1
    T /= T.sum(1, keepdims=True)
    prior = np.full((K, K), 0.5) + np.eye(K) * 1.5
    for _ in range(iters):
        th = {}
        for a in anns:
            v = L[a]; m = ~pd.isna(v); C = prior.copy() - 1 + 1e-9
            np.add.at(C.T, v[m].astype(int), T[m]) if False else None
            C = prior - 1 + 1e-9
            for k in range(K): C[:, k] += T[m][v[m].astype(int) == k].sum(0)
            C = np.clip(C, 1e-9, None); th[a] = C / C.sum(1, keepdims=True)
        pi = np.zeros((q.max() + 1, K))
        np.add.at(pi, q, T); pi = (pi + 1e-9) / (pi + 1e-9).sum(1, keepdims=True)
        logT = np.log(pi[q])
        for a in anns:
            v = L[a]; m = ~pd.isna(v); logT[m] += np.log(th[a][:, v[m].astype(int)]).T
        Tn = np.exp(logT - logT.max(1, keepdims=True)); Tn /= Tn.sum(1, keepdims=True)
        if np.abs(Tn - T).max() < 1e-6: T = Tn; break
        T = Tn
    return T, th
ROWS, CONF, EV = [], [], []
for ds_name, D0 in S.groupby("dataset"):
    for hi, D in D0.groupby("score_max"):
        hi = int(hi); K = hi + 1; D = D.reset_index(drop=True)
        avail = [a for a in ANN if D[ANN[a]].notna().any()]
        hum = [a for a in HUM if a in avail]; anns = hum + ["ai_consensus"]
        T_all, th_all = ds(D, anns, K)
        out = pd.DataFrame({"answer_id": D.answer_id, "dataset": ds_name, "score_max": hi, "truth_all": T_all.argmax(1), "truth_all_p": T_all.max(1)})
        for a in anns:
            C = th_all[a]
            for z in range(K):
                for l in range(K): CONF.append(dict(dataset=ds_name, score_max=hi, annotator=a, true=z, label=l, p=C[z, l]))
        Th, _ = ds(D, hum, K); out["truth_humans"] = Th.argmax(1); out["truth_humans_p"] = Th.max(1)
        for a in avail:
            if a in AIS: out[f"truth_loo_{a}"] = out["truth_humans"]
            else:
                T, _ = ds(D, [b for b in anns if b != a], K); out[f"truth_loo_{a}"] = T.argmax(1)
        ROWS.append(out)
        for a in avail:
            m = D[ANN[a]].notna().values
            lab = D.loc[m, ANN[a]].astype(int).values
            EV.append(dict(dataset=ds_name, score_max=hi, annotator=a, n=int(m.sum()),
                           qwk_vs_rater1=qwk(lab, D.loc[m, "gold"].astype(int), hi) if a != "rater_1" else np.nan,
                           qwk_vs_truth_loo=qwk(lab, out.loc[m, f"truth_loo_{a}"], hi),
                           exact_vs_truth_loo=(lab == out.loc[m, f"truth_loo_{a}"].values).mean(),
                           mean_minus_truth=(lab - out.loc[m, f"truth_loo_{a}"].values).mean()))
A = pd.concat(ROWS); Cd = pd.DataFrame(CONF); E = pd.DataFrame(EV)
# pool evaluation across scale groups (weighted by n) for a compact table
E["w"] = E.n
P = E.groupby(["dataset", "annotator"]).apply(lambda g: pd.Series({c: np.average(g[c].fillna(np.nan), weights=g.w) if g[c].notna().all() else np.nan
                                                                    for c in ["qwk_vs_rater1", "qwk_vs_truth_loo", "exact_vs_truth_loo", "mean_minus_truth"]} | {"n": g.n.sum()}), include_groups=False).reset_index()
A.to_csv(OUT + "_answers.csv", index=False); Cd.round(4).to_csv(OUT + "_confusion.csv", index=False); E.round(4).to_csv(OUT + "_eval.csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 220)
with redirect_stdout(buf):
    print("== annotator quality: vs rater_1 (current gold) and vs latent truth estimated WITHOUT that annotator (n-weighted over scale groups) ==")
    print(P.round(3).to_string(index=False))
    print("\n== how often the current gold (rater_1) differs from the all-annotator latent truth ==")
    G = A.merge(S[["answer_id", "gold"]], on="answer_id"); print(G.groupby("dataset").apply(lambda g: (g.gold != g.truth_all).mean(), include_groups=False).round(3).to_string())
    print("\n== rater_1 confusion P(label | true), Mohler score_max=5 =="); c = Cd[(Cd.dataset == "mohler") & (Cd.score_max == 5) & (Cd.annotator == "rater_1")]
    if len(c): print(c.pivot(index="true", columns="label", values="p").round(2).to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

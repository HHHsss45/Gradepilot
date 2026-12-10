"""Step 15: does the TA review order matter? (no API calls; design fixed in the research log, step 15, before running; see README Appendix 1, A8)
Guarantee mode, gpt + Jev, alpha 0.10, 100 calibration answers, opus route forced (order only matters when opus is used),
ASAP (999) and Mohler (1,535). TA budget b = 5/10/20% of all answers (beyond calibration). R = 100 draws; the same draw
(calibration sample, tau, auto-accepted set) is shared by all orders -> paired differences vs O1.
Orders over the remaining (non-calibration, non-auto) answers, all escalated to opus:
 O1 current: opus != cheap first, each group by low p | O2 low p only | O3 disagreement first, random within
 O4 low opus self-confidence | O5 analysis-4 score u = (100 - opus conf)/100 + 1[opus != cheap], high first | O6 random
Outputs: data/analysis/review_order_v1{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/review_order_v1")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_gpt_ok"]], on="answer_id", how="left")
T = pd.read_csv(ROOT / "data/analysis/truth_v2_answers.csv"); S = S.merge(T[["answer_id", "truth_humans"]], on="answer_id", how="left")
S = S[S.ai_opus.notna() & S.conf_opus.notna()].copy()
TAUS = np.round(np.arange(0.99, 0.0, -0.01), 2)
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def ltt(p, err):
    n, best = len(p), 1.01
    for t in TAUS:
        e = int(((p >= t) & (err == 1)).sum()); u = 1.0 if e >= n else beta.ppf(0.95, e + 1, n - e)
        if u <= 0.10: best = t
        else: break
    return best
rng = np.random.default_rng(1710); ROWS = []
for ds in ["asap", "mohler"]:
    D = S[S.dataset == ds].dropna(subset=["ai_gpt", "jev_gpt_ok"]).reset_index(drop=True); N = len(D); hi = int(D.score_max.max())
    l, g, op, th = (D[c].astype(int).values for c in ["ai_gpt", "gold", "ai_opus", "truth_humans"]); p = D.jev_gpt_ok.values; oc = D.conf_opus.values
    err = (l != g).astype(int); dis = op != l
    for rep in range(R := 100):
        cal = rng.choice(N, 100, replace=False); isc = np.zeros(N, bool); isc[cal] = True
        tau = ltt(p[cal], err[cal]); auto = ~isc & (p >= tau); rem = np.where(~isc & ~auto)[0]
        pre = l.copy(); pre[rem] = op[rem]
        r = rem[np.argsort(p[rem], kind="stable")]; rr = rng.permutation(rem)
        orders = {"O1_current": np.concatenate([r[dis[r]], r[~dis[r]]]), "O2_low_p": r,
                  "O3_disagree_random": np.concatenate([rr[dis[rr]], rr[~dis[rr]]]),
                  "O4_low_opus_conf": rem[np.argsort(oc[rem], kind="stable")],
                  "O5_analysis4_u": rem[np.argsort(-((100 - oc[rem]) / 100 + dis[rem]), kind="stable")], "O6_random": rng.permutation(rem)}
        for b in [0.05, 0.10, 0.20]:
            nb = min(len(rem), int(round(b * N)))
            for name, o in orders.items():
                f = pre.copy(); f[isc] = g[isc]; f[o[:nb]] = g[o[:nb]]
                ROWS.append(dict(dataset=ds, rep=rep, budget=b, order=name, qwk=qwk(f, g, hi), qwk_truth=qwk(f, th, hi),
                                 changed=int((pre[o[:nb]] != g[o[:nb]]).sum()), n_review=nb, n_disagree=int(dis[rem].sum()), n_rem=len(rem)))
R_ = pd.DataFrame(ROWS); R_.round(5).to_csv(OUT + ".csv", index=False)
base = R_[R_.order == "O1_current"].set_index(["dataset", "rep", "budget"])
buf = io.StringIO(); pd.set_option("display.width", 220)
with redirect_stdout(buf):
    print("TA review order, guarantee mode, gpt + Jev, opus route forced; paired differences vs O1 over 100 calibration draws")
    print("changed = TA reviews that actually changed a score (hit rate = changed / n_review)\n")
    out = []
    for (ds, b, o), grp in R_.groupby(["dataset", "budget", "order"]):
        d = grp.set_index(["dataset", "rep", "budget"]); diff = d.qwk - base.qwk.loc[d.index]; dt = d.qwk_truth - base.qwk_truth.loc[d.index]
        out.append(dict(dataset=ds, budget=b, order=o, qwk=d.qwk.mean(), qwk_truth=d.qwk_truth.mean(), hit_rate=(d.changed / d.n_review).mean(),
                        diff_vs_O1=diff.mean(), diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5), diff_truth=dt.mean(),
                        share_draws_better=(diff > 0).mean()))
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print("\nremaining answers per draw (mean): " + ", ".join(f"{ds} {R_[R_.dataset == ds].n_rem.mean():.0f} (opus != cheap {R_[R_.dataset == ds].n_disagree.mean():.0f})" for ds in ["asap", "mohler"]))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

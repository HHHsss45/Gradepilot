"""[v2: copy of 36_integrated.py with signals_v3 + opus_combined_v1 (opus ASAP 999 / Mohler 1,535 / PG 1,000); logic unchanged]
Step 8: integrated evaluation of the pruned GradePilot workflow, end to end (no API calls; reuses existing results).
Scenario: one course (= dataset) submits all answers at once.
 1 calibration: 100 random answers graded by the TA (rater_1); their final score = TA score
 2 cheap model m (haiku | gpt) grades all; signal p = self-confidence/100 | Jev P(correct)
 3 Learn-then-Test tau (as 35b: share of ALL answers wrongly auto-accepted <= alpha w.p. >= 0.95); non-calibration answers
   with p >= tau are auto-accepted (cheap score)
 4 TA fixes the lowest-p remaining answers, budget b = 0/5/10/20/30% of all answers
 5 rest: keep (cheap score) | adaptive (31's policy decides fix vs learn per question from past questions; in 'learn'
   questions the question's TA labels (calibration + reviewed) give a Bayesian correction, prior strength 5, as 31)
   | opus (opus score; opus subset only). Learning is never applied to auto-accepted answers (keeps the guarantee).
Metrics fixed in advance (research log, step 8; see README Appendix 1, A7). R reps (calibration draw); interval = per rep one question
bootstrap -> 2.5/97.5 percentiles.  Usage: python 36_integrated.py [test]
Outputs: data/analysis/integrated_v2{.txt,.csv}"""
import sys, io, time, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/integrated_v2")
TEST = len(sys.argv) > 1 and sys.argv[1] == "test"; R = 5 if TEST else 100
if not TEST:
    for s in [".txt", ".csv"]:
        if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv").rename(columns={"cost": "cost_jev"})
S = S.drop(columns=["cost_jev"]).merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok", "cost_jev"]], on="answer_id", how="left")
T = pd.read_csv(ROOT / "data/analysis/truth_v2_answers.csv"); S = S.merge(T[["answer_id", "truth_humans"]], on="answer_id", how="left")
for k, t in {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna", "opus": "opus_combined_v1"}.items():
    g = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv", encoding="utf-8-sig"); S[f"cost_{k}"] = S.answer_id.map(g.set_index("answer_id").cost_usd)
NCAL, DELTA, PRIOR = 100, 0.05, 5.0
BUDGETS = [0.0, 0.05, 0.10, 0.20, 0.30]; ALPHAS = [0.10, 0.05]; TAUS = np.round(np.arange(0.99, 0.0, -0.01), 2)
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def ltt_tau(p, err, alpha):
    n, best = len(p), 1.01
    for t in TAUS:
        e = int(((p >= t) & (err == 1)).sum()); u = 1.0 if e >= n else beta.ppf(1 - DELTA, e + 1, n - e)
        if u <= alpha: best = t
        else: break
    return best
rng = np.random.default_rng(1710); ROWS, BASE = [], []; t0 = time.time()
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"jev_{m}_ok"]).reset_index(drop=True); N = len(D)
        l = D[f"ai_{m}"].astype(int).values; z = D.gold.astype(int).values; th = D.truth_humans.astype(int).values
        err = (l != z).astype(int); r2 = D.rater_2.values; has_op = D.ai_opus.notna().values
        op = D.ai_opus.fillna(-1).astype(int).values; c_m = D[f"cost_{m}"].fillna(0).values; c_j = D.cost_jev.fillna(0).values
        c_o = D.cost_opus.fillna(0).values; smax = D.score_max.astype(int).values
        qid = D.question_id.values; qs = list(pd.unique(qid)); qidx = {q: np.where(qid == q)[0] for q in qs}
        cnt = {}
        for q in qs:
            K = smax[qidx[q][0]] + 1; C = np.zeros((K, K)); np.add.at(C, (l[qidx[q]], z[qidx[q]]), 1); cnt[q] = C
        tot = {}
        for q in qs: tot[smax[qidx[q][0]]] = tot.get(smax[qidx[q][0]], 0) + cnt[q]
        def prior(q, excl):  # ones + all same-scale questions except excl (full past labels, as 31)
            s = smax[qidx[q][0]]; B = np.ones_like(cnt[q]) + tot[s]
            for e in excl:
                if smax[qidx[e][0]] == s: B = B - cnt[e]
            return B / B.sum(1, keepdims=True)
        # evaluation sets and baselines
        EV = {"full": np.ones(N, bool), "opus_subset": has_op}
        for ev, E in EV.items():
            hq = qwk(r2[E], z[E], hi); b = dict(dataset=ds, model=m, eval=ev, n=int(E.sum()), human_qwk=hq, target=max(0.70, hq - 0.10),
                     cheap_only=qwk(l[E], z[E], hi), cheap_only_truth=qwk(l[E], th[E], hi), base_err=err[E].mean())
            if ev == "opus_subset": b.update(opus_only=qwk(op[E], z[E], hi), opus_only_truth=qwk(op[E], th[E], hi))
            BASE.append(b)
        for sig in ["self", "jev"]:
            p = D[f"conf_{m}"].values / 100 if sig == "self" else D[f"jev_{m}_ok"].values
            order = {q: np.argsort(p[qidx[q]], kind="stable") for q in qs}
            # adaptive decisions (31's rule, selection by low p), k = mean TA labels per question under budget b
            DEC = {}
            for b in BUDGETS:
                k = max(2, int(round((NCAL + b * N) / len(qs))))
                def outcome(q, usage, excl):
                    ix = qidx[q]; ll, zz = l[ix], z[ix]; lab = order[q][:min(k, len(ix) - 1)]; f = ll.copy()
                    if usage == "learn":
                        C = np.zeros_like(cnt[q]); np.add.at(C, (ll[lab], zz[lab]), 1); f = np.argmax(PRIOR * prior(q, excl) + C, 1)[ll]
                    f[lab] = zz[lab]; return f
                dec = {}
                for q in qs:
                    gain = 0.0
                    for q2 in qs:
                        if q2 == q: continue
                        z2 = z[qidx[q2]]; gain += ((outcome(q2, "fix", {q, q2}) - z2) ** 2).sum() - ((outcome(q2, "learn", {q, q2}) - z2) ** 2).sum()
                    dec[q] = gain > 0
                DEC[b] = (dec, k)
            for alpha in ALPHAS:
                for rep in range(R):
                    cal = rng.choice(N, NCAL, replace=False); iscal = np.zeros(N, bool); iscal[cal] = True
                    tau = ltt_tau(p[cal], err[cal], alpha); auto = ~iscal & (p >= tau)
                    viol = (auto & (err == 1))[~iscal].mean() > alpha
                    pend = np.where(~iscal & ~auto)[0]; pend = pend[np.argsort(p[pend], kind="stable")]
                    bq = rng.choice(len(qs), len(qs)); bidx = np.concatenate([qidx[qs[i]] for i in bq])
                    for b in BUDGETS:
                        nb = min(len(pend), int(round(b * N))); rev, rem = pend[:nb], pend[nb:]
                        ta = iscal.copy(); ta[rev] = True; f0 = l.copy(); f0[ta] = z[ta]
                        remm = np.zeros(N, bool); remm[rem] = True
                        fa = f0.copy(); dec, k = DEC[b]
                        for q in qs:
                            if not dec[q]: continue
                            ix = qidx[q]; t_ = ix[ta[ix]]; C = np.zeros_like(cnt[q]); np.add.at(C, (l[t_], z[t_]), 1)
                            post = np.argmax(PRIOR * prior(q, {q}) + C, 1); sel = ix[remm[ix]]; fa[sel] = post[l[sel]]
                        fo = f0.copy(); sel = rem[has_op[rem]]; fo[sel] = op[sel]; esc = np.zeros(N, bool); esc[sel] = True
                        for opt, f in [("keep", f0), ("adaptive", fa), ("opus", fo)]:
                            for ev, E in EV.items():
                                if opt == "opus" and ev == "full": continue
                                Eb = bidx[E[bidx]]
                                cost = c_m[E].sum() + (c_j[E].sum() if sig == "jev" else 0) + (c_o[E & esc].sum() if opt == "opus" else 0)
                                ROWS.append(dict(dataset=ds, model=m, signal=sig, alpha=alpha, budget=b, option=opt, eval=ev, rep=rep, tau=tau,
                                    qwk=qwk(f[E], z[E], hi), qwk_boot=qwk(f[Eb], z[Eb], hi), qwk_truth=qwk(f[E], th[E], hi),
                                    auto_share=auto[E].mean(), err_among_auto=err[E & auto].mean() if (E & auto).any() else 0.0,
                                    violation=viol, ta_share=ta[E].mean(), ta_total=(NCAL + nb) / N, opus_share=esc[E].mean() if opt == "opus" else 0.0,
                                    learn_q_share=np.mean(list(dec.values())), k_decision=k, cost_per_100=100 * cost / E.sum()))
        print(f"{ds} {m} done {time.time() - t0:.0f}s", flush=True)
Rd = pd.DataFrame(ROWS); Bd = pd.DataFrame(BASE)
g = Rd.groupby(["dataset", "model", "signal", "alpha", "budget", "option", "eval"])
A = g.agg(qwk=("qwk", "mean"), lo=("qwk_boot", lambda s: np.percentile(s, 2.5)), hi=("qwk_boot", lambda s: np.percentile(s, 97.5)),
          qwk_truth=("qwk_truth", "mean"), auto=("auto_share", "mean"), err_auto=("err_among_auto", "mean"), viol=("violation", "mean"),
          ta_total=("ta_total", "mean"), opus=("opus_share", "mean"), learn_q=("learn_q_share", "mean"), cost100=("cost_per_100", "mean"),
          tau=("tau", "median")).reset_index()
A = A.merge(Bd[["dataset", "model", "eval", "human_qwk", "target"]], on=["dataset", "model", "eval"])
A["reached"] = A.qwk >= A.target
if TEST:
    print(A[(A.alpha == 0.10)].round(3).head(40).to_string()); sys.exit()
A.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
with redirect_stdout(buf):
    print(f"R={R}; QWK vs rater_1 (lo/hi = 95% interval: calibration draw + question bootstrap); qwk_truth vs humans-only latent truth")
    print("target = max(0.70, human - 0.10); ta_total = (100 calibration + reviewed) / N; cost100 = API USD per 100 answers\n")
    print("== baselines =="); print(Bd.round(3).to_string(index=False))
    cols = ["model", "signal", "budget", "option", "qwk", "lo", "hi", "qwk_truth", "auto", "err_auto", "viol", "ta_total", "opus", "learn_q", "cost100", "reached"]
    for ev in ["full", "opus_subset"]:
        for ds in ["asap", "mohler", "powergrading"]:
            print(f"\n== {ds} | eval={ev} | alpha=0.10 ==")
            print(A[(A.dataset == ds) & (A["eval"] == ev) & (A.alpha == 0.10)][cols].round(3).to_string(index=False))
    print("\n== guarantee check (violation rate should be <= 0.05) and auto share by alpha ==")
    print(A[(A.option == "keep") & (A.budget == 0) & (A["eval"] == "full")].pivot_table(index=["dataset", "model", "signal"], columns="alpha", values=["auto", "viol", "err_auto"]).round(3).to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue()[:3000])

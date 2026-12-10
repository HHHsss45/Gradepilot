"""[v2: TA review order changed (step 15, team approved): answers sent to opus are reviewed in order of LOW opus
self-confidence, then the rest by low p. v1 reviewed opus != cheap first by p, which was no better than random.]
Step 13b: final workflow, GUARANTEE mode (same-batch calibration; batch = whole dataset, answers with an opus score:
ASAP 999 / Mohler 1,535 / PG 1,000). No API calls; reuses results. Design fixed in the research log, steps 11 and 13 (see README Appendix 1, A8).
Per draw (R = 100): 100 random TA-graded calibration answers (rater_1) ->
 course diagnosis on the calibration sample only:
   C (systematic): |mean((AI - TA)/score_max)| >= 0.10 and its 95% bootstrap CI excludes 0
   A (auto):       exact agreement AI = TA >= 0.90
   B (upper model): QWK(opus, TA) - QWK(cheap, TA) >= 0.05 (opus grades the calibration sample)
   order C, A, B; use_opus = B-rule true and not A
 -> LTT auto-accept (alpha 0.10, delta 0.05) -> remaining answers: opus if use_opus -> TA fixes budget b of ALL answers
    (b = 0/5/10/20%; order: see v2 note)
 -> path (i) 'as is'; for C also path (ii) 'TA-aligned': remaining, non-reviewed answers mapped by argmax P(TA | AI) estimated
    from the calibration sample only (per score scale, Laplace +1), no opus
 -> consensus queue (path i): reviewed with |TA - pre-review score| >= 0.4*max, or escalated with |opus - cheap| >= 0.4*max not
    reviewed; enrichment = P(rater_1 != rater_2 | queue) / P(rater_1 != rater_2).
Baselines: TA-only (rater_2 grades all; vs latent truth without rater_2), cheap only, opus only, random review with the same
TA load (calibration + b, random answers, no auto-accept/opus).
Interval: per draw one question bootstrap -> 2.5/97.5 percentiles. Consistency: exact agreement rater_1 vs rater_2 (all answers)
vs AI test-retest (step 10, scripts/41).
Outputs: data/analysis/wf_guarantee_v2{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/wf_guarantee_v2")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.drop(columns=["cost_jev"]).merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok", "cost"]].rename(columns={"cost": "cost_jev"}), on="answer_id", how="left")
T = pd.read_csv(ROOT / "data/analysis/truth_v2_answers.csv"); S = S.merge(T[["answer_id", "truth_humans", "truth_loo_rater_2"]], on="answer_id", how="left")
ALL = S.copy(); S = S[S.ai_opus.notna()].copy()
R, NCAL, ALPHA = 100, 100, 0.10; BUD = [0.0, 0.05, 0.10, 0.20]; TAUS = np.round(np.arange(0.99, 0.0, -0.01), 2)
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    d = (W * E).sum(); return 1 - (W * O).sum() / d if d > 0 else np.nan
def ltt(p, err):
    n, best = len(p), 1.01
    for t in TAUS:
        e = int(((p >= t) & (err == 1)).sum()); u = 1.0 if e >= n else beta.ppf(0.95, e + 1, n - e)
        if u <= ALPHA: best = t
        else: break
    return best
rng = np.random.default_rng(1710); ROWS, BASE, DIAG = [], [], []
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max())
    for m in ["gpt", "haiku"]:
        D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"jev_{m}_ok"]).reset_index(drop=True); N = len(D)
        l, g, op, r1, r2, th, thr2, sm = (D[c].astype(int).values for c in [f"ai_{m}", "gold", "ai_opus", "gold", "rater_2", "truth_humans", "truth_loo_rater_2", "score_max"])
        err = (l != g).astype(int); dis = (r1 != r2); cm, cj, co = D[f"cost_{m}"].fillna(0).values, D.cost_jev.fillna(0).values, D.cost_opus.fillna(0).values
        q = D.question_id.values; qs = np.unique(q); qidx = {a: np.where(q == a)[0] for a in qs}
        BASE.append(dict(dataset=ds, model=m, n=N, ta_only=qwk(r2, g, hi), ta_only_truth=qwk(r2, thr2, hi), cheap_only=qwk(l, g, hi), cheap_only_truth=qwk(l, th, hi),
                         opus_only=qwk(op, g, hi), opus_only_truth=qwk(op, th, hi), cost_cheap=100 * cm.mean(), cost_jev=100 * cj.mean(), cost_opus_all=100 * co.mean(),
                         human_disagree_rate=dis.mean()))
        for sig in ["jev", "self"]:
            p = D[f"jev_{m}_ok"].values if sig == "jev" else D[f"conf_{m}"].values / 100
            for rep in range(R):
                cal = rng.choice(N, NCAL, replace=False); isc = np.zeros(N, bool); isc[cal] = True
                d = (l[cal] - g[cal]) / sm[cal]; bs = [d[rng.integers(0, NCAL, NCAL)].mean() for _ in range(1000)]
                lo, hi_ = np.percentile(bs, [2.5, 97.5]); shift = d.mean()
                isC = abs(shift) >= 0.10 and (lo > 0 or hi_ < 0); acc = (l[cal] == g[cal]).mean(); isA = acc >= 0.90
                dq = qwk(op[cal], g[cal], hi) - qwk(l[cal], g[cal], hi); isB = dq >= 0.05
                typ = "C" if isC else "A" if isA else "B" if isB else "N"; use_opus = isB and not isA
                DIAG.append(dict(dataset=ds, model=m, signal=sig, rep=rep, type=typ, shift=shift, acc=acc, dq=dq, use_opus=use_opus))
                tau = ltt(p[cal], err[cal]); auto = ~isc & (p >= tau); viol = (auto & (err == 1))[~isc].mean() > ALPHA
                rem = np.where(~isc & ~auto)[0]
                esc = np.zeros(N, bool)
                if use_opus: esc[rem] = True
                pre = l.copy(); pre[esc] = op[esc]
                oc = D.conf_opus.fillna(100).values; e_ = rem[esc[rem]]; n_ = rem[~esc[rem]]; order = np.concatenate([e_[np.argsort(oc[e_], kind="stable")], n_[np.argsort(p[n_], kind="stable")]])
                bq = rng.choice(len(qs), len(qs)); bidx = np.concatenate([qidx[qs[i]] for i in bq])
                # calibration-only mapping for path (ii)
                maps = {}
                for s_ in np.unique(sm):
                    K = s_ + 1; C = np.ones((K, K)); cc = cal[sm[cal] == s_]; np.add.at(C, (l[cc], g[cc]), 1); maps[s_] = C.argmax(1)
                for b in BUD:
                    nb = min(len(order), int(round(b * N))); rev = order[:nb]; isr = np.zeros(N, bool); isr[rev] = True
                    f = pre.copy(); f[isc] = g[isc]; f[rev] = g[rev]
                    big = 0.4 * sm; queue = (isr & (np.abs(g - pre) >= big)) | (esc & ~isr & (np.abs(op - l) >= big))
                    ta_load = (isc | isr).mean()
                    cost = 100 * (cm.sum() + (cj.sum() if sig == "jev" else 0) + co[cal].sum() + co[esc].sum()) / N
                    # random review with the same TA load (no auto-accept, no opus)
                    rr = rng.choice(N, int(round(ta_load * N)), replace=False); fr = l.copy(); fr[rr] = g[rr]
                    paths = [("i_as_is", f)]
                    if typ == "C":
                        f2 = l.copy(); tgt = ~isc & ~auto & ~isr
                        for s_, mp in maps.items():
                            sel = tgt & (sm == s_); f2[sel] = mp[l[sel]]
                        f2[isc] = g[isc]; f2[rev] = g[rev]; paths.append(("ii_ta_aligned", f2))
                    for name, ff in paths:
                        ROWS.append(dict(dataset=ds, model=m, signal=sig, rep=rep, budget=b, path=name, type=typ, use_opus=use_opus, n=N,
                                         qwk=qwk(ff, g, hi), qwk_boot=qwk(ff[bidx], g[bidx], hi), qwk_truth=qwk(ff, th, hi),
                                         qwk_random_same_load=qwk(fr, g, hi), qwk_random_truth=qwk(fr, th, hi),
                                         ta_load=ta_load, auto_share=auto.mean(), opus_share=esc.mean(), violation=viol, cost_per_100=cost,
                                         queue_share=queue.mean(), queue_enrich=(dis[queue].mean() / dis.mean()) if queue.any() and dis.mean() > 0 else np.nan))
Rd, Bd, Dd = pd.DataFrame(ROWS), pd.DataFrame(BASE), pd.DataFrame(DIAG)
A = Rd.groupby(["dataset", "model", "signal", "budget", "path"]).agg(
    n_draws=("rep", "size"), qwk=("qwk", "mean"), lo=("qwk_boot", lambda s: np.percentile(s, 2.5)), hi=("qwk_boot", lambda s: np.percentile(s, 97.5)),
    qwk_truth=("qwk_truth", "mean"), random_same_load=("qwk_random_same_load", "mean"), random_truth=("qwk_random_truth", "mean"),
    ta_load=("ta_load", "mean"), auto=("auto_share", "mean"), opus=("opus_share", "mean"), viol=("violation", "mean"), cost100=("cost_per_100", "mean"),
    queue=("queue_share", "mean"), enrich=("queue_enrich", "mean")).reset_index()
A = A.merge(Bd[["dataset", "model", "ta_only", "ta_only_truth"]], on=["dataset", "model"])
A.round(4).to_csv(OUT + ".csv", index=False)
cons = []
for ds, D in ALL.groupby("dataset"):
    cons.append(dict(dataset=ds, human_exact_agree=(D.gold == D.rater_2).mean()))
for m, t in [("haiku", "claude-haiku-5.5"), ("gpt", "gpt-6-luna")]:
    a = pd.read_csv(ROOT / f"data/llm_runs/main_fsB_v1_{t}/graded.csv", encoding="utf-8-sig"); b = pd.read_csv(ROOT / f"data/llm_runs/main_fsB_v1_retest_{t}/graded.csv", encoding="utf-8-sig")
    d = a.merge(b, on="answer_id", suffixes=("_1", "_2")); d = d[d.parse_ok_1.astype(bool) & d.parse_ok_2.astype(bool)]; d["ds"] = d.answer_id.str.split("_").str[0].replace({"pg": "powergrading"})
    for c in cons: c[f"ai_retest_exact_{m}"] = (d[d.ds == c["dataset"]].ai_score_1 == d[d.ds == c["dataset"]].ai_score_2).mean()
buf = io.StringIO(); pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
with redirect_stdout(buf):
    print(f"GUARANTEE mode, R={R}, n_cal={NCAL}, alpha={ALPHA}. qwk vs gold (lo/hi: calibration draw + question bootstrap); qwk_truth vs humans-only latent truth;")
    print("ta_only = another human grades all (rater_2), ta_only_truth vs latent truth estimated without rater_2. ta_load = (calibration + reviewed)/N.\n")
    print("== baselines =="); print(Bd.round(3).to_string(index=False))
    print("\n== course diagnosis: type frequency over draws (stability) ==")
    print(Dd.groupby(["dataset", "model", "signal"]).type.value_counts(normalize=True).unstack(fill_value=0).round(2).to_string())
    print(Dd.groupby(["dataset", "model"]).agg(shift=("shift", "mean"), acc=("acc", "mean"), dq=("dq", "mean"), use_opus=("use_opus", "mean")).round(3).to_string())
    cols = ["model", "signal", "budget", "path", "n_draws", "qwk", "lo", "hi", "qwk_truth", "ta_only", "ta_only_truth", "random_same_load", "random_truth", "ta_load", "auto", "opus", "viol", "cost100", "queue", "enrich"]
    for ds in ["asap", "mohler", "powergrading"]:
        print(f"\n== {ds} =="); print(A[A.dataset == ds][cols].round(3).to_string(index=False))
    print("\n== consistency: exact agreement, human vs human (rater_1 vs rater_2, all answers) and AI test-retest (500 random answers) ==")
    print(pd.DataFrame(cons).round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue()[:12000])

"""Step 12: can the LTT calibration sample come from EARLIER assignments or OTHER questions? (no API calls)
Guarantee (as 35b): with prob >= 0.95, share of test answers wrongly auto-accepted <= alpha (0.10). Signals: Jev P(correct)
and self-confidence/100; models gpt (main) and haiku. Calibration sample = up to 100 random TA-graded answers.
 within     : calibration and test from the same pool (35b reference; random 100, test = rest)
 temporal   : Mohler only. Calibrate on assignments E01..E(k-1), test on Ek (k = 3..10), 200 draws each
 half_split : questions split at random into two halves (200 splits); calibrate on half A, test on half B
 leave_q    : calibrate on all other questions (100 random), test on the held-out question (100 draws per question)
Violation = share of draws in which the wrongly auto-accepted share of the TEST answers exceeds alpha (target <= 0.05).
Output: data/analysis/caltransfer_v1{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/caltransfer_v1")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok"]], on="answer_id", how="left")
ALPHA, NCAL = 0.10, 100; TAUS = np.round(np.arange(0.99, 0.0, -0.01), 2)
def ltt(p, err, alpha=ALPHA):
    n, best = len(p), 1.01
    for t in TAUS:
        e = int(((p >= t) & (err == 1)).sum()); u = 1.0 if e >= n else beta.ppf(0.95, e + 1, n - e)
        if u <= alpha: best = t
        else: break
    return best
rng = np.random.default_rng(1710); ROWS = []
def run(ds, m, sig, design, unit, p, err, cal_pool, test_idx, draws):
    res = []
    for _ in range(draws):
        cal = rng.choice(cal_pool, min(NCAL, len(cal_pool)), replace=False); t = ltt(p[cal], err[cal])
        acc = p[test_idx] >= t; res.append((acc.mean(), (acc & (err[test_idx] == 1)).mean(), err[test_idx][acc].mean() if acc.any() else 0.0))
    r = np.array(res)
    ROWS.append(dict(dataset=ds, model=m, signal=sig, design=design, unit=unit, n_test=len(test_idx), n_cal_pool=len(cal_pool), base_err=err[test_idx].mean(),
                     auto_share=r[:, 0].mean(), wrong_auto=r[:, 1].mean(), err_among_auto=r[:, 2].mean(), violation=(r[:, 1] > ALPHA).mean()))
for ds, D0 in S.groupby("dataset"):
    for m in ["gpt", "haiku"]:
        D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"jev_{m}_ok"]).reset_index(drop=True); err = (D[f"ai_{m}"] != D.gold).values.astype(int)
        q = D.question_id.values; qs = np.unique(q); N = len(D)
        for sig, p in [("jev", D[f"jev_{m}_ok"].values), ("self", D[f"conf_{m}"].values / 100)]:
            # within (reference): random 100 from the pool, test on the rest
            res = []
            for _ in range(200):
                idx = rng.permutation(N); cal, te = idx[:NCAL], idx[NCAL:]; t = ltt(p[cal], err[cal]); acc = p[te] >= t
                res.append((acc.mean(), (acc & (err[te] == 1)).mean(), err[te][acc].mean() if acc.any() else 0.0))
            r = np.array(res); ROWS.append(dict(dataset=ds, model=m, signal=sig, design="within", unit="all", n_test=N - NCAL, n_cal_pool=N, base_err=err.mean(),
                                               auto_share=r[:, 0].mean(), wrong_auto=r[:, 1].mean(), err_among_auto=r[:, 2].mean(), violation=(r[:, 1] > ALPHA).mean()))
            if ds == "mohler":
                asg = D.question_id.str.extract(r"(E\d+)")[0].values
                for k in range(3, 11):
                    prev = np.where(np.isin(asg, [f"E{i:02d}" for i in range(1, k)]))[0]; te = np.where(asg == f"E{k:02d}")[0]
                    run(ds, m, sig, "temporal", f"E{k:02d}", p, err, prev, te, 200)
            # half split: aggregate over 200 random splits
            res = []
            for _ in range(200):
                A = rng.choice(qs, len(qs) // 2, replace=False); ca = np.where(np.isin(q, A))[0]; te = np.where(~np.isin(q, A))[0]
                cal = rng.choice(ca, min(NCAL, len(ca)), replace=False); t = ltt(p[cal], err[cal]); acc = p[te] >= t
                res.append((acc.mean(), (acc & (err[te] == 1)).mean(), err[te][acc].mean() if acc.any() else 0.0))
            r = np.array(res); ROWS.append(dict(dataset=ds, model=m, signal=sig, design="half_split", unit="all", n_test=int(N / 2), n_cal_pool=int(N / 2), base_err=err.mean(),
                                               auto_share=r[:, 0].mean(), wrong_auto=r[:, 1].mean(), err_among_auto=r[:, 2].mean(), violation=(r[:, 1] > ALPHA).mean()))
            for qq in qs:
                run(ds, m, sig, "leave_q", qq, p, err, np.where(q != qq)[0], np.where(q == qq)[0], 100)
Rd = pd.DataFrame(ROWS); Rd.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
with redirect_stdout(buf):
    print(f"alpha={ALPHA}, n_cal={NCAL}; violation target <= 0.05 (pass rule <= 0.10)")
    agg = Rd[Rd.design.isin(["within", "half_split"])][["dataset", "model", "signal", "design", "auto_share", "wrong_auto", "err_among_auto", "violation"]]
    print("\n== within vs half_split =="); print(agg.round(3).to_string(index=False))
    print("\n== temporal (Mohler: calibrate on earlier assignments, test on Ek) ==")
    T = Rd[Rd.design == "temporal"]; print(T[["model", "signal", "unit", "n_test", "n_cal_pool", "base_err", "auto_share", "err_among_auto", "violation"]].round(3).to_string(index=False))
    print("\n temporal summary:"); print(T.groupby(["model", "signal"]).agg(auto=("auto_share", "mean"), viol_mean=("violation", "mean"), viol_max=("violation", "max"),
                                                                             n_units_viol_gt_010=("violation", lambda s: int((s > 0.10).sum()))).round(3).to_string())
    print("\n== leave one question out: per-question violation summary ==")
    L = Rd[Rd.design == "leave_q"]
    print(L.groupby(["dataset", "model", "signal"]).agg(n_q=("unit", "size"), auto=("auto_share", "mean"), viol_mean=("violation", "mean"), viol_max=("violation", "max"),
                                                        q_viol_gt_010=("violation", lambda s: int((s > 0.10).sum()))).round(3).to_string())
    print("\n questions with violation > 0.10 (gpt, jev):")
    print(L[(L.model == "gpt") & (L.signal == "jev") & (L.violation > 0.10)][["dataset", "unit", "n_test", "base_err", "auto_share", "err_among_auto", "violation"]].round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

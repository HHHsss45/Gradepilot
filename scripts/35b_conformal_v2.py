"""Step 5b v2 (B1). v1 (scripts/35_conformal.py) controlled the error rate AMONG auto-accepted answers; its fixed-sequence
test starts at strict tau where almost no calibration answers are accepted, the Clopper-Pearson bound is ~1 and the
sequence stops at once -> it auto-accepts nothing (recorded as a failed design).
v2 controls a MONOTONE risk: R(tau) = share of ALL answers that are auto-accepted AND wrong (risk 0 at tau = 1, rises as tau
falls), so fixed-sequence testing from strict to lenient is valid and efficient (Learn-then-Test, Angelopoulos et al. 2021).
Guarantee: with prob >= 0.95, at most alpha of all answers get a wrong automatic score; everything else goes to review.
alpha = 0.05, 0.10; n_cal = 50, 100, 200 random TA-graded answers; 200 draws. Signals: Jev P(correct), self-confidence/100.
Outputs: data/analysis/conformal_v2{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/conformal_v2")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok"]], on="answer_id")
TAUS = np.round(np.arange(0.99, 0.0, -0.01), 2); DELTA = 0.05
def ucb(e, n): return 1.0 if e >= n else beta.ppf(1 - DELTA, e + 1, n - e)
rng = np.random.default_rng(1710); ROWS = []
for ds, D0 in S.groupby("dataset"):
    for m in ["haiku", "gpt"]:
        D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"jev_{m}_ok"]).reset_index(drop=True); err = (D[f"ai_{m}"] != D.gold).values.astype(int)
        for sig, p in [("jev", D[f"jev_{m}_ok"].values), ("self", D[f"conf_{m}"].values / 100)]:
            for alpha in [0.05, 0.10]:
                for ncal in [50, 100, 200]:
                    res = {"ltt": [], "naive": []}
                    for r in range(200):
                        idx = rng.permutation(len(D)); cal, te = idx[:ncal], idx[ncal:]
                        t_ltt, t_naive = 1.01, 1.01
                        for t in TAUS:
                            loss = ((p[cal] >= t) & (err[cal] == 1)).sum()
                            if ucb(loss, ncal) <= alpha: t_ltt = t
                            else: break
                        for t in TAUS:
                            if ((p[cal] >= t) & (err[cal] == 1)).mean() <= alpha: t_naive = t
                        for meth, t in [("ltt", t_ltt), ("naive", t_naive)]:
                            acc = p[te] >= t
                            res[meth].append((t, acc.mean(), (acc & (err[te] == 1)).mean(), err[te][acc].mean() if acc.any() else 0.0))
                    for meth, v in res.items():
                        v = np.array(v)
                        ROWS.append(dict(dataset=ds, model=m, signal=sig, alpha=alpha, n_cal=ncal, method=meth, tau_median=np.median(v[:, 0]),
                                         auto_share=v[:, 1].mean(), wrong_auto_of_all=v[:, 2].mean(), err_among_auto=v[:, 3].mean(),
                                         violation_rate=(v[:, 2] > alpha).mean(), base_err=err.mean()))
Rd = pd.DataFrame(ROWS); Rd.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 230); pd.set_option("display.max_rows", 300)
with redirect_stdout(buf):
    print("guarantee: share of ALL answers wrongly auto-accepted <= alpha with prob >= 0.95 (violation_rate should be <= 0.05 for ltt)")
    print(Rd[Rd.n_cal == 100].round(3).to_string(index=False))
    print("\n== LTT: auto-accept share by n_cal ==")
    print(Rd[Rd.method == "ltt"].pivot_table(index=["dataset", "model", "signal", "alpha"], columns="n_cal", values=["auto_share", "violation_rate"]).round(3).to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

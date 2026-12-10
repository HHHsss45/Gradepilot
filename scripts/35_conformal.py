"""Step 5b (B1): a threshold tau with a statistical guarantee (no API calls).
Goal: auto-accept the cheap score when p >= tau, such that the error rate among auto-accepted answers is <= alpha,
with probability >= 1 - delta (delta = 0.05), using n_cal TA-graded answers drawn at random from the course.
Method: Learn-then-Test fixed-sequence testing (Angelopoulos et al., 2021): scan tau from strict to lenient; at each tau
compute the Clopper-Pearson upper bound of the error among auto-accepted calibration answers; keep going while it is <= alpha;
the last tau that passed is used. Compared with 'naive' (empirical error <= alpha, no bound).
Signals p: Jev P(correct) (no training) and self-reported confidence / 100.
Evaluated on the remaining answers: realised error among auto-accepted, auto-accept share, and violation rate
(share of 200 random calibration draws where realised error > alpha; should be <= delta for LTT).
alpha = 0.10 and 0.20; n_cal = 50, 100, 200.
Outputs: data/analysis/conformal_v1{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/conformal_v1")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok"]], on="answer_id")
TAUS = np.round(np.arange(0.99, 0.0, -0.01), 2); DELTA = 0.05
def ucb(e, n): return 1.0 if n == 0 else beta.ppf(1 - DELTA, e + 1, n - e) if e < n else 1.0
rng = np.random.default_rng(1710); ROWS = []
for ds, D0 in S.groupby("dataset"):
    for m in ["haiku", "gpt"]:
        D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"jev_{m}_ok"]).reset_index(drop=True); err = (D[f"ai_{m}"] != D.gold).values.astype(int)
        for sig, p in [("jev", D[f"jev_{m}_ok"].values), ("self", D[f"conf_{m}"].values / 100)]:
            for alpha in [0.10, 0.20]:
                for ncal in [50, 100, 200]:
                    res = {"ltt": [], "naive": []}
                    for r in range(200):
                        idx = rng.permutation(len(D)); cal, te = idx[:ncal], idx[ncal:]
                        chosen = {"ltt": None, "naive": None}
                        for t in TAUS:
                            a = cal[p[cal] >= t]
                            if chosen["ltt"] is None or chosen["ltt"][1]:
                                ok = ucb(err[a].sum(), len(a)) <= alpha
                                if ok: chosen["ltt"] = (t, True)
                                elif chosen["ltt"] is not None: chosen["ltt"] = (chosen["ltt"][0], False)
                                else: chosen["ltt"] = (1.01, False)
                            if len(a) and err[a].mean() <= alpha: chosen["naive"] = t
                        for meth in res:
                            t = chosen[meth][0] if meth == "ltt" else (chosen["naive"] if chosen["naive"] is not None else 1.01)
                            acc = te[p[te] >= t]
                            res[meth].append((t, len(acc) / len(te), err[acc].mean() if len(acc) else 0.0))
                    for meth, v in res.items():
                        v = np.array(v)
                        ROWS.append(dict(dataset=ds, model=m, signal=sig, alpha=alpha, n_cal=ncal, method=meth, tau_median=np.median(v[:, 0]),
                                         auto_share=v[:, 1].mean(), err_auto=v[:, 2].mean(), violation_rate=(v[:, 2] > alpha).mean(), base_err=err.mean()))
Rd = pd.DataFrame(ROWS); Rd.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
with redirect_stdout(buf):
    print(f"auto-accept if p >= tau; target: error among auto-accepted <= alpha w.p. >= {1-DELTA}; 200 random calibration draws")
    print(Rd[Rd.n_cal == 100].round(3).to_string(index=False))
    print("\n== LTT, alpha=0.10: auto-accept share by n_cal ==")
    print(Rd[(Rd.method == "ltt") & (Rd.alpha == 0.10)].pivot_table(index=["dataset", "model", "signal"], columns="n_cal", values=["auto_share", "violation_rate"]).round(3).to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

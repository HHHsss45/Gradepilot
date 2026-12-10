"""Step 12 control for 44: is the unit-level violation due to transfer (heterogeneity) or just to small test units?
Exchangeable control: calibration = 100 random answers of the whole pool; test unit = n random OTHER answers of the same pool
(n = 25 ~ one Mohler question, 150 ~ one Mohler assignment, 200 ~ one ASAP question, 500), 500 draws. Same LTT as 44.
Output: data/analysis/caltransfer_v1_sizecontrol.txt"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import beta
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/caltransfer_v1_sizecontrol.txt"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok"]], on="answer_id", how="left")
TAUS = np.round(np.arange(0.99, 0.0, -0.01), 2)
def ltt(p, err, alpha=0.10):
    n, best = len(p), 1.01
    for t in TAUS:
        e = int(((p >= t) & (err == 1)).sum()); u = 1.0 if e >= n else beta.ppf(0.95, e + 1, n - e)
        if u <= alpha: best = t
        else: break
    return best
rng = np.random.default_rng(1710); buf = io.StringIO()
with redirect_stdout(buf):
    print("exchangeable control: violation = share of draws with wrongly auto-accepted share of the test unit > 0.10")
    for ds, D0 in S.groupby("dataset"):
        for m in ["gpt", "haiku"]:
            D = D0.dropna(subset=[f"ai_{m}", f"jev_{m}_ok", f"conf_{m}"]).reset_index(drop=True); err = (D[f"ai_{m}"] != D.gold).values.astype(int)
            for sig, p in [("jev", D[f"jev_{m}_ok"].values), ("self", D[f"conf_{m}"].values / 100)]:
                out = []
                for n in [25, 150, 200, 500]:
                    v = []
                    for _ in range(500):
                        idx = rng.permutation(len(D)); cal, te = idx[:100], idx[100:100 + n]; t = ltt(p[cal], err[cal]); acc = p[te] >= t
                        v.append((acc & (err[te] == 1)).mean() > 0.10)
                    out.append(f"n={n}: {np.mean(v):.3f}")
                print(f"{ds:12s} {m:5s} {sig:4s} | " + "  ".join(out))
OUT.write_text(buf.getvalue()); print(buf.getvalue())

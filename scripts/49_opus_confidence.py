"""Step 15 follow-up (team question: is opus's self-confidence trustworthy, when the cheap model's was not used as a probability?)
No API calls. On all opus-graded answers (ASAP 999 / Mohler 1,535 / PG 1,000):
 - opus self-confidence/100 as P(opus score correct vs gold): mean vs accuracy, ECE (10 bins), AUROC for 'correct'
 - alternative free signal: Jev's score distribution, probability of the opus score (jev_probs[opus score])
 - same for gpt self-confidence and Jev gpt_ok (reference)
 - 'resolution': number of distinct confidence values and share of answers at the most common value
Output: data/analysis/opus_conf_v1.txt"""
import sys, json, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/opus_conf_v1.txt"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_probs", "jev_gpt_ok"]], on="answer_id", how="left")
S = S[S.ai_opus.notna() & S.conf_opus.notna() & S.jev_probs.notna()].copy()
S["jev_opus"] = [float(json.loads(pr).get(str(int(a)), 0.0)) for pr, a in zip(S.jev_probs, S.ai_opus)]
def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1; return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ece(p, y, b=10):
    i = np.minimum((p * b).astype(int), b - 1); return sum(abs(p[i == k].mean() - y[i == k].mean()) * (i == k).mean() for k in range(b) if (i == k).any())
rng = np.random.default_rng(1); buf = io.StringIO()
with redirect_stdout(buf):
    print("P(score correct vs gold): mean prob vs accuracy, ECE, AUROC (95% bootstrap CI), distinct values / share at mode")
    for ds, D in S.groupby("dataset"):
        print(f"\n== {ds} (n={len(D)})")
        for lab, sc, p in [("opus self-confidence", "ai_opus", D.conf_opus.values / 100), ("Jev P(opus score)", "ai_opus", D.jev_opus.values),
                           ("gpt self-confidence", "ai_gpt", D.conf_gpt.values / 100), ("Jev gpt_ok", "ai_gpt", D.jev_gpt_ok.values)]:
            ok = D[sc].notna().values & ~np.isnan(p); y = (D[sc].values[ok] == D.gold.values[ok]); pp = p[ok]
            bs = [auc(y[i], pp[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(500))]
            vc = pd.Series(np.round(pp, 2)).value_counts(normalize=True)
            print(f"  {lab:22s} mean={pp.mean():.3f} acc={y.mean():.3f} ECE={ece(pp, y.astype(float)):.3f} AUROC={auc(y, pp):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}] "
                  f"distinct={len(vc)} mode_share={vc.iloc[0]:.2f}")
OUT.write_text(buf.getvalue()); print(buf.getvalue())

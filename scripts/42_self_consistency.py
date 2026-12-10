"""Self-consistency as a third uncertainty signal. No API calls.
haiku, ASAP + Mohler: main score (temperature 0) + two temperature-0.7 samples (signals_v3: sc1, sc2, sc_agree_haiku =
share of the two samples equal to the main score). Same answers for all signals (all three available).
 (1) AUROC for 'main score correct' (vs gold): self-confidence, Jev P(correct), self-consistency, rank-average of
     confidence + self-consistency; 95% bootstrap CI (answers, 1000) for self-consistency - confidence.
 (2) accuracy by agreement level.
 (3) Learn-then-Test auto-accept share at alpha = 0.10 (risk = share of ALL answers wrongly auto-accepted, delta 0.05),
     100 random calibration answers, 200 draws (as scripts/35b): auto share and violation rate per signal.
Output: data/analysis/selfcons_v1.txt"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import rankdata, beta
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/selfcons_v1.txt"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_haiku_ok"]], on="answer_id", how="left")
def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1; return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
TAUS = np.round(np.arange(1.0, -0.001, -0.01), 2)
def ltt(p, err, alpha, n):
    best = None
    for t in TAUS:
        e = int(((p >= t) & (err == 1)).sum()); u = 1.0 if e >= n else beta.ppf(0.95, e + 1, n - e)
        if u <= alpha: best = t
        else: break
    return best
rng = np.random.default_rng(1710); buf = io.StringIO()
with redirect_stdout(buf):
    print("haiku; main score correct = (score == gold); signals on the same answers")
    for ds, D in S[S.dataset.isin(["asap", "mohler"])].groupby("dataset"):
        D = D.dropna(subset=["ai_haiku", "conf_haiku", "jev_haiku_ok", "sc_agree_haiku"]).reset_index(drop=True)
        y = (D.ai_haiku == D.gold).values; err = (~y).astype(int)
        sig = {"confidence": D.conf_haiku.values / 100, "jev": D.jev_haiku_ok.values, "self_consistency": D.sc_agree_haiku.values}
        comb = rankdata(sig["confidence"]) + rankdata(sig["self_consistency"])
        a = {k: auc(y, v) for k, v in sig.items()}; a["conf+sc (rank avg)"] = auc(y, comb)
        bs = []
        for _ in range(1000):
            i = rng.integers(0, len(D), len(D)); bs.append(auc(y[i], sig["self_consistency"][i]) - auc(y[i], sig["confidence"][i]))
        print(f"\n== {ds} n={len(D)} accuracy={y.mean():.3f}")
        print("AUROC: " + ", ".join(f"{k}={v:.3f}" for k, v in a.items()) + f" | self_consistency - confidence = {a['self_consistency'] - a['confidence']:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
        print("agreement level distribution:", D.sc_agree_haiku.value_counts(normalize=True).sort_index().round(3).to_dict())
        print("accuracy by agreement level:", D.groupby("sc_agree_haiku").apply(lambda g: (g.ai_haiku == g.gold).mean(), include_groups=False).round(3).to_dict())
        for k, p in sig.items():
            res = []
            for r in range(200):
                idx = rng.permutation(len(D)); cal, te = idx[:100], idx[100:]; t = ltt(p[cal], err[cal], 0.10, 100)
                acc = (p[te] >= t) if t is not None else np.zeros(len(te), bool)
                res.append((acc.mean(), (acc & (err[te] == 1)).mean()))
            res = np.array(res); print(f"  LTT alpha=0.10 n_cal=100 | {k:16s} auto_share={res[:, 0].mean():.3f} wrong_auto_of_all={res[:, 1].mean():.3f} violation={(res[:, 1] > 0.10).mean():.3f}")
txt = buf.getvalue(); OUT.write_text(txt); print(txt)

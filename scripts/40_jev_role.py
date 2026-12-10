"""Jev's role in the workflow (team question). First computed on the opus subset of 500 (-> data/analysis/
jev_role_v1.txt); this script reproduces it and recomputes it on the extended opus set. No API calls.
 (1) API cost per 100 answers by model (actual per-answer cost; opus over the answers it graded)
 (2) P(cheap score correct) as a gate: self-reported confidence/100 vs Jev P(correct): mean, AUROC, ECE (10 equal bins)
 (3) Jev-first flow: Jev grades every answer (jev_int); the x% with the lowest jev_conf go to opus; no human.
Usage: python 40_jev_role.py v1   -> reproduce on signals_v2 (prints only; compare with jev_role_v1.txt)
       python 40_jev_role.py v2   -> signals_v3 + opus_combined_v1 -> data/analysis/jev_role_v2.txt"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parent.parent; V = sys.argv[1]
if V == "v2" and (ROOT / "data/analysis/jev_role_v2.txt").exists(): sys.exit("STOP: jev_role_v2.txt exists")
S = pd.read_csv(ROOT / f"data/analysis/signals_{'v2' if V == 'v1' else 'v3'}.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv")
S = S.drop(columns=[c for c in S.columns if c.startswith("cost_")]).merge(J[["answer_id", "jev_score", "jev_conf", "jev_haiku_ok", "jev_gpt_ok", "cost"]].rename(columns={"cost": "cost_jev"}), on="answer_id", how="left")
runs = {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna", "opus": "main_fsB_v1_claude-opus-5.5" if V == "v1" else "opus_combined_v1"}
for k, t in runs.items():
    g = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv", encoding="utf-8-sig"); S[f"cost_{k}"] = S.answer_id.map(g.set_index("answer_id").cost_usd)
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1; return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ece(p, y, b=10):
    idx = np.minimum((p * b).astype(int), b - 1); return sum(abs(p[idx == i].mean() - y[idx == i].mean()) * (idx == i).mean() for i in range(b) if (idx == i).any())
buf = io.StringIO()
with redirect_stdout(buf):
    print("== cost per 100 answers (USD) ==")
    print((100 * S.groupby("dataset")[["cost_haiku", "cost_gpt", "cost_jev", "cost_opus"]].mean()).round(4).to_string())
    print("\n== P(correct) as a gate: self-reported confidence vs Jev verifier (AUROC for correct, ECE) ==")
    for ds, D0 in S.groupby("dataset"):
        for m in ["haiku", "gpt"]:
            D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"jev_{m}_ok"]); y = (D[f"ai_{m}"] == D.gold).values.astype(float)
            ps, pj = D[f"conf_{m}"].values / 100, D[f"jev_{m}_ok"].values
            print(f"{ds:12s} {m:6s} n={len(D)} acc={y.mean():.3f} | self: mean={ps.mean():.3f} AUROC={auc(y, ps):.3f} ECE={ece(ps, y):.3f} | jev: mean={pj.mean():.3f} AUROC={auc(y, pj):.3f} ECE={ece(pj, y):.3f}")
    print("\n== Jev-first flow (opus subset): Jev grades all, top x% by low jev_conf -> opus, human 0 ==")
    for ds, D0 in S.groupby("dataset"):
        X = D0.dropna(subset=["ai_opus", "jev_score"]).reset_index(drop=True); hi = int(D0.score_max.max()); n = len(X)
        g, jv, op = X.gold.astype(int).values, np.rint(X.jev_score).astype(int).values, X.ai_opus.astype(int).values
        target = max(0.70, qwk(X.rater_2.astype(int), g, hi) - 0.10); order = np.argsort(X.jev_conf.values, kind="stable"); out = []
        for xs in range(0, 101, 10):
            e = order[:int(round(n * xs / 100))]; f = jv.copy(); f[e] = op[e]
            out.append(f"{xs}%:{qwk(f, g, hi):.3f}/${100 * (X.cost_jev.sum() + X.cost_opus.values[e].sum()) / n:.2f}")
        print(f"{ds} n={n} target={target:.3f} | " + "  ".join(out))
txt = buf.getvalue(); print(txt)
if V == "v2": (ROOT / "data/analysis/jev_role_v2.txt").write_text(txt)

"""opus after the extensions. No API calls.
Per dataset on all opus-graded answers (signals_v3): QWK(opus, gold) with 95% question-bootstrap CI (1000), human QWK
(rater_2 vs gold), human - opus gap with CI, SMD = mean(opus - gold) / pooled SD; QWK on the original 500-answer opus
subset vs the new answers (small-sample check); QWK vs the humans-only latent truth (truth_v2) for opus and the cheap models.
Output: data/analysis/opus_v2_stats.txt"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/opus_v2_stats.txt"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
T = pd.read_csv(ROOT / "data/analysis/truth_v2_answers.csv"); S = S.merge(T[["answer_id", "truth_humans"]], on="answer_id", how="left")
old = set(pd.read_csv(ROOT / "data/llm_runs/main_fsB_v1_claude-opus-5.5/graded.csv", encoding="utf-8-sig").answer_id)
rng = np.random.default_rng(1); buf = io.StringIO()
with redirect_stdout(buf):
    for ds, D in S.groupby("dataset"):
        X = D.dropna(subset=["ai_opus", "rater_2"]).reset_index(drop=True); hi = int(D.score_max.max())
        g, o, h, th = (X[c].astype(int).values for c in ["gold", "ai_opus", "rater_2", "truth_humans"])
        q = X.question_id.values; qs = np.unique(q); idx = {a: np.where(q == a)[0] for a in qs}; bo, bd = [], []
        for _ in range(1000):
            b = np.concatenate([idx[a] for a in rng.choice(qs, len(qs))]); bo.append(qwk(o[b], g[b], hi)); bd.append(qwk(h[b], g[b], hi) - qwk(o[b], g[b], hi))
        smd = (o - g).mean() / np.sqrt((o.std() ** 2 + g.std() ** 2) / 2); isold = X.answer_id.isin(old).values
        print(f"== {ds}: n={len(X)} ({len(qs)} questions) opus={qwk(o, g, hi):.3f} [{np.percentile(bo, 2.5):.3f}, {np.percentile(bo, 97.5):.3f}] "
              f"human={qwk(h, g, hi):.3f} gap(human-opus)={qwk(h, g, hi) - qwk(o, g, hi):.3f} [{np.percentile(bd, 2.5):.3f}, {np.percentile(bd, 97.5):.3f}] SMD={smd:.3f}")
        print(f"   original opus subset n={isold.sum()}: {qwk(o[isold], g[isold], hi):.3f} | new answers n={(~isold).sum()}: {qwk(o[~isold], g[~isold], hi):.3f}")
        Y = X.dropna(subset=["ai_haiku", "ai_gpt"])
        print(f"   vs humans-only latent truth: opus={qwk(X.ai_opus, X.truth_humans, hi):.3f} haiku={qwk(Y.ai_haiku, Y.truth_humans, hi):.3f} gpt={qwk(Y.ai_gpt, Y.truth_humans, hi):.3f} "
              f"(same answers for haiku/gpt: n={len(Y)})")
txt = buf.getvalue(); OUT.write_text(txt); print(txt)

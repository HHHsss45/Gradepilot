"""Test-retest agreement of the cheap graders. No API calls.
Same 500 random answers (data/main/retest_v1.csv) graded twice with identical settings (few-shot B, temperature 0):
run 1 = main_fsB_v1_<model>, run 2 = main_fsB_v1_retest_<model>. Per dataset: exact score agreement, QWK(run1, run2),
QWK vs gold for each run, mean |confidence difference|. (Pooled 'all' QWK across datasets is not reported: scales differ.)
Output: data/analysis/retest_v1.txt"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/retest_v1.txt"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
buf = io.StringIO()
with redirect_stdout(buf):
    print("test-retest, 500 random answers, identical settings (temperature 0); both parses OK only")
    for m, t in [("haiku", "claude-haiku-5.5"), ("gpt", "gpt-6-luna")]:
        a = pd.read_csv(ROOT / f"data/llm_runs/main_fsB_v1_{t}/graded.csv", encoding="utf-8-sig")
        b = pd.read_csv(ROOT / f"data/llm_runs/main_fsB_v1_retest_{t}/graded.csv", encoding="utf-8-sig")
        d = a.merge(b, on="answer_id", suffixes=("_1", "_2")); d = d[d.parse_ok_1.astype(bool) & d.parse_ok_2.astype(bool)]
        d["ds"] = d.answer_id.str.split("_").str[0]
        for ds, g in d.groupby("ds"):
            hi = int(g.score_max_1.max())
            print(f"{m:5s} {ds:7s} n={len(g):3d} exact={(g.ai_score_1 == g.ai_score_2).mean():.3f} qwk_run1_vs_run2={qwk(g.ai_score_1, g.ai_score_2, hi):.3f} "
                  f"qwk_gold run1={qwk(g.ai_score_1, g.gold_1, hi):.3f} run2={qwk(g.ai_score_2, g.gold_1, hi):.3f} conf_absdiff_mean={abs(g.confidence_1 - g.confidence_2).mean():.1f}")
        print(f"{m:5s} all     n={len(d):3d} exact={(d.ai_score_1 == d.ai_score_2).mean():.3f}")
txt = buf.getvalue(); OUT.write_text(txt); print(txt)

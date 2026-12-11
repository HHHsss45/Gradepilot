"""TA study with real people, from the web app's screen 5. No API calls.
Reads every session in study/logs/<rater>_<time>/ (plan.csv + log.csv) and compares, per rater and per condition
(AI score shown vs hidden):
 - time per answer (median, mean) and a projected TA time for the review queue vs grading everything
 - agreement of the person's score with rater 1, rater 2 and the AI (exact match, QWK)
 - anchoring: does the person land on the AI score more often when it is shown?
Reference on the same answers: AI vs rater 1, rater 2 vs rater 1.
Small n: read as a direction, not proof. Each session is a different person or day; items are the most doubtful answers.
Usage: python scripts/50_ta_study.py [version]   -> study/results/ta_study_<version>.txt (default v1; never overwrites)"""
import io, sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gradepilot")); import gradepilot as gp  # noqa: E402
VER = sys.argv[1] if len(sys.argv) > 1 else "v1"
OUT = ROOT / f"study/results/ta_study_{VER}.txt"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists (pass a new version, e.g. v2)")

S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig").set_index("answer_id")
rows = []
for d in sorted((ROOT / "study/logs").glob("*")):
    if not (d / "log.csv").exists(): continue
    P, L = pd.read_csv(d / "plan.csv"), pd.read_csv(d / "log.csv")
    if L.empty: continue
    X = L.merge(P[["answer_id", "ai", "p", "score_max"]], on="answer_id")
    X["session"], X["rater"] = d.name, d.name.split("_")[0]
    rows.append(X)
if not rows: sys.exit("No sessions with graded answers in study/logs/")
D = pd.concat(rows, ignore_index=True)
D["r1"], D["r2"] = D.answer_id.map(S.rater_1).astype(int), D.answer_id.map(S.rater_2).astype(int)
D["ai"] = D.ai.astype(int)
HI = int(D.score_max.max())
N_ALL, QUEUE = 1535, 154   # Mohler answers; review queue at TA 10% (app default)


def block(X, label):
    q = lambda a, b: gp.qwk(a, b, HI) if len(X) > 2 else float("nan")
    print(f"  {label:<14} n={len(X):>3} | sec median {X.seconds.median():5.1f} mean {X.seconds.mean():5.1f} | "
          f"exact = r1 {np.mean(X.ta_score == X.r1):.2f}  r2 {np.mean(X.ta_score == X.r2):.2f}  AI {np.mean(X.ta_score == X.ai):.2f} | "
          f"QWK vs r1 {q(X.ta_score, X.r1):.3f} | mean |you-AI| {np.mean(abs(X.ta_score - X.ai)):.2f}")


buf = io.StringIO()
with redirect_stdout(buf):
    print(f"TA study, sessions: {', '.join(sorted(D.session.unique()))}")
    print(f"Answers graded: {len(D)}  (items = most doubtful Mohler answers for gpt-6-luna; scores 0-{HI})\n")
    for who, X in list(D.groupby("rater")) + [("ALL", D)]:
        print(f"== {who}")
        block(X[X.ai_shown == 0], "AI hidden")
        block(X[X.ai_shown == 1], "AI shown")
        block(X, "both")
        h, s = X[X.ai_shown == 0], X[X.ai_shown == 1]
        if len(h) and len(s):
            print(f"  anchoring: lands on the AI score {np.mean(s.ta_score == s.ai):.2f} when shown vs {np.mean(h.ta_score == h.ai):.2f} when hidden "
                  f"(diff {np.mean(s.ta_score == s.ai) - np.mean(h.ta_score == h.ai):+.2f})")
            print(f"  time: shown/hidden median ratio {s.seconds.median() / h.seconds.median():.2f}")
        print()
    U = D.drop_duplicates("answer_id")
    print("Reference on the same answers (no person involved):")
    print(f"  AI vs r1: exact {np.mean(U.ai == U.r1):.2f}, QWK {gp.qwk(U.ai, U.r1, HI):.3f}   |   r2 vs r1: exact {np.mean(U.r2 == U.r1):.2f}, QWK {gp.qwk(U.r2, U.r1, HI):.3f}")
    med = D.seconds.median()
    print(f"\nProjected TA time at the overall median ({med:.0f} s/answer), Mohler {N_ALL} answers:")
    print(f"  review queue only (TA 10% = {QUEUE} answers): {QUEUE * med / 60:.0f} min   |   grade everything: {N_ALL * med / 60:.0f} min")
    print("  Caveat: queue answers are the hardest ones, so the per-answer time is likely an over-estimate for 'grade everything'.")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(buf.getvalue()); print(buf.getvalue()); print(f"-> {OUT.relative_to(ROOT)}")

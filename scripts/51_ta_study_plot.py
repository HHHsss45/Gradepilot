"""Presentation figure for the TA study (scripts/50_ta_study.py has the numbers). No API calls.
Three panels, AI score hidden vs shown: median seconds per answer, share of answers given the AI's exact score
(anchoring, with a permutation p-value), share matching rater 1 exactly (reference line: rater 2 vs rater 1 on the same answers).
Usage: python scripts/51_ta_study_plot.py [version] -> study/results/ta_study_<version>.png (never overwrites)"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VER = sys.argv[1] if len(sys.argv) > 1 else "v1"
OUT = ROOT / f"study/results/ta_study_{VER}.png"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")

S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig").set_index("answer_id")
rows = []
for d in sorted((ROOT / "study/logs").glob("*")):
    if (d / "log.csv").exists():
        rows.append(pd.read_csv(d / "log.csv").merge(pd.read_csv(d / "plan.csv")[["answer_id", "ai"]], on="answer_id"))
D = pd.concat(rows, ignore_index=True)
D["r1"], D["r2"] = D.answer_id.map(S.rater_1), D.answer_id.map(S.rater_2)
eq = (D.ta_score == D.ai).values; s = D.ai_shown.values
obs = eq[s == 1].mean() - eq[s == 0].mean()
rng = np.random.default_rng(0)
perm = np.array([(lambda t: eq[t == 1].mean() - eq[t == 0].mean())(rng.permutation(s)) for _ in range(5000)])
p_anchor = float(np.mean(perm >= obs))
U = D.drop_duplicates("answer_id"); ref = float(np.mean(U.r2 == U.r1))

H, W = D[D.ai_shown == 0], D[D.ai_shown == 1]
panels = [("Median seconds per answer", [H.seconds.median(), W.seconds.median()], "{:.0f} s", None),
          ("Gave exactly the AI's score", [np.mean(H.ta_score == H.ai), np.mean(W.ta_score == W.ai)], "{:.0%}", None),
          ("Matched rater 1 exactly", [np.mean(H.ta_score == H.r1), np.mean(W.ta_score == W.r1)], "{:.0%}", ref)]
C = ["#257de0", "#f47230"]; INK, INK2 = "#191919", "#666666"
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, (title, vals, fmt, line) in zip(axes, panels):
    bars = ax.bar(["AI hidden", "AI shown"], vals, color=C, width=0.55, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=11)
    if line is not None:
        ax.axhline(line, color=INK2, ls="--", lw=1.5)
        ax.text(-0.3, line, f"rater 2 vs rater 1: {line:.0%}", ha="left", va="bottom", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_ylim(0, max(vals + ([line] if line else [])) * 1.25)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.set_yticks([])
    ax.tick_params(colors=INK2, length=0)
axes[1].text(0.5, -0.17, f"difference {obs:+.0%}, permutation p = {p_anchor:.2f}", transform=axes[1].transAxes, ha="center", color=INK2, fontsize=9)
fig.suptitle(f"One person grades the {len(D)} most doubtful Mohler answers ({len(H)} with the AI score hidden, {len(W)} shown, random order)",
             color=INK, fontsize=12, x=0.01, ha="left")
fig.text(0.01, 0.01, "Small sample: read as a direction, not proof. Even the dataset's two human raters agree on only "
         f"{ref:.0%} of these answers.", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200); print(f"-> {OUT.relative_to(ROOT)}  (anchoring p = {p_anchor:.2f})")

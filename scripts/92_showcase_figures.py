"""Showcase report: figure F2 + number sheet (no API cost; reads existing results only).
Inputs : data/analysis/wf_priority_v3_curves.csv, data/analysis/wf_guarantee_v2.csv
Outputs: docs/showcase/figures/f2_ta_load_vs_qwk.png, data/analysis/showcase_numbers_v1.txt
Labels are in English so the same figure serves the English repository.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "data" / "analysis"
FIG = ROOT / "docs" / "showcase" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

pr = pd.read_csv(A / "wf_priority_v3_curves.csv")
g = pd.read_csv(A / "wf_guarantee_v2.csv")
g = g[(g.model == "gpt") & (g.signal == "jev") & (g.path == "i_as_is")]
a = pr[(pr.dataset == "asap") & (pr.unit == "all") & (pr.model == "gpt") & (pr.signal == "jev") & (pr.opus_pct == 0)]
human = float(a.human_qwk.iloc[0])

out = []
P = out.append
P("Showcase numbers v1 (gpt-6-luna + Jev). Source files: wf_priority_v3_curves.csv, wf_guarantee_v2.csv")
P("\n[priority mode, ASAP all, no opus] ta_pct qwk(suspicion order) qwk(random order) qwk_truth")
for r in a.itertuples():
    if r.ta_pct in (0, 15, 30, 45, 70):
        P(f"  {r.ta_pct:>3}%  {r.qwk:.3f}  {r.qwk_random:.3f}  {r.qwk_truth:.3f}")
P(f"  human (rater_2 vs rater_1) = {human:.3f}; target human-0.10 = {human-0.10:.3f}")
first = lambda col: int(a[a[col] >= human - 0.10].ta_pct.min())
P(f"  first TA% reaching human-0.10: suspicion {first('qwk')}%, random {first('qwk_random')}%")
P(f"  first TA% reaching human: suspicion {first_h if (first_h:=int(a[a.qwk>=human].ta_pct.min())) else ''}%, random {int(a[a.qwk_random>=human].ta_pct.min())}%")
P("\n[guarantee mode, alpha=0.10, n_cal=100, R=100] dataset budget ta_load qwk[lo,hi] qwk_truth random random_truth auto opus viol cost100 queue enrich ta_only ta_only_truth")
for r in g.itertuples():
    P(f"  {r.dataset:<12} {r.budget:.2f} {r.ta_load:.3f} {r.qwk:.3f}[{r.lo:.2f},{r.hi:.2f}] {r.qwk_truth:.3f} {r.random_same_load:.3f} {r.random_truth:.3f} "
      f"{r.auto:.3f} {r.opus:.3f} {r.viol:.2f} {r.cost100:.2f} {r.queue:.3f} {r.enrich} {r.ta_only:.3f} {r.ta_only_truth:.3f}")
(A / "showcase_numbers_v1.txt").write_text("\n".join(out) + "\n")

# ---- F2 ----
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
x = ax[0]
x.plot(a.ta_pct, a.qwk, "-o", ms=3, color="#1f5fa8", label="TA reviews in suspicion order")
x.plot(a.ta_pct, a.qwk_random, "-o", ms=3, color="#9a9a9a", label="TA reviews random answers")
x.axhline(human, ls="--", color="#c0392b", lw=1); x.text(1, human + 0.006, f"second TA grades everything ({human:.3f})", color="#c0392b", fontsize=8)
x.axhline(human - 0.10, ls=":", color="#555", lw=1); x.text(48, human - 0.10 - 0.014, f"success floor: human - 0.10 ({human-0.10:.3f})", color="#555", fontsize=8)
x.set_xlabel("share of answers a TA reads (%)"); x.set_ylabel("QWK vs official scores")
x.set_title("(a) ASAP, priority mode: where the TA looks matters", fontsize=10)
x.set_ylim(0.72, 1.0); x.legend(fontsize=8, loc="lower right"); x.grid(alpha=0.3)

y = ax[1]
rows = []
for ds, lab in [("asap", "ASAP"), ("mohler", "Mohler"), ("powergrading", "Powergrading")]:
    r = g[(g.dataset == ds) & (g.budget == (0.05 if ds == "asap" else 0.0))].iloc[0]
    rows.append((lab, r))
import numpy as np
idx = np.arange(len(rows)); w = 0.26
y.bar(idx - w, [r.ta_only_truth for _, r in rows], w, color="#c0392b", alpha=0.8, label="second TA grades 100%")
y.bar(idx, [r.qwk_truth for _, r in rows], w, color="#1f5fa8", label="GradePilot workflow")
y.bar(idx + w, [r.random_truth for _, r in rows], w, color="#9a9a9a", label="same TA load, random answers")
for i, (_, r) in enumerate(rows):
    y.text(i, r.qwk_truth + 0.008, f"TA {r.ta_load*100:.1f}%", ha="center", fontsize=8, color="#1f5fa8")
y.set_xticks(idx); y.set_xticklabels([l for l, _ in rows])
y.set_ylim(0.6, 0.92); y.set_ylabel("QWK vs independent truth (humans only)")
y.set_title("(b) guarantee mode: accuracy with a fraction of TA reading", fontsize=10)
y.legend(fontsize=8, loc="upper left"); y.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "f2_ta_load_vs_qwk.png", dpi=160)
print((A / "showcase_numbers_v1.txt").read_text())

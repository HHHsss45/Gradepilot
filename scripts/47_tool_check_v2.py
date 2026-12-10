"""[v2: compares the tool (new TA order, step 15) with wf_guarantee_v2]
Step 14 check: does the workflow tool (gradepilot/gradepilot.py) reproduce the evaluated design (scripts/46_v2)?
Runs `simulate` (guarantee mode, gpt + Jev, alpha 0.10) with 20 calibration seeds per dataset and budget, compares the mean
final QWK and TA share with wf_guarantee_v2.csv (path i, 100 draws). Small differences are expected: the tool's answer list
includes the one ASAP answer whose opus reply failed to parse (kept with the cheap score) and the draws differ.
Output: data/analysis/tool_check_v2.txt"""
import sys, json, subprocess, tempfile, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/tool_check_v2.txt"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
W = pd.read_csv(ROOT / "data/analysis/wf_guarantee_v2.csv"); lines = ["tool (20 seeds) vs evaluation (46, 100 draws), guarantee mode, gpt + Jev, path i"]
for ds in ["asap", "mohler", "powergrading"]:
    for b in [0.0, 0.10]:
        q, t = [], []
        for seed in range(1, 21):
            with tempfile.TemporaryDirectory() as d:
                subprocess.run([sys.executable, str(ROOT / "gradepilot/gradepilot.py"), "simulate", "--dataset", ds, "--mode", "guarantee", "--budget", str(b), "--seed", str(seed), "--out", d],
                               check=True, capture_output=True)
                e = json.loads((Path(d) / "evaluation.json").read_text()); q.append(e["qwk_final"]); t.append(e["ta_share"])
        w = W[(W.dataset == ds) & (W.model == "gpt") & (W.signal == "jev") & (W.budget == b) & (W.path == "i_as_is")].iloc[0]
        lines.append(f"{ds:12s} budget={b:.2f} | tool qwk mean {np.mean(q):.3f} (sd {np.std(q):.3f}), TA share {np.mean(t):.3f} | evaluation qwk {w.qwk:.3f}, TA share {w.ta_load:.3f} | diff {np.mean(q) - w.qwk:+.3f}")
OUT.write_text("\n".join(lines) + "\n"); print("\n".join(lines))

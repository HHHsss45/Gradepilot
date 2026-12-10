"""Few-shot A+B: union of examples_A_v1 (official anchors + rater notes) and examples_B_v2 (ASAP data examples).
Order within each question: by score level; within a level A examples first, then B. Output: data/fewshot/examples_AB_v1.csv"""
import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; F = ROOT / "data" / "fewshot"; OUT = F / "examples_AB_v1.csv"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
a = pd.read_csv(F / "examples_A_v1.csv"); a["source"] = "A"; a["id"] = a.anchor_id
b = pd.read_csv(F / "examples_B_v2.csv"); b["source"] = "B"; b["id"] = b.answer_id; b["note"] = ""
ab = pd.concat([a, b])[["question_id", "source", "id", "score", "answer", "note"]]
ab = ab.sort_values(["question_id", "score", "source"], kind="stable")
ab.to_csv(OUT, index=False, encoding="utf-8-sig"); print(ab.groupby(["question_id", "source"]).size().unstack().to_string(), "\n->", OUT)

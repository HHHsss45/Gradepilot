"""Step 6-2 (few-shot A): official ASAP anchor papers (data/raw/1. ASAP-SAS/Training_Materials).
Student responses are scanned handwriting -> transcribed manually by Claude, keeping the student's
spelling/grammar as written (ASAP transcription guideline). Degree sign written as (DEG) and Set 10 color choice as
'<color> :: <text>' to match the ASAP data format. Selection rule: first 2 responses per score level in document order.
Rater notes ('note') = the anchor paper's scoring annotation (Set 1, 10: PDF text layer; Set 3: transcribed from image).
Output: data/fewshot/examples_A_v1.csv (refuses to overwrite). Record of sources/uncertain readings: docs/anchor_transcription_A_v1.md"""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "fewshot" / "examples_A_v1.csv"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
# The anchor transcriptions themselves are licensed ASAP material and are NOT in this repository.
# To run this script, transcribe the anchor papers in data/raw/1. ASAP-SAS/Training_Materials into the same JSON list
# of [question_id, anchor_id, score, answer, note] (selection rule in the docstring above).
import json
SRC = ROOT / "data" / "private" / "asap_anchor_rows_A_v1.json"
if not SRC.exists(): sys.exit(f"STOP: {SRC} not found (licensed ASAP anchor transcriptions are not redistributed)")
rows = [tuple(r) for r in json.loads(SRC.read_text(encoding="utf-8"))]
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["question_id", "anchor_id", "score", "answer", "note"])
    for r in sorted(rows, key=lambda r: (r[0], r[2])): w.writerow(r)
print(len(rows), "examples ->", OUT)

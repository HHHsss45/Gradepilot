"""Data-quality review, final step: merge mechanical candidates + Claude pass 1 + pass 2 into
  data/quality/quality_review_v1.xlsx  (for the team to read and decide; column reviewer_decision is empty)
  data/quality/quality_flags_v1.csv    (ALL answers of the 3 datasets with flag columns, for R/pandas)
Final Claude label = pass 2 if the item went to pass 2 (pass-1 'U'), else pass 1.
Types: TR = transcription cut / no content, RE = clear grading error, RJ = debatable grading judgement (lenient/strict)."""
import sys, pandas as pd
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
ROOT = Path(__file__).resolve().parent.parent; Q = ROOT / "data" / "quality"
X, CSV = Q / "quality_review_v1.xlsx", Q / "quality_flags_v1.csv"
for p in (X, CSV):
    if p.exists(): sys.exit(f"STOP: {p} exists")
c = pd.read_csv(Q / "candidates_v1.csv", encoding="utf-8-sig")
p1 = pd.read_csv(Q / "review_pass1_claude.csv").rename(columns={"label": "pass1_label", "type": "pass1_type", "reason": "pass1_reason"})
p2 = pd.read_csv(Q / "review_pass2_claude.csv").rename(columns={"label2": "pass2_label", "type2": "pass2_type", "reason2": "pass2_reason"})
m = c.merge(p1, on="answer_id", how="left").merge(p2, on="answer_id", how="left")
assert m.pass1_label.notna().all()
m["final_label"] = m.pass2_label.fillna(m.pass1_label)
m["final_type"] = m.pass2_type.where(m.pass2_label.notna(), m.pass1_type).fillna("")
NAMES = {"N": "not_error", "E": "error", "U": "unsure"}
for col in ["pass1_label", "pass2_label", "final_label"]: m[col + "_name"] = m[col].map(NAMES)
m["reviewer_decision"] = ""; m["reviewer_note"] = ""
order = {"E": 0, "N": 1}
m = m.sort_values(["final_label", "dataset", "question_id"], key=lambda s: s.map(order) if s.name == "final_label" else s)
cols = ["dataset", "question_id", "answer_id", "rules", "score_max", "rater_1", "rater_2", "rater_3", "gold", "words", "answer",
        "final_label_name", "final_type", "pass1_label_name", "pass1_type", "pass1_reason", "pass2_label_name", "pass2_type", "pass2_reason",
        "reviewer_decision", "reviewer_note"]
review = m[cols]
# ---- full-dataset flags (for analysis) ----
a = pd.read_csv(ROOT / "data" / "processed" / "answers.csv", encoding="utf-8-sig")[["dataset", "question_id", "answer_id", "score_max", "rater_1", "rater_2", "rater_3", "gold"]]
f = a.merge(m[["answer_id", "rules", "final_label", "final_type"]], on="answer_id", how="left")
f["qc_candidate"] = f.rules.notna(); f["qc_rules"] = f.rules.fillna("")
f["qc_claude_label"] = f.final_label.fillna("not_candidate"); f["qc_claude_type"] = f.final_type.fillna("")
f["qc_flag_claude_E"] = f.final_label.eq("E"); f["qc_flag_reviewer"] = ""   # fill after the team decides
f = f.drop(columns=["rules", "final_label", "final_type"]); f.to_csv(CSV, index=False, encoding="utf-8-sig")
# ---- summaries ----
tot = a.groupby("dataset").size().rename("all_answers")
s1 = m.groupby(["dataset", "final_label_name"]).size().unstack(fill_value=0)
s1 = pd.concat([tot, m.groupby("dataset").size().rename("candidates"), s1], axis=1).fillna(0).astype(int)
s1["error_rate_of_all"] = (s1["error"] / s1.all_answers).map("{:.2%}".format); s1 = s1.reset_index()
s2 = m[m.final_label == "E"].groupby(["dataset", "final_type"]).size().unstack(fill_value=0).reset_index()
s3 = pd.concat([a.groupby("question_id").size().rename("all_answers"),
                m.groupby("question_id").size().rename("candidates"),
                m[m.final_label == "E"].groupby("question_id").size().rename("error"),
                m[(m.final_label == "E") & (m.final_type == "TR")].groupby("question_id").size().rename("error_TR"),
                m[(m.final_label == "E") & (m.final_type == "RE")].groupby("question_id").size().rename("error_RE"),
                m[(m.final_label == "E") & (m.final_type == "RJ")].groupby("question_id").size().rename("error_RJ")], axis=1).fillna(0).astype(int)
s3 = s3[s3.candidates > 0].reset_index().rename(columns={"index": "question_id"})
s3.insert(0, "dataset", s3.question_id.str.split("_").str[0])
s3["error_rate"] = (s3["error"] / s3.all_answers).map("{:.1%}".format)
readme = [
 ["GradePilot data quality review v1", ""],
 ["Purpose", "Find answers whose human score does not match the visible answer text (cut-off transcription, grading errors), so that experiment results can be compared both 'with' and 'without' them. Answers are flagged only, not deleted from the data."],
 ["Material used for decisions", "Question, rubric / model answer / list of accepted answers, the answer and the human scores only. AI grading results were not looked at."],
 ["Step 1: mechanical candidates (rules column)", "T = score > 0 but the answer ends in a connective (because, and, to ...) with no punctuation / S = at least 50% of the maximum score but in the bottom 10% of length among answers with the same question and score (Powergrading excluded) / D = large rater disagreement (ASAP |r1-r2| >= 2, Mohler difference >= 60% of the maximum score, Powergrading judge 1 differs from the other two)"],
 ["Step 2: Claude pass 1", "All 1,552 candidates were read and classified as not_error / error / unsure"],
 ["Step 3: Claude pass 2", "Only 'unsure' items were re-judged with detailed criteria. ASAP: error if no reasonable reading of the rubric supports the human score. Mohler: correct / partial / wrong against the model answer -> error if outside the plausible range (correct 60-100%, partial 20-80%, wrong 0-40%). Powergrading: whether the meaning matches the official list of accepted answers."],
 ["final_label_name", "Pass 2 result if there is one, otherwise pass 1"],
 ["final_type", "TR = cut-off transcription / no content; RE = clear grading error; RJ = difference in judgment (lenient or strict). RJ items may reflect grading practice even when labeled 'error', so analyzing them separately is recommended"],
 ["gold column", "The correct score in the experiments = rater 1 (ASAP Score1, Mohler TA, Powergrading judge 1)"],
 ["reviewer_decision", "Entered by the team: exclude / keep / hold (dropdown). To be carried into qc_flag_reviewer in quality_flags_v1.csv afterwards"],
 ["Caution", "Claude's decisions are an LLM's judgment and may lean the same way as the grading models -> the team makes the final decision. Many Mohler RJ errors reflect the TA's consistent leniency."],
 ["File for analysis", "data/quality/quality_flags_v1.csv: all answers of the three datasets (26,296 rows) with columns qc_candidate, qc_rules, qc_claude_label, qc_claude_type, qc_flag_claude_E, qc_flag_reviewer"],
]
wb = Workbook(); ws = wb.active; ws.title = "README"
for r in readme: ws.append(r)
ws["A1"].font = Font(bold=True, size=13); ws.column_dimensions["A"].width = 30; ws.column_dimensions["B"].width = 120
for row in ws.iter_rows(min_row=2):
    row[0].font = Font(bold=True); row[1].alignment = Alignment(wrap_text=True, vertical="top")
def sheet(name, df, widths=None):
    w = wb.create_sheet(name); w.append(list(df.columns))
    for r in df.itertuples(index=False): w.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in r])
    for cell in w[1]: cell.font = Font(bold=True, color="FFFFFF"); cell.fill = PatternFill("solid", fgColor="3B5B7A")
    w.freeze_panes = "A2"; w.auto_filter.ref = w.dimensions
    for i, col in enumerate(df.columns, 1): w.column_dimensions[get_column_letter(i)].width = (widths or {}).get(col, 14)
    return w
W = {"answer_id": 22, "answer": 70, "pass1_reason": 50, "pass2_reason": 50, "question_id": 16, "reviewer_note": 30, "final_label_name": 11}
wr = sheet("review", review, W)
for row in wr.iter_rows(min_row=2):
    for cell in row: cell.alignment = Alignment(wrap_text=True, vertical="top")
    lab = row[cols.index("final_label_name")]
    lab.fill = PatternFill("solid", fgColor={"error": "F8D7DA", "not_error": "E2EFDA"}.get(lab.value, "FFF3CD"))
dv = DataValidation(type="list", formula1='"exclude,keep,hold"', allow_blank=True)
wr.add_data_validation(dv); colL = get_column_letter(cols.index("reviewer_decision") + 1); dv.add(f"{colL}2:{colL}{len(review)+1}")
sheet("summary_dataset", s1, {"dataset": 14}); sheet("summary_error_type", s2); sheet("summary_question", s3, {"question_id": 18})
wb.save(X)
print("review rows", len(review)); print(s1.to_string(index=False)); print(s2.to_string(index=False)); print("->", X, CSV)

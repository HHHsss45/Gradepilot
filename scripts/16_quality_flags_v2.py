"""Quality flags v2 (team decision):
  - Transcription errors (ASAP, Claude final label E, type TR) -> EXCLUDED from analysis data and from sampling pools.
    Mohler/Powergrading answers were typed by respondents (no transcription), so their 'TR' items are re-typed as RE (kept).
  - Human grading problems (RE, RJ) and large rater disagreement -> KEPT in analysis, flagged for separate statistics
    and later qualitative analysis (cases where AI might grade better than the human gold).
Outputs (refuse to overwrite): data/quality/quality_flags_v2.csv (all 26,296 answers), data/quality/exclude_transcription_v1.csv"""
import sys, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; Q = ROOT / "data" / "quality"
OUT, EXC = Q / "quality_flags_v2.csv", Q / "exclude_transcription_v1.csv"
for p in (OUT, EXC):
    if p.exists() and not __import__("os").environ.get("FORCE"): sys.exit(f"STOP: {p} exists (set FORCE=1 to rebuild)")
f = pd.read_csv(Q / "quality_flags_v1.csv", encoding="utf-8-sig")
c = pd.read_csv(Q / "candidates_v1.csv", encoding="utf-8-sig")[["answer_id", "answer", "words"]]
p1 = pd.read_csv(Q / "review_pass1_claude.csv"); p2 = pd.read_csv(Q / "review_pass2_claude.csv")
reason = p2.set_index("answer_id").reason2.combine_first(p1.set_index("answer_id").reason)
typ = f.qc_claude_type.fillna("")
typ = typ.where(~((f.dataset != "asap") & (typ == "TR")), "RE")               # no transcription outside ASAP
f["qc_claude_type"] = typ
# Not visibly cut (complete sentences) -> treat as human grading issue (kept), per the team's criterion "visibly cut but high score"
NOT_VISIBLY_CUT = {"asap_821": "complete sentence (one piece of information, scored 2)", "asap_3252": "complete sentence (no improvement suggested, scored 3)", "asap_438": "nearly complete sentence (one piece of information, scored 2)"}
typ = typ.where(~f.answer_id.isin(NOT_VISIBLY_CUT), "RE"); f["qc_claude_type"] = typ
f["qc_exclude_transcription"] = (f.dataset == "asap") & (f.qc_claude_label == "E") & (typ == "TR")
f["qc_human_issue"] = typ.where((f.qc_claude_label == "E") & ~f.qc_exclude_transcription, "")   # RE / RJ / ""
d = (f.rater_1 - f.rater_2).abs()
f["qc_rater_disagree"] = d > 0                                                   # any rater_1 vs rater_2 difference
f["qc_large_disagree"] = f.qc_rules.fillna("").str.contains("D")                 # rule D (large disagreement)
f = f.drop(columns=[c for c in f.columns if c.startswith("qc_flag_") and c != "qc_flag_claude_E"])   # drop the manual-decision column
f.to_csv(OUT, index=False, encoding="utf-8-sig")
e = f[f.qc_exclude_transcription].merge(c, on="answer_id")
e["reason"] = e.answer_id.map(reason)
e[["dataset", "question_id", "answer_id", "gold", "rater_2", "words", "answer", "reason"]].to_csv(EXC, index=False, encoding="utf-8-sig")
print("excluded (transcription):", len(e), e.question_id.value_counts().to_dict())
print("human issue kept:", f.groupby("dataset").qc_human_issue.value_counts().unstack(fill_value=0).drop(columns="", errors="ignore").to_dict())
print("large disagreement kept:", f[~f.qc_exclude_transcription].groupby("dataset").qc_large_disagree.sum().to_dict())
print("any rater disagreement:", f[~f.qc_exclude_transcription].groupby("dataset").qc_rater_disagree.mean().round(3).to_dict())

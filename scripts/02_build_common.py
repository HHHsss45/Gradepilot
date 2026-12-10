"""Convert ASAP-SAS, Mohler and Powergrading into one common table (one row per answer).

Inputs : data/raw/...   (never modified)
Outputs: data/processed/answers.parquet, answers.csv        - one row per answer (no question text)
         data/processed/questions.parquet, questions.csv    - one row per question (question, reference, scale)
         data/processed/question_summary.csv                - one row per question (human baseline)
         data/processed/asap_items.csv                      - ASAP item metadata per set
         data/processed/<1. ASAP-SAS | 2. Mohler | 3. Powergrading>/  - the same files split by dataset
Join answers to questions on question_id.
Rules
- ASAP   : train_rel_2.tsv only (17,043 rows; scored training data). gold = Score1 (official final score).
           question = prompt text (incl. reading passage); reference = rubric text, from Data Set #N--ReadMeFirst.docx.
- Mohler : open-ended split only (2,273 rows; closed-ended ignored, as by the authors).
           score_max = 5 for E01-E10, 10 for E11-E12 (rater columns kept on their native scale).
           gold = grader 1 (course TA). flag 'half_point' if a rater gave a non-integer score.
- Powergrading: 698-respondent file, rows graded by all three judges only (G = 1 correct / 0 incorrect / -1 not graded).
           reference = list of accepted answers from the answer key. gold = G1; gold_majority = majority of 3.
"""
import json, html, re, zipfile
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
COLS = ["dataset", "question_id", "answer_id", "question", "reference", "answer",
        "score_min", "score_max", "n_raters", "rater_1", "rater_2", "rater_3",
        "gold", "gold_majority", "flags"]

def docx_text(p):
    x = zipfile.ZipFile(p).read("word/document.xml").decode("utf8")
    x = re.sub(r"<w:drawing>.*?</w:drawing>|<w:pict>.*?</w:pict>", "\n[[FIGURE]]\n", x, flags=re.S)  # keep figure position
    x = re.sub(r"</w:p>", "\n", x).replace("<w:tab/>", "\t")
    return html.unescape(re.sub(r"<[^>]+>", "", x))

# Figures in the ASAP description documents, transcribed by hand from the embedded images
# (data/raw/1. ASAP-SAS/Data_Set_Descriptions/_images). Inserted where the figure appears.
# The transcriptions themselves are licensed ASAP material and are NOT in this repository.
# To use your own transcriptions, put them in data/private/asap_figure_transcriptions_v1.json.
# Without it each figure becomes a placeholder: the pipeline still runs, but question texts (and so LLM prompts)
# differ slightly from the ones used in the project.
_FIG = ROOT / "data" / "private" / "asap_figure_transcriptions_v1.json"
if _FIG.exists():
    FIGURES = {int(k): v for k, v in json.loads(_FIG.read_text(encoding="utf-8")).items()}
else:
    print(f"NOTE: {_FIG} not found -> figure placeholders inserted")
    FIGURES = {n: ["[Figure not transcribed: see data/raw/1. ASAP-SAS/Data_Set_Descriptions]"] * c for n, c in {3: 1, 10: 2}.items()}
FIGURES[4] = FIGURES[3]  # Set 4 uses the same reading passage and the same map image

def fill_figures(lines, n):
    figs = list(FIGURES.get(n, []))
    out = []
    for l in lines:
        if l == "[[FIGURE]]":
            assert figs, f"Set {n}: more figures in document than transcriptions"
            out.append(figs.pop(0))
        else:
            out.append(l)
    assert not figs, f"Set {n}: transcription not placed"
    return out

# ---------------- ASAP-SAS ----------------
asap_dir = RAW / "1. ASAP-SAS"
items = []
RUBRIC_START = re.compile(r"^(Scoring Rubric|Rubric for|Reading for Information Scoring)")
for n in range(1, 11):
    p = asap_dir / "Data_Set_Descriptions" / f"Data Set #{n}--ReadMeFirst.docx"
    lines = fill_figures([l.strip() for l in docx_text(p).split("\n") if l.strip()], n)
    meta = dict(zip(lines[1:19:2], lines[2:19:2]))            # 'Grade level:' -> '10', ...
    start = next(i for i, l in enumerate(lines) if l.startswith(("Prompt", "Reading Passage")))
    cut = next(i for i, l in enumerate(lines) if i > start and RUBRIC_START.match(l))
    has_img = n in FIGURES  # figures exist only in sets 3, 4, 10 (transcribed above)
    items.append(dict(set=n, title=lines[start], grade=meta.get("Grade level:"), subject=meta.get("Subject:"),
                      rubric_range=meta.get("Rubric range:"), question="\n".join(lines[start:cut]),
                      reference="\n".join(lines[cut:]), doc_has_images=has_img))
items = pd.DataFrame(items)
items.to_csv(OUT / "asap_items.csv", index=False, encoding="utf-8-sig")

a = pd.read_csv(asap_dir / "train_rel_2.tsv", sep="\t").merge(items, left_on="EssaySet", right_on="set")
asap = pd.DataFrame({
    "dataset": "asap",
    "question_id": "asap_" + a.EssaySet.astype(str),
    "answer_id": "asap_" + a.Id.astype(str),
    "question": a.question, "reference": a.reference, "answer": a.EssayText.astype(str),
    "score_min": 0, "score_max": a.rubric_range.str.split("-").str[-1].str.strip().astype(int),
    "n_raters": 2, "rater_1": a.Score1.astype(float), "rater_2": a.Score2.astype(float), "rater_3": np.nan,
    "gold": a.Score1.astype(float), "gold_majority": np.nan,
    "flags": np.where(a.doc_has_images, "question_has_images", ""),  # question-level flag, moved to questions table
})

# ---------------- Mohler ----------------
m = pd.read_parquet(RAW / "2. Mohler" / "raw-oe-00001.parquet")
ex = m.id.str.split(".").str[0]
half = (m.score_grader_1 % 1 != 0) | (m.score_grader_2 % 1 != 0)
mohler = pd.DataFrame({
    "dataset": "mohler",
    "question_id": "mohler_" + m.id.str.rsplit(".", n=1).str[0],
    "answer_id": "mohler_" + m.id,
    "question": m.question, "reference": m.instructor_answer, "answer": m.student_answer,
    "score_min": 0, "score_max": np.where(ex.isin(["E11", "E12"]), 10, 5),
    "n_raters": 2, "rater_1": m.score_grader_1.astype(float), "rater_2": m.score_grader_2.astype(float), "rater_3": np.nan,
    "gold": m.score_grader_1.astype(float), "gold_majority": np.nan,
    "flags": np.where(half, "half_point", ""),
})
assert (mohler.rater_1 <= mohler.score_max).all() and (mohler.rater_2 <= mohler.score_max).all()

# ---------------- Powergrading ----------------
pg_dir = RAW / "3. Powergrading"
key = pd.DataFrame([l.rstrip("\n").split("\t") for l in
                    open(pg_dir / "questions_answer_key.tsv", encoding="utf-8", errors="replace").readlines()[1:]])
key = pd.DataFrame({"Q#": key[0].astype(int), "question": key[1],
                    "reference": key.iloc[:, 2:].apply(lambda r: " | ".join(x for x in r if x), axis=1)})
p = pd.read_csv(pg_dir / "studentanswers_grades_698.tsv", sep="\t")
n_all = len(p)
p = p[(p[["G1", "G2", "G3"]] != -1).all(axis=1)].merge(key, on="Q#")
maj = (p[["G1", "G2", "G3"]].sum(axis=1) >= 2).astype(float)
pg = pd.DataFrame({
    "dataset": "powergrading",
    "question_id": "pg_" + p["Q#"].astype(str),
    "answer_id": "pg_" + p["Q#"].astype(str) + "_" + p.student,
    "question": p.question, "reference": "Accepted answers: " + p.reference, "answer": p.answer.astype(str),
    "score_min": 0, "score_max": 1,
    "n_raters": 3, "rater_1": p.G1.astype(float), "rater_2": p.G2.astype(float), "rater_3": p.G3.astype(float),
    "gold": p.G1.astype(float), "gold_majority": maj,
    "flags": "",
})

common = pd.concat([asap, mohler, pg], ignore_index=True)[COLS]
assert common.answer_id.is_unique
QCOLS = ["dataset", "question_id", "question", "reference", "score_min", "score_max"]
questions = common[QCOLS].drop_duplicates()
assert questions.question_id.is_unique, "question text/reference must be constant within a question"
questions = questions.merge(common.groupby("question_id").size().rename("n_answers").reset_index(), on="question_id")
questions["figure_transcribed"] = questions.question_id.isin(common.loc[common["flags"] == "question_has_images", "question_id"])
answers = common.drop(columns=["question", "reference"])
answers["flags"] = answers["flags"].replace("question_has_images", "")
for name, df in [("answers", answers), ("questions", questions)]:
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
for old in ["common.parquet", "common.csv"]:
    if (OUT / old).exists(): (OUT / old).rename(OUT / f"_obsolete_{old}")

# ---------------- per-question human baseline ----------------
def qwk(x, y, lo, hi):
    """Quadratic weighted kappa on the question's own scale (values rounded to the nearest 0.5)."""
    cats = np.arange(lo, hi + 0.5, 0.5); k = len(cats)
    xi = np.searchsorted(cats, np.round(np.asarray(x) * 2) / 2); yi = np.searchsorted(cats, np.round(np.asarray(y) * 2) / 2)
    O = np.zeros((k, k)); np.add.at(O, (xi, yi), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    return np.nan if den == 0 else 1 - (W * O).sum() / den

rows = []
for (ds, q), g in common.groupby(["dataset", "question_id"], sort=False):
    lo, hi = g.score_min.iloc[0], g.score_max.iloc[0]
    r = dict(dataset=ds, question_id=q, n=len(g), score_max=hi,
             gold_mean=round(g.gold.mean(), 3), rater2_mean=round(g.rater_2.mean(), 3),
             exact_r1_r2=round((g.rater_1 == g.rater_2).mean(), 3),
             qwk_r1_r2=round(qwk(g.rater_1, g.rater_2, lo, hi), 3))
    if ds == "powergrading":
        r["exact_r1_r3"] = round((g.rater_1 == g.rater_3).mean(), 3)
        r["qwk_r1_r3"] = round(qwk(g.rater_1, g.rater_3, lo, hi), 3)
        r["all3_agree"] = round(((g.rater_1 == g.rater_2) & (g.rater_2 == g.rater_3)).mean(), 3)
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "question_summary.csv", index=False, encoding="utf-8-sig")

# ---------------- per-dataset folders (same files, split by dataset) ----------------
SUBDIRS = {"asap": "1. ASAP-SAS", "mohler": "2. Mohler", "powergrading": "3. Powergrading"}
for ds, sub in SUBDIRS.items():
    d = OUT / sub; d.mkdir(exist_ok=True)
    for name, df in [("answers", answers), ("questions", questions)]:
        part = df[df.dataset == ds]
        part.to_parquet(d / f"{name}.parquet", index=False)
        part.to_csv(d / f"{name}.csv", index=False, encoding="utf-8-sig")
    summary[summary.dataset == ds].dropna(axis=1, how="all").to_csv(d / "question_summary.csv", index=False, encoding="utf-8-sig")
    if ds == "asap":
        items.to_csv(d / "asap_items.csv", index=False, encoding="utf-8-sig")

# ---------------- report ----------------
print("rows by dataset:", common.dataset.value_counts().to_dict(), "| total:", len(common))
print("questions by dataset:", common.groupby("dataset").question_id.nunique().to_dict())
print("powergrading kept", len(pg), "of", n_all, "rows (graded by all 3 judges)")
print("answer flags:", answers["flags"].replace("", "-").value_counts().to_dict(), "| questions with transcribed figures:", questions.loc[questions.figure_transcribed, "question_id"].tolist())
print("missing text:", {c: int(common[c].isna().sum() + (common[c].astype(str).str.strip() == "").sum()) for c in ["question", "reference", "answer"]})
print("\nASAP items:\n", items[["set", "title", "subject", "grade", "rubric_range", "doc_has_images"]].to_string(index=False))
print("\nper-dataset summary of per-question human QWK (rater1 vs rater2):")
print(summary.groupby("dataset").qwk_r1_r2.describe()[["count", "mean", "min", "25%", "50%", "75%", "max"]].round(3).to_string())

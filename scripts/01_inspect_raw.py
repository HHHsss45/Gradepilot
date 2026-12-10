"""Inspect the three raw datasets: structure, score scales, human-human agreement."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "data" / "raw"

def qwk(a, b):
    a = np.asarray(a); b = np.asarray(b)
    cats = np.union1d(a, b); k = len(cats)
    if k < 2: return np.nan
    idx = {c: i for i, c in enumerate(cats)}
    O = np.zeros((k, k))
    for x, y in zip(a, b): O[idx[x], idx[y]] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()

print("========== ASAP-SAS ==========")
tr = pd.read_csv(R / "1. ASAP-SAS/train_rel_2.tsv", sep="\t")
te = pd.read_csv(R / "1. ASAP-SAS/public_leaderboard_rel_2.tsv", sep="\t")
print("train cols:", list(tr.columns), "rows:", len(tr), "| leaderboard cols:", list(te.columns), "rows:", len(te))
rows = []
for s, g in tr.groupby("EssaySet"):
    dist = g.Score1.value_counts(normalize=True).sort_index().mul(100).round(0).astype(int)
    rows.append(dict(set=s, n=len(g), range=f"{g.Score1.min()}-{g.Score1.max()}",
                     score1_pct="/".join(map(str, dist)),
                     exact=round((g.Score1 == g.Score2).mean(), 3),
                     qwk=round(qwk(g.Score1, g.Score2), 3),
                     mean1=round(g.Score1.mean(), 2), mean2=round(g.Score2.mean(), 2),
                     med_words=int(g.EssayText.astype(str).str.split().str.len().median())))
print(pd.DataFrame(rows).to_string(index=False))
print("overall exact:", round((tr.Score1 == tr.Score2).mean(), 3))

print("\n========== Mohler (raw, open-ended) ==========")
m = pd.read_parquet(R / "2. Mohler/raw-oe-00001.parquet")
print("cols:", list(m.columns), "rows:", len(m))
m["ex"] = m.id.str.split(".").str[0]; m["q"] = m.id.str.rsplit(".", n=1).str[0]
print("questions:", m.q.nunique())
print("max score by exercise (g1/g2):")
print(m.groupby("ex")[["score_grader_1", "score_grader_2", "score_avg"]].max().T.to_string())
print("non-integer g1:", (m.score_grader_1 % 1 != 0).sum(), "| non-integer g2:", (m.score_grader_2 % 1 != 0).sum())
for name, sub in [("all", m), ("E01-E10 (0-5)", m[~m.ex.isin(["E11", "E12"])]), ("E11-E12", m[m.ex.isin(["E11", "E12"])])]:
    g1, g2 = sub.score_grader_1, sub.score_grader_2
    print(f"{name:14s} n={len(sub):4d} exact={np.mean(g1==g2):.3f} within1={np.mean(abs(g1-g2)<=1):.3f} "
          f"qwk={qwk(g1,g2):.3f} pearson={np.corrcoef(g1,g2)[0,1]:.3f} mean g1={g1.mean():.2f} g2={g2.mean():.2f} "
          f"g1>g2 among disagreements={np.mean((g1>g2)[g1!=g2]):.3f}")
print("g1 value counts:", m.score_grader_1.value_counts().sort_index().to_dict())
print("g2 value counts:", m.score_grader_2.value_counts().sort_index().to_dict())

print("\n========== Powergrading ==========")
qk = pd.DataFrame([l.rstrip("\n").split("\t", 2) for l in open(R / "3. Powergrading/questions_answer_key.tsv", encoding="utf-8", errors="replace").readlines()[1:]], columns=["Q#", "Question", "Answers"])
for f in ["studentanswers_grades_698.tsv", "studentanswers_grades_100.tsv"]:
    p = pd.read_csv(R / "3. Powergrading" / f, sep="\t")
    print(f"--- {f}: rows={len(p)} students={p.student.nunique()} questions={sorted(p['Q#'].unique())}")
    for c in ["G1", "G2", "G3"]:
        print(f"  {c} values:", p[c].value_counts(dropna=False).to_dict())
    lab = p.dropna(subset=["G1", "G2", "G3"])
    lab = lab[(lab[["G1", "G2", "G3"]] != -1).all(1)]  # 1 = correct, 0 = incorrect, -1 = not graded
    if len(lab):
        print("  labeled rows:", len(lab), "questions:", sorted(lab['Q#'].unique()))
        for a, b in [("G1", "G2"), ("G1", "G3"), ("G2", "G3")]:
            print(f"  {a}-{b}: exact={np.mean(lab[a]==lab[b]):.3f} kappa={qwk(lab[a], lab[b]):.3f}")
        print("  all three agree:", round(((lab.G1 == lab.G2) & (lab.G2 == lab.G3)).mean(), 3),
              "| pct correct (G1):", round((lab.G1 == 1).mean(), 3))
        per_q = lab.groupby("Q#").apply(lambda g: pd.Series(dict(n=len(g), correct_G1=round((g.G1==1).mean(),2),
                    k12=round(qwk(g.G1, g.G2),3), all3=round(((g.G1==g.G2)&(g.G2==g.G3)).mean(),3))))
        print(per_q.to_string())
print("\nanswer key:\n", qk.to_string()[:1500])

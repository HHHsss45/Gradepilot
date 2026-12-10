"""Step 4 inputs: the few-shot arm of the follow-up study. For each condition, the k TA-graded answers of each question
become the ONLY few-shot examples (score = rater_1, the TA), and the remaining answers of that question are re-graded.
Selection: uncertainty (top P(error) by the combined classifier trained on the OTHER questions, model-specific, same as
scripts/31) or random (seed 1710, same for both models).
Conditions: asap_unc_k10, asap_unc_k20, asap_rnd_k10, mohler_unc_k5, mohler_rnd_k5.
Outputs: data/fewshot_k/<cond>_<model>_{examples,input}.csv (input rows = data/main/sample_v1.csv rows)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/fewshot_k"; OUT.mkdir(exist_ok=True)
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
SM = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig")
COND = {"asap_unc_k10": ("asap", "unc", 10), "asap_unc_k20": ("asap", "unc", 20), "asap_rnd_k10": ("asap", "rnd", 10),
        "mohler_unc_k5": ("mohler", "unc", 5), "mohler_rnd_k5": ("mohler", "rnd", 5)}
for m in ["haiku", "gpt"]:
    o = "gpt" if m == "haiku" else "haiku"
    cols = [f"conf_{m}", f"conf_{o}", "dis_hg", f"pos_extreme_{m}", f"s_{m}", "len_pct", "tfidf_pct", "emb_pct"]
    for cond, (ds, sel, k) in COND.items():
        f_ex, f_in = OUT / f"{cond}_{m}_examples.csv", OUT / f"{cond}_{m}_input.csv"
        if f_ex.exists() or f_in.exists(): sys.exit(f"STOP: {f_ex} exists")
        D = S[S.dataset == ds].dropna(subset=cols + [f"ai_{m}"]).reset_index(drop=True); D["err"] = (D[f"ai_{m}"] != D.gold).astype(int)
        rng = np.random.default_rng(1710); EX, IN = [], []
        for q in sorted(D.question_id.unique()):
            te = D[D.question_id == q].reset_index(drop=True); kk = min(k, len(te) - 1)
            if sel == "unc":
                tr = D[D.question_id != q]; sc = StandardScaler().fit(tr[cols]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(tr[cols]), tr.err)
                lab = np.argsort(-lr.predict_proba(sc.transform(te[cols]))[:, 1], kind="stable")[:kk]
            else:
                lab = rng.choice(len(te), kk, replace=False)
            ids = set(te.answer_id.iloc[lab])
            sub = SM[SM.answer_id.isin(ids)]
            EX.append(pd.DataFrame({"question_id": sub.question_id, "answer_id": sub.answer_id, "score": sub.gold, "answer": sub.answer, "source": f"TA_{cond}_{m}"}))
            IN.append(SM[(SM.question_id == q) & SM.answer_id.isin(te.answer_id) & ~SM.answer_id.isin(ids)])
        ex, inp = pd.concat(EX), pd.concat(IN)
        ex.to_csv(f_ex, index=False, encoding="utf-8-sig"); inp.to_csv(f_in, index=False, encoding="utf-8-sig")
        print(cond, m, "examples", len(ex), "to grade", len(inp))

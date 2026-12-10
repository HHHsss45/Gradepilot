"""Analysis 2: per-answer signals for the error predictor (no API calls).
Labels: err_<m> = AI score != gold (definition 1); err2_<m> = AI score matches no human rater (definition 2).
Signals (from the two first-stage models, haiku-5.5 and gpt-6-luna):
  conf_<m>          self-reported confidence (0-100)
  s_<m>             AI score / score_max
  dis_hg            |s_haiku - s_gpt| (disagreement between the two cheap models); dis_hg_any = scores differ
  pos_extreme_<m>   AI score at 0 or at max
  len_words, log_len, len_pct  answer length and its percentile within the question
  tfidf_sim         cosine(answer, reference) with a TF-IDF fitted per question (lexical overlap), and tfidf_pct (percentile
                    within the question, so the predictor can be applied to unseen questions)
  (embedding similarity is added later, if approved: API cost < $0.01)
Output: data/analysis/signals_v1.csv"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "data/analysis/signals_v1.csv"
if OUT.exists(): sys.exit(f"STOP: {OUT} exists")
S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig")
for k, t in {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna", "opus": "main_fsB_v1_claude-opus-5.5"}.items():
    g = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv")
    g = g.assign(ai=np.where(g.parse_ok == True, g.ai_score, np.nan), conf=np.where(g.parse_ok == True, g.confidence, np.nan))
    S = S.merge(g[["answer_id", "ai", "conf"]].rename(columns={"ai": f"ai_{k}", "conf": f"conf_{k}"}), on="answer_id", how="left")
for k in ["haiku", "gpt", "opus"]:
    S[f"err_{k}"] = np.where(S[f"ai_{k}"].notna(), (S[f"ai_{k}"] != S.gold).astype(float), np.nan)
    anyrater = (S[f"ai_{k}"] == S.rater_1) | (S[f"ai_{k}"] == S.rater_2) | (S[f"ai_{k}"] == S.rater_3)
    S[f"err2_{k}"] = np.where(S[f"ai_{k}"].notna(), (~anyrater).astype(float), np.nan)
    S[f"s_{k}"] = S[f"ai_{k}"] / S.score_max
    S[f"pos_extreme_{k}"] = np.where(S[f"ai_{k}"].notna(), ((S[f"ai_{k}"] == 0) | (S[f"ai_{k}"] == S.score_max)).astype(float), np.nan)
S["dis_hg"] = (S.s_haiku - S.s_gpt).abs(); S["dis_hg_any"] = np.where(S.dis_hg.notna(), (S.dis_hg > 0).astype(float), np.nan)
S["len_words"] = S.answer.fillna("").str.split().str.len(); S["log_len"] = np.log1p(S.len_words)
S["len_pct"] = S.groupby("question_id").len_words.rank(pct=True)
sims = pd.Series(index=S.index, dtype=float)
for qid, g in S.groupby("question_id"):
    ref = str(g.reference.iloc[0])
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(list(g.answer.fillna("")) + [ref])
    A = vec.transform(g.answer.fillna("")); R = vec.transform([ref])
    sims.loc[g.index] = (A @ R.T).toarray().ravel()   # rows are L2-normalised -> cosine
S["tfidf_sim"] = sims; S["tfidf_pct"] = S.groupby("question_id").tfidf_sim.rank(pct=True)
keep = ["dataset", "question_id", "answer_id", "score_max", "gold", "rater_2", "rater_3", "qc_human_issue", "qc_large_disagree", "qc_rater_disagree"] + \
       [c for c in S.columns if c.startswith(("ai_", "conf_", "err_", "err2_", "s_", "pos_extreme_"))] + ["dis_hg", "dis_hg_any", "len_words", "log_len", "len_pct", "tfidf_sim", "tfidf_pct"]
S[keep].to_csv(OUT, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(S.groupby("dataset")[["err_haiku", "err_gpt", "err2_haiku", "err2_gpt", "dis_hg_any"]].mean().round(3))
# quick univariate look: AUROC of each signal for err_haiku / err_gpt (higher signal -> more error; flip where needed)
def auc(x, y):
    m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]; p, n = x[y == 1], x[y == 0]
    return np.nan if len(p) == 0 or len(n) == 0 else ((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())
rows = []
for ds, D in S.groupby("dataset"):
    for m in ["haiku", "gpt"]:
        y = D[f"err_{m}"].values.astype(float)
        sig = {"low confidence": -D[f"conf_{m}"].values, "model disagreement": D.dis_hg.values, "not extreme score": -D[f"pos_extreme_{m}"].values,
               "length": D.log_len.values, "tfidf_sim (low)": -D.tfidf_sim.values}
        rows.append(dict(dataset=ds, model=m, err_rate=np.nanmean(y), **{k: auc(np.asarray(v, float), y) for k, v in sig.items()}))
print("\nUnivariate AUROC (0.5 = no signal):"); print(pd.DataFrame(rows).round(3).to_string(index=False))

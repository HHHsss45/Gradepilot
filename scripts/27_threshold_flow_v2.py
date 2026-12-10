"""[v2: copy of 27_threshold_flow.py with signals_v3 + opus_combined_v1 (opus ASAP 999 / Mohler 1,535 / PG 1,000); logic unchanged]
Threshold workflow (team design): cheap model grades -> P(cheap score correct) -> answers with P < tau go to opus or human.
Signals for P: jev_ok (Jev verifier, no training), self_raw (cheap model's verbalized confidence / 100),
self_recal (self confidence recalibrated with Platt scaling, question-grouped CV = needs labelled data).
For each tau: escalated share, predicted vs actual accuracy among auto-accepted answers (does tau mean what it says?),
final QWK when escalated answers get rater_2 (human, all answers) or opus (opus subset). No API calls.
Outputs: data/analysis/threshold_v2{.txt,.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/threshold_v2")
for s in [".txt", ".csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok"]], on="answer_id")
def qwk(x, y, hi):
    k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (np.asarray(x, int), np.asarray(y, int)), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
R = []
for ds, D0 in S.groupby("dataset"):
    hi = int(D0.score_max.max())
    for m in ["haiku", "gpt"]:
        D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"err_{m}", f"jev_{m}_ok"]).reset_index(drop=True)
        ok = 1 - D[f"err_{m}"].astype(int).values; g = D.question_id.values
        rec = np.zeros(len(D)); X = D[[f"conf_{m}"]].values / 100
        for tr, te in GroupKFold(min(10, len(np.unique(g)))).split(X, ok, g): rec[te] = LogisticRegression().fit(X[tr], ok[tr]).predict_proba(X[te])[:, 1]
        P = {"jev_ok": D[f"jev_{m}_ok"].values, "self_raw": X[:, 0], "self_recal": rec}
        ch, r2, gold = D[f"ai_{m}"].astype(int).values, D.rater_2.astype(int).values, D.gold.astype(int).values
        hasop = D.ai_opus.notna().values; op = D.ai_opus.fillna(-1).astype(int).values
        human = qwk(r2, gold, hi)
        for sig, p in P.items():
            for tau in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
                esc = p < tau; acc = ~esc
                fin_h = ch.copy(); fin_h[esc] = r2[esc]
                r = dict(dataset=ds, model=m, signal=sig, tau=tau, n=len(D), escalate_pct=100 * esc.mean(),
                         auto_pred_acc=p[acc].mean() if acc.any() else np.nan, auto_actual_acc=ok[acc].mean() if acc.any() else np.nan,
                         qwk_cheap=qwk(ch, gold, hi), qwk_human_route=qwk(fin_h, gold, hi), human_qwk=human, target=max(0.70, human - 0.10))
                if hasop.sum():
                    s = hasop; fo = ch[s].copy(); e = esc[s]; fo[e] = op[s][e]
                    r.update(n_opus=int(s.sum()), escalate_pct_opus=100 * e.mean(), qwk_opus_route=qwk(fo, gold[s], hi),
                             target_opus=max(0.70, qwk(r2[s], gold[s], hi) - 0.10))
                R.append(r)
Rd = pd.DataFrame(R); Rd.round(4).to_csv(OUT + ".csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
with redirect_stdout(buf):
    c = ["dataset", "model", "signal", "tau", "escalate_pct", "auto_pred_acc", "auto_actual_acc", "qwk_human_route", "target", "escalate_pct_opus", "qwk_opus_route", "target_opus"]
    print(Rd[c].round(3).to_string(index=False))
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue())

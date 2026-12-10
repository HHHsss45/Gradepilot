"""[v3: TA order for answers sent to opus = low opus self-confidence first (step 15), then the rest by low p]
[v2: human baseline vs latent truth now uses truth_loo_rater_2 (truth estimated WITHOUT rater_2); v1 compared rater_2 with truth_humans, which includes rater_2 itself (circular, inflated)]
Step 13a: final workflow, PRIORITY mode (no calibration sample, no guarantee). No API calls; reuses results.
Unit = one Mohler assignment (E01-E10, real class size) and each whole dataset; answers = those with an opus score
(ASAP 999, Mohler 1,535, PG 1,000). Cheap model m grades; signal p = Jev P(correct) (main) or self-confidence/100.
Optional: the lowest-p x% go to opus (x = 0/20/40). TA reviews k% of the unit in priority order (escalated answers where
opus != cheap first, by p; then the rest by p); reviewed answers get the TA score (rater_1 = gold).
Baselines: TA-only = another human grades all (rater_2); random-order review (50 orders); cheap only; opus only.
Post-hoc warning (pre-registered, step 13): among TA-reviewed answers, >= 5 changed and >= 80% changed in the same direction.
Outputs: data/analysis/wf_priority_v3{.txt,_curves.csv,_summary.csv}"""
import sys, io, numpy as np, pandas as pd
from contextlib import redirect_stdout
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = str(ROOT / "data/analysis/wf_priority_v3")
for s in [".txt", "_curves.csv", "_summary.csv"]:
    if Path(OUT + s).exists(): sys.exit(f"STOP: {OUT}{s} exists")
S = pd.read_csv(ROOT / "data/analysis/signals_v3.csv", encoding="utf-8-sig")
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S = S.drop(columns=["cost_jev"]).merge(J[["answer_id", "jev_haiku_ok", "jev_gpt_ok", "cost"]].rename(columns={"cost": "cost_jev"}), on="answer_id", how="left")
T = pd.read_csv(ROOT / "data/analysis/truth_v2_answers.csv"); S = S.merge(T[["answer_id", "truth_humans", "truth_loo_rater_2"]], on="answer_id", how="left")
S = S[S.ai_opus.notna()].copy(); S["asg"] = S.question_id.str.extract(r"(E\d+)")[0]
def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    d = (W * E).sum(); return 1 - (W * O).sum() / d if d > 0 else np.nan
KS = list(range(0, 101, 5)); XS = [0, 20, 40]; rng = np.random.default_rng(1710); CUR, SUM = [], []
units = [(ds, "all", D) for ds, D in S.groupby("dataset")] + [("mohler", a, D) for a, D in S[S.dataset == "mohler"].groupby("asg")]
for ds, unit, D0 in units:
    hi = int(S[S.dataset == ds].score_max.max())
    for m in ["gpt", "haiku"]:
        D = D0.dropna(subset=[f"ai_{m}", f"conf_{m}", f"jev_{m}_ok"]).reset_index(drop=True); n = len(D)
        l, g, op, r2, th = (D[c].astype(int).values for c in [f"ai_{m}", "gold", "ai_opus", "rater_2", "truth_humans"])
        human = qwk(r2, g, hi); human_t = qwk(r2, D.truth_loo_rater_2.astype(int).values, hi); target = human - 0.10
        cm, cj, co = D[f"cost_{m}"].fillna(0).values, D.cost_jev.fillna(0).values, D.cost_opus.fillna(0).values
        for sig in ["jev", "self"]:
            p = D[f"jev_{m}_ok"].values if sig == "jev" else D[f"conf_{m}"].values / 100
            byp = np.argsort(p, kind="stable")
            for x in XS:
                esc = np.zeros(n, bool); esc[byp[:int(round(n * x / 100))]] = True
                base = l.copy(); base[esc] = op[esc]
                oc = D.conf_opus.fillna(100).values; e_ = byp[esc[byp]]; order = np.concatenate([e_[np.argsort(oc[e_], kind="stable")], byp[~esc[byp]]])
                cost = 100 * (cm.sum() + (cj.sum() if sig == "jev" else 0) + co[esc].sum()) / n
                rnd = [rng.permutation(n) for _ in range(50)]
                for k in KS:
                    nk = int(round(n * k / 100)); f = base.copy(); f[order[:nk]] = g[order[:nk]]
                    rq = np.mean([qwk(np.where(np.isin(np.arange(n), o[:nk]), g, base), g, hi) for o in rnd])
                    rev = order[:nk]; ch = rev[base[rev] != g[rev]]; up = (g[ch] > base[ch]).sum(); dn = (g[ch] < base[ch]).sum()
                    warn = len(ch) >= 5 and max(up, dn) >= 0.8 * len(ch)
                    CUR.append(dict(dataset=ds, unit=unit, model=m, signal=sig, opus_pct=x, ta_pct=k, n=n, qwk=qwk(f, g, hi), qwk_random=rq, qwk_truth=qwk(f, th, hi),
                                    human_qwk=human, human_qwk_truth=human_t, cost_per_100=cost, warn=warn, n_changed=len(ch), up=int(up), down=int(dn)))
                C = pd.DataFrame([c for c in CUR if c["dataset"] == ds and c["unit"] == unit and c["model"] == m and c["signal"] == sig and c["opus_pct"] == x])
                def mink(col, thr):
                    r = C[C[col] >= thr]; return int(r.ta_pct.min()) if len(r) else None
                SUM.append(dict(dataset=ds, unit=unit, model=m, signal=sig, opus_pct=x, n=n, human_qwk=human, cheap_only=qwk(l, g, hi), opus_only=qwk(op, g, hi), start_qwk=C.qwk.iloc[0],
                                ta_to_human_minus_010=mink("qwk", target), ta_to_human=mink("qwk", human), random_to_human_minus_010=mink("qwk_random", target), random_to_human=mink("qwk_random", human),
                                start_qwk_truth=C.qwk_truth.iloc[0], human_qwk_truth=human_t, cost_per_100=C.cost_per_100.iloc[0],
                                warn_at_10=bool(C[C.ta_pct == 10].warn.iloc[0]), warn_at_20=bool(C[C.ta_pct == 20].warn.iloc[0])))
Cd, Sd = pd.DataFrame(CUR), pd.DataFrame(SUM)
Cd.round(4).to_csv(OUT + "_curves.csv", index=False); Sd.round(4).to_csv(OUT + "_summary.csv", index=False)
buf = io.StringIO(); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
cols = ["unit", "model", "signal", "opus_pct", "n", "human_qwk", "cheap_only", "opus_only", "start_qwk", "ta_to_human_minus_010", "random_to_human_minus_010", "ta_to_human", "random_to_human", "start_qwk_truth", "human_qwk_truth", "cost_per_100", "warn_at_10", "warn_at_20"]
with redirect_stdout(buf):
    print("PRIORITY mode. ta_to_X = minimum TA review % (5% steps) to reach QWK X vs gold; random_to_X = same with random order (mean of 50 orders); None = not reached even at 100% (TA-only = rater_2)")
    for ds in ["asap", "mohler", "powergrading"]:
        print(f"\n== {ds}: whole dataset =="); print(Sd[(Sd.dataset == ds) & (Sd.unit == "all")][cols].round(3).to_string(index=False))
    M = Sd[(Sd.dataset == "mohler") & (Sd.unit != "all")]
    print("\n== Mohler per assignment (gpt, jev) =="); print(M[(M.model == "gpt") & (M.signal == "jev")][cols].round(3).to_string(index=False))
    print("\n== Mohler per assignment: summary over 10 assignments ==")
    print(M.groupby(["model", "signal", "opus_pct"]).agg(human=("human_qwk", "median"), start=("start_qwk", "median"), start_truth=("start_qwk_truth", "median"), human_truth=("human_qwk_truth", "median"),
          n_start_ge_human=("start_qwk", lambda s: int((s.values >= M.loc[s.index, "human_qwk"].values).sum())), warn10=("warn_at_10", "sum"), warn20=("warn_at_20", "sum"), cost=("cost_per_100", "median")).round(3).to_string())
    print("\n== post-hoc warning firing (share of units) at TA 10% / 20% ==")
    print(Sd.assign(kind=np.where(Sd.unit == "all", "whole", "assignment")).groupby(["dataset", "kind", "opus_pct"])[["warn_at_10", "warn_at_20"]].mean().round(2).to_string())
Path(OUT + ".txt").write_text(buf.getvalue()); print(buf.getvalue()[:9000])

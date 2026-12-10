"""Re-analysis prep after the opus extensions and the self-consistency runs (no API calls).
1) data/llm_runs/opus_combined_v1/graded.csv: DERIVED file = union of the four opus runs (same model and settings):
   main_fsB_v1_claude-opus-5.5 (500) + _opus_mohler_ext (1,435) + _opus_asap_ext (700) + _opus_pg_ext (900). Not an API run.
2) data/analysis/signals_v3.csv = signals_v2 with all opus columns recomputed from the combined file (same definitions as
   scripts/19_signals.py) + self-consistency columns for haiku (sc1, sc2 = temperature-0.7 samples; sc_agree_haiku = share
   of the two samples equal to the main haiku score; ASAP and Mohler only) + per-answer API cost columns."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OC = ROOT / "data/llm_runs/opus_combined_v1/graded.csv"; OUT = ROOT / "data/analysis/signals_v3.csv"
for p in [OC, OUT]:
    if p.exists(): sys.exit(f"STOP: {p} exists")
runs = ["main_fsB_v1_claude-opus-5.5", "main_fsB_v1_opus_mohler_ext", "main_fsB_v1_opus_asap_ext", "main_fsB_v1_opus_pg_ext"]
G = pd.concat([pd.read_csv(ROOT / f"data/llm_runs/{r}/graded.csv", encoding="utf-8-sig").assign(run=r) for r in runs], ignore_index=True)
assert G.answer_id.is_unique, "duplicate answers across opus runs"
OC.parent.mkdir(parents=True, exist_ok=True); G.to_csv(OC, index=False, encoding="utf-8-sig")
(OC.parent / "README.txt").write_text("DERIVED file (not an API run): union of " + ", ".join(runs) + ". Built by scripts/38_signals_v3.py.\n")
S = pd.read_csv(ROOT / "data/analysis/signals_v2.csv", encoding="utf-8-sig")
S = S.drop(columns=[c for c in S.columns if c.endswith("_opus")])
g = G.assign(ai=np.where(G.parse_ok == True, G.ai_score, np.nan), conf=np.where(G.parse_ok == True, G.confidence, np.nan))
S = S.merge(g[["answer_id", "ai", "conf"]].rename(columns={"ai": "ai_opus", "conf": "conf_opus"}), on="answer_id", how="left")
k = "opus"
S[f"err_{k}"] = np.where(S[f"ai_{k}"].notna(), (S[f"ai_{k}"] != S.gold).astype(float), np.nan)
anyr = (S[f"ai_{k}"] == S.gold) | (S[f"ai_{k}"] == S.rater_2) | (S[f"ai_{k}"] == S.rater_3)
S[f"err2_{k}"] = np.where(S[f"ai_{k}"].notna(), (~anyr).astype(float), np.nan)
S[f"s_{k}"] = S[f"ai_{k}"] / S.score_max
S[f"pos_extreme_{k}"] = np.where(S[f"ai_{k}"].notna(), ((S[f"ai_{k}"] == 0) | (S[f"ai_{k}"] == S.score_max)).astype(float), np.nan)
for s in [1, 2]:
    x = pd.read_csv(ROOT / f"data/llm_runs/main_fsB_v1_sc_t07_s{s}_claude-haiku-5.5/graded.csv", encoding="utf-8-sig")
    x = x.assign(v=np.where(x.parse_ok == True, x.ai_score, np.nan)); S = S.merge(x[["answer_id", "v"]].rename(columns={"v": f"sc{s}"}), on="answer_id", how="left")
ok = S.sc1.notna() & S.sc2.notna() & S.ai_haiku.notna()
S["sc_agree_haiku"] = np.where(ok, ((S.sc1 == S.ai_haiku).astype(int) + (S.sc2 == S.ai_haiku).astype(int)) / 2, np.nan)
for m, t in {"haiku": "main_fsB_v1_claude-haiku-5.5", "gpt": "main_fsB_v1_gpt-6-luna"}.items():
    c = pd.read_csv(ROOT / f"data/llm_runs/{t}/graded.csv", encoding="utf-8-sig"); S[f"cost_{m}"] = S.answer_id.map(c.set_index("answer_id").cost_usd)
S["cost_opus"] = S.answer_id.map(G.set_index("answer_id").cost_usd)
J = pd.read_csv(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"); S["cost_jev"] = S.answer_id.map(J.set_index("answer_id").cost)
S.to_csv(OUT, index=False, encoding="utf-8-sig")
print(S.groupby("dataset").agg(n=("answer_id", "size"), opus_n=("ai_opus", "count"), opus_err=("err_opus", "mean"), sc_n=("sc_agree_haiku", "count")).round(3))

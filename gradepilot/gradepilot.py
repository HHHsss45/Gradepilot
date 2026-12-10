"""GradePilot workflow: cheap LLM grading + calibrated routing + human review (final output of the project).
Design and evidence: README.md (sections 3-5, Appendix 1); numbers from scripts/45_workflow_priority_v3.py and 46_workflow_guarantee_v2.py.

Roles: the cheap LLM grades everything; Jev (a verifier) or the grader's own confidence gives P(score correct); the TA grades a
random calibration sample (guarantee mode) and reviews the most doubtful answers; an upper model (opus) re-grades doubtful
answers when the course diagnosis says it helps; answers on which people are likely to disagree go to a consensus queue.

Modes
  priority  : no calibration sample. Answers are ranked by P(correct) (lowest first); TA reviews from the top as far as they
              can. Optional: send the lowest x% to the upper model first. No error guarantee.
  guarantee : the TA first grades a random calibration sample (default 100) of THIS batch. Learn-then-Test picks the threshold
              tau so that, with probability >= 1 - delta, at most alpha of all answers get a wrong automatic score
              (valid for this batch as a whole, not per question; verified not to transfer to other assignments/questions,
              step 12). Use when the calibration sample is about 10% of the batch or less (batch >= ~1,000 answers).

Commands (files are CSV; scores are integers 0..score_max)
  sample    --answers A.csv --out todo.csv [--n 100 --seed 1710]           -> calibration sample for the TA to grade
  route     --answers A.csv --grades G.csv [--jev J.csv] [--opus O.csv] [--ta TA.csv] --mode M --out DIR [--alpha .1 --opus-pct x]
            -> DIR/diagnosis.json, DIR/routing.csv (route per answer, TA review rank), DIR/opus_todo.csv if opus scores are missing
  finalize  --answers A.csv --grades G.csv [--jev J.csv] [--opus O.csv] --ta TA.csv --routing DIR/routing.csv --out DIR
            -> DIR/final_scores.csv (+ final_scores_ta_aligned.csv for diagnosis C), DIR/consensus_queue.csv, DIR/report.md
  simulate  --dataset asap|mohler|powergrading [--unit E04] --mode M [--budget .1] --out DIR
            -> runs sample/route/finalize on project data with rater_1 standing in for the TA (demo, no API calls)
Inputs: answers needs answer_id, question_id, score_max; grades = scripts/04_grade_llm.py graded.csv (ai_score, confidence,
parse_ok, cost_usd); jev = scripts/23_jev.py parsed.csv (--jev-field jev_<grader>_ok = dedicated "is the score correct?" question; fallback jev_probs); opus = graded.csv of the upper model; TA = answer_id, ta_score."""
import argparse, json, sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent.parent
RULES = dict(C_shift=0.10, A_acc=0.90, B_dqwk=0.05, consensus_gap=0.4)   # fixed before the final evaluation (after the exploratory experiments; see README 6.2, limitation 2)

def qwk(x, y, hi):
    x, y = np.asarray(x, int), np.asarray(y, int); k = hi + 1; O = np.zeros((k, k)); np.add.at(O, (x, y), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / max(k - 1, 1) ** 2; E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    d = (W * E).sum(); return float(1 - (W * O).sum() / d) if d > 0 else float("nan")

def load(answers, grades, jev=None, opus=None, jev_field=None):
    A = pd.read_csv(answers, encoding="utf-8-sig")[["answer_id", "question_id", "score_max"]]
    G = pd.read_csv(grades, encoding="utf-8-sig"); G = G[G.parse_ok == True]
    D = A.merge(G[["answer_id", "ai_score", "confidence", "cost_usd"]].rename(columns={"ai_score": "ai", "cost_usd": "cost_ai"}), on="answer_id", how="inner")
    D["ai"] = D.ai.astype(int); D["p"] = D.confidence / 100; D["signal"] = "self_confidence"
    if jev:
        J = pd.read_csv(jev); J = J[J.ok == True]; pj = dict(zip(J.answer_id, J.jev_probs)); cj = dict(zip(J.answer_id, J.cost))
        if jev_field and jev_field in J.columns:   # dedicated Jev question "is this grader's score correct?" (used in all analyses)
            D["p_jev"] = D.answer_id.map(dict(zip(J.answer_id, J[jev_field])))
        else:                                      # fallback: Jev's score distribution, probability of the grader's score
            def pc(r):
                pr = pj.get(r.answer_id); return np.nan if pr is None else float(json.loads(pr).get(str(int(r.ai)), 0.0))
            D["p_jev"] = D.apply(pc, axis=1)
        D["cost_jev"] = D.answer_id.map(cj).fillna(0.0)
        ok = D.p_jev.notna(); D.loc[ok, "p"] = D.loc[ok, "p_jev"]; D.loc[ok, "signal"] = "jev"
    if opus:
        O = pd.read_csv(opus, encoding="utf-8-sig"); O = O[O.parse_ok == True]
        D = D.merge(O[["answer_id", "ai_score", "confidence", "cost_usd"]].rename(columns={"ai_score": "opus", "confidence": "opus_conf", "cost_usd": "cost_opus"}), on="answer_id", how="left")
    return D.reset_index(drop=True)

def load_ta(path):
    T = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["ta_score"]); T["ta_score"] = T.ta_score.astype(int)
    return T[["answer_id", "ta_score"] + (["calibration"] if "calibration" in T.columns else [])]

def ltt_tau(p, err, alpha, delta):
    n, best = len(p), None
    for t in np.round(np.arange(0.99, 0.0, -0.01), 2):
        e = int(((p >= t) & (err == 1)).sum()); u = 1.0 if e >= n else beta.ppf(1 - delta, e + 1, n - e)
        if u <= alpha: best = float(t)
        else: break
    return best

def diagnose(C, hi, seed=0):
    rng = np.random.default_rng(seed); d = ((C.ai - C.ta_score) / C.score_max).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]; lo, up = np.percentile(bs, [2.5, 97.5])
    acc = float((C.ai == C.ta_score).mean()); shift = float(d.mean())
    dq = qwk(C.opus.astype(int), C.ta_score, hi) - qwk(C.ai, C.ta_score, hi) if "opus" in C and C.opus.notna().all() else None
    isC = abs(shift) >= RULES["C_shift"] and (lo > 0 or up < 0); isA = acc >= RULES["A_acc"]; isB = dq is not None and dq >= RULES["B_dqwk"]
    typ = "C" if isC else "A" if isA else "B" if isB else "N"
    text = {"A": "AI agrees with the TA on most calibration answers: rely on automatic acceptance.",
            "B": "The upper model agrees with the TA clearly better than the cheap model: send doubtful answers to the upper model.",
            "C": f"AI is systematically {'more lenient' if shift > 0 else 'stricter'} than the TA ({shift:+.2f} of the maximum on average). "
                 "Instructor decision needed: keep AI scores as they are, align them to the TA's standard, or revisit the rubric. Both versions are produced.",
            "N": "No strong pattern: cheap model plus TA review."}[typ]
    return dict(type=typ, shift=shift, shift_ci=[float(lo), float(up)], exact_agreement=acc, opus_minus_cheap_qwk=dq,
                use_opus=bool(isB and not isA), n_calibration=int(len(C)), message=text)

def cmd_sample(a):
    A = pd.read_csv(a.answers, encoding="utf-8-sig"); s = A.sample(n=min(a.n, len(A)), random_state=a.seed)
    s.assign(ta_score="", calibration=1).to_csv(a.out, index=False, encoding="utf-8-sig"); print(f"calibration sample: {len(s)} answers -> {a.out}")

def cmd_route(a):
    D = load(a.answers, a.grades, a.jev, a.opus, a.jev_field); hi = int(D.score_max.max()); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D["route"] = "pending"; diag = {"mode": a.mode, "signal": D.signal.mode()[0], "n_answers": int(len(D))}
    if a.mode == "guarantee":
        T = load_ta(a.ta); T = T[T.get("calibration", 1) == 1] if "calibration" in T else T
        C = D.merge(T, on="answer_id"); diag.update(diagnose(C, hi)); err = (C.ai != C.ta_score).values.astype(int)
        tau = ltt_tau(C.p.values, err, a.alpha, a.delta); diag.update(alpha=a.alpha, delta=a.delta, tau=tau)
        D.loc[D.answer_id.isin(C.answer_id), "route"] = "calibration"
        if tau is not None: D.loc[(D.route == "pending") & (D.p >= tau), "route"] = "auto_accepted"
        if len(C) > 0.15 * len(D): diag["warning"] = f"calibration sample is {len(C) / len(D):.0%} of the batch; guarantee mode saves little here (use priority mode)."
        use_opus = diag["use_opus"]
    else:
        use_opus = a.opus_pct > 0; diag.update(note="priority mode: no calibration sample, no error guarantee")
    pend = D.route == "pending"
    if use_opus:
        idx = D[pend].sort_values("p").index if a.mode == "priority" else D[pend].index
        if a.mode == "priority": idx = idx[: int(round(len(D) * a.opus_pct / 100))]
        D.loc[idx, "route"] = "upper_model"
        if "opus" not in D or D.loc[idx, "opus"].isna().any():
            miss = D.loc[idx][D.loc[idx].get("opus", pd.Series(np.nan, index=idx)).isna()]
            miss[["answer_id"]].to_csv(out / "opus_todo.csv", index=False); diag["opus_todo"] = int(len(miss))
    # TA review order (step 15, verified): answers re-graded by the upper model first, by LOW upper-model self-confidence
    # (it finds the upper model's own errors; "opus != cheap first" was no better than random); then the rest by low P(correct)
    R = D[D.route.isin(["pending", "upper_model"])].copy()
    R["k1"] = np.where(R.route == "upper_model", 0, 1)
    R["k2"] = np.where(R.route == "upper_model", R.get("opus_conf", pd.Series(100.0, index=R.index)).fillna(100.0) / 100, R.p)
    R = R.sort_values(["k1", "k2"], kind="stable"); D.loc[R.index, "ta_rank"] = np.arange(1, len(R) + 1)
    D[["answer_id", "question_id", "score_max", "ai", "p", "route", "ta_rank"] + (["opus"] if "opus" in D else [])].to_csv(out / "routing.csv", index=False)
    diag["counts"] = D.route.value_counts().to_dict(); (out / "diagnosis.json").write_text(json.dumps(diag, indent=2, default=float))
    print(json.dumps(diag, indent=2, default=float))

def cmd_finalize(a):
    D = load(a.answers, a.grades, a.jev, a.opus, a.jev_field); R = pd.read_csv(Path(a.routing)); T = load_ta(a.ta); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = D.merge(R[["answer_id", "route", "ta_rank"]], on="answer_id").merge(T[["answer_id", "ta_score"]], on="answer_id", how="left")
    diag = json.loads((Path(a.routing).parent / "diagnosis.json").read_text())
    pre = D.ai.copy(); up = D.route == "upper_model"
    if up.any(): pre[up] = D.loc[up, "opus"].fillna(D.loc[up, "ai"]).astype(int)
    D["pre_review"] = pre; D["final"] = np.where(D.ta_score.notna(), D.ta_score, pre).astype(int)
    D["source"] = np.where(D.ta_score.notna(), "ta", np.where(up, "upper_model", np.where(D.route == "auto_accepted", "auto_accepted", "cheap_model")))
    gap = RULES["consensus_gap"] * D.score_max
    q = (D.ta_score.notna() & (D.route != "calibration") & ((D.ta_score - D.pre_review).abs() >= gap)) | (up & D.ta_score.isna() & ((D.opus - D.ai).abs() >= gap))
    D[q][["answer_id", "question_id", "ai", "pre_review", "ta_score", "final", "source"]].to_csv(out / "consensus_queue.csv", index=False)
    D[["answer_id", "question_id", "final", "source"]].to_csv(out / "final_scores.csv", index=False)
    extra = ""
    if diag.get("type") == "C":
        cal = D[D.route == "calibration"]; f2 = D.final.copy(); tgt = D.ta_score.isna() & (D.route != "auto_accepted")
        for s_, g in cal.groupby("score_max"):
            K = int(s_) + 1; M = np.ones((K, K)); np.add.at(M, (g.ai.values, g.ta_score.astype(int).values), 1); mp = M.argmax(1)
            sel = tgt & (D.score_max == s_); f2[sel] = mp[D.loc[sel, "ai"].values]
        D.assign(final=f2)[["answer_id", "question_id", "final"]].to_csv(out / "final_scores_ta_aligned.csv", index=False)
        extra = f"- Diagnosis C: a TA-aligned version is in final_scores_ta_aligned.csv ({int((f2 != D.final).sum())} answers differ). The instructor chooses.\n"
    n = len(D); ta_n = int(D.ta_score.notna().sum()); cost = D.cost_ai.sum() + (D.cost_jev.sum() if "cost_jev" in D else 0) + (D.loc[D.route == "upper_model", "cost_opus"].fillna(0).sum() if "cost_opus" in D else 0)
    if "cost_opus" in D and diag.get("mode") == "guarantee": cost += D.loc[D.route == "calibration", "cost_opus"].fillna(0).sum()
    lines = [f"# GradePilot course report", f"- Mode: {diag['mode']}; answers: {n}; signal: {diag.get('signal')}",
             f"- Sources of final scores: " + ", ".join(f"{k} {v}" for k, v in D.source.value_counts().items()),
             f"- TA workload: {ta_n} answers read ({ta_n / n:.1%} of the batch); upper model: {int(up.sum())} answers; API cost about ${cost:.2f} (${100 * cost / n:.2f} per 100 answers)",
             f"- Consensus queue: {int(q.sum())} answers ({q.mean():.1%}) where reviewers changed a score a lot or the two models disagree a lot -> discuss with a second person / rubric"]
    if diag["mode"] == "guarantee":
        lines.append(f"- Guarantee: threshold tau = {diag.get('tau')}; with probability >= {1 - diag['delta']:.2f}, at most {diag['alpha']:.0%} of this batch's answers carry a wrong automatic score "
                     "(batch-level promise; it does not transfer to other assignments or hold per question).")
        dq_txt = "n/a" if diag["opus_minus_cheap_qwk"] is None else f"{diag['opus_minus_cheap_qwk']:.3f}"
        lines.append(f"- Course diagnosis: type {diag['type']} - {diag['message']} (shift {diag['shift']:+.3f}, exact agreement {diag['exact_agreement']:.2f}, upper-minus-cheap QWK {dq_txt})")
        if "warning" in diag: lines.append(f"- Warning: {diag['warning']}")
    else:
        lines.append("- No error guarantee in priority mode; the ranking only tells the TA where errors are most likely.")
    lines.append(extra.rstrip())
    (out / "report.md").write_text("\n".join(l for l in lines if l) + "\n"); print("\n".join(lines))
    return D

def cmd_simulate(a):
    """Demo on project data: rater_1 stands in for the TA. Uses existing grading results only (no API calls)."""
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); m = {"gpt": "main_fsB_v1_gpt-6-luna", "haiku": "main_fsB_v1_claude-haiku-5.5"}[a.model]
    S = pd.read_csv(ROOT / "data/main/sample_v1.csv", encoding="utf-8-sig"); S = S[S.dataset == a.dataset]
    if a.unit: S = S[S.question_id.str.contains(a.unit + ".", regex=False)]
    S = S[S.answer_id.isin(pd.read_csv(ROOT / "data/llm_runs/opus_combined_v1/graded.csv", encoding="utf-8-sig").answer_id)]
    S[["answer_id", "question_id", "score_max"]].to_csv(out / "answers.csv", index=False)
    common = dict(answers=str(out / "answers.csv"), grades=str(ROOT / f"data/llm_runs/{m}/graded.csv"), jev=str(ROOT / "data/llm_runs/main_jev14_v1/parsed.csv"),
                  opus=str(ROOT / "data/llm_runs/opus_combined_v1/graded.csv"), jev_field=f"jev_{a.model}_ok")
    gold = S.set_index("answer_id").gold.astype(int)
    if a.mode == "guarantee":
        cmd_sample(argparse.Namespace(answers=str(out / "answers.csv"), out=str(out / "calibration_todo.csv"), n=100, seed=a.seed))
        c = pd.read_csv(out / "calibration_todo.csv"); c["ta_score"] = c.answer_id.map(gold); c.to_csv(out / "ta_scores.csv", index=False)
    else:
        pd.DataFrame(columns=["answer_id", "ta_score"]).to_csv(out / "ta_scores.csv", index=False)
    cmd_route(argparse.Namespace(**common, ta=str(out / "ta_scores.csv"), mode=a.mode, out=str(out / "route"), alpha=a.alpha, delta=a.delta, opus_pct=a.opus_pct))
    R = pd.read_csv(out / "route/routing.csv"); k = int(round(a.budget * len(R)))
    rev = R[R.ta_rank.notna()].sort_values("ta_rank").head(k).answer_id
    T = pd.read_csv(out / "ta_scores.csv"); T = pd.concat([T, pd.DataFrame({"answer_id": rev, "ta_score": rev.map(gold).values, "calibration": 0})], ignore_index=True)
    T.to_csv(out / "ta_scores.csv", index=False)
    D = cmd_finalize(argparse.Namespace(**common, ta=str(out / "ta_scores.csv"), routing=str(out / "route/routing.csv"), out=str(out / "final")))
    hi = int(S.score_max.max()); r2 = S.set_index("answer_id").rater_2.astype(int)
    ev = dict(qwk_final=qwk(D.final, D.answer_id.map(gold), hi), qwk_cheap_only=qwk(D.ai, D.answer_id.map(gold), hi), qwk_ta_only_rater2=qwk(D.answer_id.map(r2), D.answer_id.map(gold), hi),
              ta_share=float(D.ta_score.notna().mean()))
    (out / "evaluation.json").write_text(json.dumps(ev, indent=2)); print("\nEVALUATION (gold = rater_1):", json.dumps(ev))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--answers", required=True); s.add_argument("--out", required=True); s.add_argument("--n", type=int, default=100); s.add_argument("--seed", type=int, default=1710)
    for name in ["route", "finalize"]:
        p = sub.add_parser(name); p.add_argument("--answers", required=True); p.add_argument("--grades", required=True); p.add_argument("--jev"); p.add_argument("--opus")
        p.add_argument("--ta"); p.add_argument("--out", required=True)
        p.add_argument("--jev-field", dest="jev_field", help="column of the Jev file with P(this grader's score is correct), e.g. jev_gpt_ok; default: Jev score distribution")
        if name == "route":
            p.add_argument("--mode", choices=["priority", "guarantee"], required=True); p.add_argument("--alpha", type=float, default=0.10); p.add_argument("--delta", type=float, default=0.05)
            p.add_argument("--opus-pct", dest="opus_pct", type=float, default=0.0)
        else: p.add_argument("--routing", required=True)
    m = sub.add_parser("simulate"); m.add_argument("--dataset", required=True, choices=["asap", "mohler", "powergrading"]); m.add_argument("--unit"); m.add_argument("--model", default="gpt", choices=["gpt", "haiku"])
    m.add_argument("--mode", choices=["priority", "guarantee"], required=True); m.add_argument("--budget", type=float, default=0.10); m.add_argument("--alpha", type=float, default=0.10)
    m.add_argument("--delta", type=float, default=0.05); m.add_argument("--opus-pct", dest="opus_pct", type=float, default=0.0); m.add_argument("--seed", type=int, default=1710); m.add_argument("--out", required=True)
    a = ap.parse_args(); {"sample": cmd_sample, "route": cmd_route, "finalize": cmd_finalize, "simulate": cmd_simulate}[a.cmd](a)

if __name__ == "__main__":
    main()

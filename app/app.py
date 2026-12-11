"""GradePilot web app (priority mode, Mohler demo).

Screens: 1 Start -> 2 Review queue -> 3 Report, plus 4 Results (for the presentation).
The app does not re-implement grading or routing: it calls gradepilot/gradepilot.py (load, cmd_route, cmd_finalize, qwk).
No API calls: it reads AI scores that were already computed (data/llm_runs/).
Run:  streamlit run app/app.py   (from the GradePilot folder; needs data/ = demo/mohler_data copied as in the main README)
"""
import argparse, contextlib, io, re, sys, time
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gradepilot"))
import gradepilot as gp  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "app_out"
MODELS = {"gpt-6-luna": ("gpt", "main_fsB_v1_gpt-6-luna"), "claude-haiku-5.5": ("haiku", "main_fsB_v1_claude-haiku-5.5")}
JEV = DATA / "llm_runs/main_jev14_v1/parsed.csv"
OPUS = DATA / "llm_runs/opus_combined_v1/graded.csv"   # passed through only because finalize expects it; priority mode here never uses it
STUDY = ROOT / "study/logs"                          # TA study (screen 5): one folder per session, committed to git

st.set_page_config(page_title="GradePilot", page_icon="📝", layout="wide")


# ---------- data ----------
@st.cache_data
def load_sample():
    S = pd.read_csv(DATA / "main/sample_v1.csv", encoding="utf-8-sig")
    S = S[S.dataset == "mohler"].copy()
    S["assignment"] = S.question_id.str.split(".").str[0].str.replace("mohler_", "", regex=False)
    return S


@st.cache_data
def load_rationales(run):
    G = pd.read_csv(DATA / f"llm_runs/{run}/graded.csv", encoding="utf-8-sig")
    return dict(zip(G.answer_id, G.rationale.fillna("")))


def quiet(fn, **kw):
    """Call a gradepilot command without its console printout."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(argparse.Namespace(**kw))


def batch(S, assignment):
    return S if assignment == "All" else S[S.assignment == assignment]


def common_args(run_dir, model):
    key, run = MODELS[model]
    return dict(answers=str(run_dir / "answers.csv"), grades=str(DATA / f"llm_runs/{run}/graded.csv"), jev=str(JEV),
                opus=str(OPUS), jev_field=f"jev_{key}_ok")


def route(run_dir, model):
    quiet(gp.cmd_route, **common_args(run_dir, model), ta=str(run_dir / "ta_scores.csv"), mode="priority",
          out=str(run_dir / "route"), alpha=0.10, delta=0.05, opus_pct=0.0)
    return pd.read_csv(run_dir / "route/routing.csv")


@st.cache_data
def ranking(assignment, model):
    """Routing for one batch (cached; used by the Results screen)."""
    d = OUT / f"cache_{assignment}_{MODELS[model][0]}"
    d.mkdir(parents=True, exist_ok=True)
    batch(load_sample(), assignment)[["answer_id", "question_id", "score_max"]].to_csv(d / "answers.csv", index=False)
    pd.DataFrame(columns=["answer_id", "ta_score"]).to_csv(d / "ta_scores.csv", index=False)
    return route(d, model)


def ta_table(run_dir):
    p = run_dir / "ta_scores.csv"
    T = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["answer_id", "ta_score"])
    return dict(zip(T.answer_id, T.ta_score))


def save_ta(run_dir, scores):
    pd.DataFrame({"answer_id": list(scores), "ta_score": [int(v) for v in scores.values()], "calibration": 0}) \
        .to_csv(run_dir / "ta_scores.csv", index=False)


# ---------- state ----------
ss = st.session_state
ss.setdefault("run", None)
ss.setdefault("pos", 0)
ss.setdefault("show_ai", True)

S = load_sample()
st.sidebar.title("📝 GradePilot")
st.sidebar.caption("Cheap AI grades every answer. The TA reviews only the answers most likely to be wrong.")
page = st.sidebar.radio("Screen", ["1. Start", "2. Review queue", "3. Report", "4. Results", "5. TA study"])
if ss.run:
    r = ss.run
    st.sidebar.markdown(f"**Current batch:** {r['assignment']} · {r['n']} answers  \n**Model:** {r['model']}  \n**TA budget:** {r['budget']}% ({r['k']} answers)")
st.sidebar.divider()
st.sidebar.caption("Demo data: Mohler et al. 2011 (CC BY 4.0), US data-structures course. AI scores were computed earlier; "
                   "the app makes no API calls. In the demo, the dataset's first human rater plays the TA.")


# ---------- 1. Start ----------
if page == "1. Start":
    st.header("1. Start a grading batch")
    st.write("Pick a batch of answers and how much the TA can read. GradePilot ranks every answer by the "
             "probability that the AI score is wrong, so the TA starts with the most doubtful ones.")
    counts = S.assignment.value_counts().sort_index()
    opts = ["All"] + list(counts.index)
    c1, c2, c3 = st.columns(3)
    assignment = c1.selectbox("Assignment", opts, format_func=lambda a: f"All assignments ({len(S)} answers)" if a == "All" else f"{a} ({counts[a]} answers)")
    model = c2.selectbox("Cheap AI grader", list(MODELS))
    budget = c3.slider("TA budget (% of answers the TA reads)", 0, 50, 10, 5)
    B = batch(S, assignment)
    st.caption(f"{B.question_id.nunique()} questions · scores 0–5 · TA reads about {round(budget / 100 * len(B))} answers")

    if st.button("Grade and rank", type="primary"):
        run_dir = OUT / f"run_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir.mkdir(parents=True)
        B[["answer_id", "question_id", "score_max"]].to_csv(run_dir / "answers.csv", index=False)
        pd.DataFrame(columns=["answer_id", "ta_score"]).to_csv(run_dir / "ta_scores.csv", index=False)
        R = route(run_dir, model)
        D = gp.load(**{k: v for k, v in common_args(run_dir, model).items() if k != "opus"})
        cost = float(D.cost_ai.sum() + D.get("cost_jev", pd.Series(0.0)).sum())
        ss.run = dict(dir=str(run_dir), assignment=assignment, model=model, budget=budget, n=len(R),
                      k=int(round(budget / 100 * len(R))), cost=cost)
        ss.pos = 0
        st.success("Done. Every answer has an AI score and a probability that the score is correct.")

    if ss.run:
        r = ss.run
        R = pd.read_csv(Path(r["dir"]) / "route/routing.csv")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Answers", r["n"])
        m2.metric("TA review queue", r["k"])
        m3.metric("Auto (AI score kept)", r["n"] - r["k"])
        m4.metric("API cost (already spent)", f"${r['cost']:.2f}")
        st.subheader("How sure is the AI?")
        st.caption("P(correct) per answer. The TA queue takes the lowest ones first.")
        cut = R.sort_values("p").p.iloc[r["k"] - 1] if r["k"] > 0 else None
        hist = alt.Chart(R).mark_bar().encode(alt.X("p:Q", bin=alt.Bin(step=0.05), title="P(AI score is correct)"),
                                             alt.Y("count()", title="answers"))
        layers = [hist]
        if cut is not None:
            layers.append(alt.Chart(pd.DataFrame({"x": [cut]})).mark_rule(color="red", strokeDash=[4, 4]).encode(x="x:Q"))
        st.altair_chart(alt.layer(*layers), use_container_width=True)
        if cut is not None:
            st.caption(f"Red line: answers left of it ({r['k']}) go to the TA. Next: open **2. Review queue**.")


# ---------- 2. Review queue ----------
elif page == "2. Review queue":
    st.header("2. Review queue")
    if not ss.run:
        st.info("Start a batch first (screen 1).")
        st.stop()
    r = ss.run
    run_dir = Path(r["dir"])
    R = pd.read_csv(run_dir / "route/routing.csv")
    Q = R[R.ta_rank.notna()].sort_values("ta_rank").head(r["k"]).reset_index(drop=True)
    if Q.empty:
        st.info("TA budget is 0%: nothing to review. Go to **3. Report**.")
        st.stop()
    info = S.set_index("answer_id")
    rat = load_rationales(MODELS[r["model"]][1])
    scores = ta_table(run_dir)
    done = sum(a in scores for a in Q.answer_id)
    st.progress(done / len(Q), text=f"Reviewed {done} of {len(Q)}")
    st.toggle("Show the AI score to the TA", key="show_ai",
                           help="Seeing the AI score is faster, but the TA may lean toward it (anchoring). Not measured in this project.")

    ss.pos = min(ss.pos, len(Q) - 1)
    row = Q.iloc[ss.pos]
    a = info.loc[row.answer_id]
    hi = int(row.score_max)
    st.subheader(f"#{ss.pos + 1} of {len(Q)} · {row.question_id.replace('mohler_', '')}")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Question:** {a.question}")
        st.markdown(f"**Reference answer:** {a.reference}")
        st.markdown("**Student answer:**")
        st.info(a.answer)
    with right:
        if ss.show_ai:
            st.metric("AI score", f"{int(row.ai)} / {hi}")
            st.metric("P(AI score correct)", f"{row.p:.2f}")
            st.caption(f"AI rationale: {rat.get(row.answer_id, '')}")
        else:
            st.caption("AI score hidden.")
    saved = scores.get(row.answer_id)
    c0, b1, b2, b3 = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
    ta = c0.number_input(f"TA score (0–{hi})", min_value=0, max_value=hi, step=1,
                         value=None if pd.isna(saved) else int(saved), placeholder="type a score", key=f"ta_{row.answer_id}")
    if b1.button("◀ Prev", disabled=ss.pos == 0, use_container_width=True):
        ss.pos -= 1
        st.rerun()
    if b2.button("Save ▶", type="primary", disabled=ta is None, use_container_width=True):
        scores[row.answer_id] = ta
        save_ta(run_dir, scores)
        ss.pos = min(ss.pos + 1, len(Q) - 1)
        st.rerun()
    if b3.button("Skip ▶", disabled=ss.pos == len(Q) - 1, use_container_width=True):
        ss.pos += 1
        st.rerun()

    with st.expander("Demo shortcut"):
        st.write("Fill every unreviewed answer in the queue with the dataset's human score (rater 1), as in the project's simulation.")
        if st.button("Fill the rest with rater 1"):
            for aid in Q.answer_id:
                scores.setdefault(aid, int(info.loc[aid, "rater_1"]))
            save_ta(run_dir, scores)
            st.rerun()
    with st.expander("Whole queue"):
        V = Q[["ta_rank", "question_id", "ai", "p"]].copy()
        V["TA score"] = Q.answer_id.map(scores)
        st.dataframe(V, hide_index=True, use_container_width=True)


# ---------- 3. Report ----------
elif page == "3. Report":
    st.header("3. Report and export")
    if not ss.run:
        st.info("Start a batch first (screen 1).")
        st.stop()
    r = ss.run
    run_dir = Path(r["dir"])
    D = quiet(gp.cmd_finalize, **common_args(run_dir, r["model"]), ta=str(run_dir / "ta_scores.csv"),
              routing=str(run_dir / "route/routing.csv"), out=str(run_dir / "final"))
    fin = run_dir / "final"
    n_ta = int(D.ta_score.notna().sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Final scores", len(D))
    m2.metric("From the TA", f"{n_ta} ({n_ta / len(D):.0%})")
    m3.metric("Consensus queue", len(pd.read_csv(fin / "consensus_queue.csv")))
    if n_ta < r["k"]:
        st.warning(f"The TA has reviewed {n_ta} of {r['k']} queued answers. Unreviewed answers keep the AI score.")

    src = D.source.value_counts().rename_axis("source").reset_index(name="answers")
    src["source"] = src.source.map({"ta": "TA", "cheap_model": "AI (cheap model)"}).fillna(src.source)
    st.altair_chart(alt.Chart(src).mark_bar().encode(x="answers:Q", y=alt.Y("source:N", title=None), color=alt.Color("source:N", legend=None)),
                    use_container_width=True)

    st.subheader("Check against the dataset's human scores (demo only)")
    st.caption("Agreement (QWK) with rater 1. In the demo the TA scores come from rater 1, which favours the final scores; real TAs would differ.")
    gold = S.set_index("answer_id")
    g = D.answer_id.map(gold.rater_1).astype(int)
    hi = int(D.score_max.max())
    e1, e2, e3 = st.columns(3)
    e1.metric("AI only", f"{gp.qwk(D.ai, g, hi):.3f}")
    e2.metric("GradePilot (AI + TA)", f"{gp.qwk(D.final, g, hi):.3f}")
    e3.metric("A second human grades all", f"{gp.qwk(D.answer_id.map(gold.rater_2).astype(int), g, hi):.3f}")

    with st.expander("Consensus queue: answers where the TA changed the AI score a lot (discuss with a second person)"):
        C = pd.read_csv(fin / "consensus_queue.csv")
        st.dataframe(C, hide_index=True, use_container_width=True)
    with st.expander("Report text"):
        st.markdown((fin / "report.md").read_text())
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download final_scores.csv", (fin / "final_scores.csv").read_bytes(), "final_scores.csv")
    d2.download_button("Download consensus_queue.csv", (fin / "consensus_queue.csv").read_bytes(), "consensus_queue.csv")
    d3.download_button("Download report.md", (fin / "report.md").read_bytes(), "report.md")


# ---------- 5. TA study ----------
elif page == "5. TA study":
    st.header("5. TA study: a real person grades the review queue")
    st.write("Fills the gap in the project's simulation (reviewed answers took rater 1's score, no time was measured). "
             "You grade the most doubtful answers yourself. Half of them show the AI score, half hide it, in random order. "
             "The app records your score and how long each answer took. Analysis: `scripts/50_ta_study.py`.")
    ss.setdefault("study", None)
    ss.setdefault("t0", {})
    if ss.study and not (Path(ss.study) / "plan.csv").exists():
        ss.study = None   # session folder was moved or removed

    if ss.study is None:
        c1, c2, c3 = st.columns(3)
        rater = c1.text_input("Participant code (used in the folder name)", max_chars=12, placeholder="e.g. P1")
        n = c2.number_input("Answers", 10, 80, 40, 10)
        seed = c3.number_input("Random seed", 0, 99999, 1710)
        st.caption("Items: the first answers of the review queue for all Mohler answers (gpt-6-luna, lowest P first), "
                   "shuffled; AI shown/hidden split half and half. Timer runs while an answer is on screen: take breaks between answers.")
        tag = re.sub(r"[^A-Za-z0-9]", "", rater or "")
        if st.button("Start a new session", type="primary", disabled=not tag):
            R = ranking("All", "gpt-6-luna")
            Q = R.sort_values("ta_rank").head(int(n)).reset_index(drop=True)
            rng = np.random.default_rng(int(seed))
            shown = np.array([1, 0] * (len(Q) // 2) + [0] * (len(Q) % 2))
            rng.shuffle(shown)
            P = Q.iloc[rng.permutation(len(Q))][["answer_id", "question_id", "score_max", "ai", "p"]].reset_index(drop=True)
            P.insert(0, "order", range(1, len(P) + 1))
            P["ai_shown"] = shown
            d = STUDY / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}"
            d.mkdir(parents=True)
            P.to_csv(d / "plan.csv", index=False)
            pd.DataFrame(columns=["order", "answer_id", "ai_shown", "ta_score", "seconds", "saved_at"]).to_csv(d / "log.csv", index=False)
            (d / "meta.txt").write_text(f"rater={tag}\nn={len(P)}\nseed={int(seed)}\nmodel=gpt-6-luna\nbatch=All Mohler\nstarted={datetime.now():%Y-%m-%d %H:%M:%S}\n")
            ss.study = str(d)
            st.rerun()
        old = sorted(p.name for p in STUDY.glob("*") if (p / "plan.csv").exists()) if STUDY.exists() else []
        if old:
            st.divider()
            pick = st.selectbox("Or resume a session", old)
            if st.button("Resume"):
                ss.study = str(STUDY / pick)
                st.rerun()
        st.stop()

    d = Path(ss.study)
    P = pd.read_csv(d / "plan.csv")
    L = pd.read_csv(d / "log.csv")
    st.progress(len(L) / len(P), text=f"{d.name}: graded {len(L)} of {len(P)}")
    todo = P[~P.answer_id.isin(L.answer_id)]
    if todo.empty:
        st.success(f"Session finished ({len(P)} answers). Results are in `study/logs/{d.name}/`. "
                   "Run `python scripts/50_ta_study.py` to analyse all sessions.")
        st.caption(f"Total time on answers: {L.seconds.sum() / 60:.1f} min, median {L.seconds.median():.0f} s per answer.")
        if st.button("Close session"):
            ss.study = None
            st.rerun()
        st.stop()

    row = todo.iloc[0]
    a = S.set_index("answer_id").loc[row.answer_id]
    hi = int(row.score_max)
    ss.t0.setdefault((ss.study, row.answer_id), time.time())   # first time this answer is on screen
    st.subheader(f"Answer {int(row.order)} of {len(P)}")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Question:** {a.question}")
        st.markdown(f"**Reference answer:** {a.reference}")
        st.markdown("**Student answer:**")
        st.info(a.answer)
    with right:
        if row.ai_shown:
            st.metric("AI score", f"{int(row.ai)} / {hi}")
            st.caption(f"AI rationale: {load_rationales(MODELS['gpt-6-luna'][1]).get(row.answer_id, '')}")
        else:
            st.caption("AI score hidden for this answer.")
    c0, b1 = st.columns([3, 1], vertical_alignment="bottom")
    ta = c0.number_input(f"Your score (0–{hi})", min_value=0, max_value=hi, step=1, value=None,
                         placeholder="type a score", key=f"study_{d.name}_{row.answer_id}")
    if b1.button("Save ▶", type="primary", disabled=ta is None, use_container_width=True):
        sec = round(time.time() - ss.t0[(ss.study, row.answer_id)], 1)
        pd.DataFrame([dict(order=int(row.order), answer_id=row.answer_id, ai_shown=int(row.ai_shown), ta_score=int(ta),
                           seconds=sec, saved_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}")]) \
            .to_csv(d / "log.csv", mode="a", header=False, index=False)
        st.rerun()
    st.caption("No going back: each answer is graded once, so the time is clean. Closing the tab is fine; resume later.")
    if st.button("Pause (close session)"):
        ss.study = None
        st.rerun()


# ---------- 4. Results ----------
else:
    st.header("4. Results: how much TA time does GradePilot save?")
    counts = S.assignment.value_counts().sort_index()
    c1, c2 = st.columns(2)
    assignment = c1.selectbox("Batch", ["All"] + list(counts.index), key="res_a")
    model = c2.selectbox("Cheap AI grader", list(MODELS), key="res_m")
    R = ranking(assignment, model)
    gold = S.set_index("answer_id")
    g = R.answer_id.map(gold.rater_1).astype(int).values
    ai = R.ai.astype(int).values
    hi = int(R.score_max.max())
    order = R.sort_values("ta_rank").index.values
    rng = np.random.default_rng(1710)
    rows = []
    for pct in range(0, 51, 5):
        k = int(round(pct / 100 * len(R)))
        f = ai.copy(); f[order[:k]] = g[order[:k]]
        rows.append(dict(pct=pct, order="GradePilot (doubtful first)", qwk=gp.qwk(f, g, hi)))
        vals = []
        for _ in range(20):
            idx = rng.permutation(len(R))[:k]
            f = ai.copy(); f[idx] = g[idx]; vals.append(gp.qwk(f, g, hi))
        rows.append(dict(pct=pct, order="Random", qwk=float(np.mean(vals))))
    P = pd.DataFrame(rows)
    human = gp.qwk(R.answer_id.map(gold.rater_2).astype(int), g, hi)
    lines = alt.Chart(P).mark_line(point=True).encode(
        x=alt.X("pct:Q", title="TA reads this % of answers"), y=alt.Y("qwk:Q", title="Agreement with rater 1 (QWK)", scale=alt.Scale(zero=False)),
        color=alt.Color("order:N", title=None, legend=alt.Legend(orient="bottom")))
    rule = alt.Chart(pd.DataFrame({"y": [human], "label": ["A second human grades everything"]})).mark_rule(strokeDash=[6, 4], color="gray").encode(y="y:Q")
    text = alt.Chart(pd.DataFrame({"y": [human], "x": [50], "t": [f"second human: {human:.3f}"]})).mark_text(align="right", dy=-6, color="gray").encode(x="x:Q", y="y:Q", text="t:N")
    st.altair_chart(alt.layer(lines, rule, text), use_container_width=True)
    st.caption("Reviewed answers take rater 1's score (simulation, as in the project). Random order = mean of 20 draws. "
               "Computed live from saved AI scores; no API calls.")

    st.subheader("Project headline (guarantee mode, from the project report)")
    st.caption("Copied from the main README, Section 4.1 (100 simulated draws), not recomputed here. "
               "Caution: the 'independent truth' columns compare the two rows against slightly different truths "
               "(README Section 6.2, limitation 5).")
    st.dataframe(pd.DataFrame([
        ["ASAP", "15%", 0.839, 0.915, 0.840, 0.821, 0.95],
        ["ASAP", "30%", 0.886, 0.915, 0.879, 0.821, 0.95],
        ["Mohler", "6.5%", 0.540, 0.434, 0.755, 0.737, 0.29],
        ["Mohler", "16.5%", 0.599, 0.434, 0.687, 0.737, 0.29],
        ["Powergrading", "10%", 0.882, 0.818, 0.848, 0.849, 0.04],
    ], columns=["dataset", "TA reads", "QWK official: workflow", "QWK official: TA only", "QWK indep. truth: workflow",
                "QWK indep. truth: TA only", "API $ / 100 answers"]), hide_index=True, use_container_width=True)

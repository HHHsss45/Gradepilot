# GradePilot web app

A Streamlit screen on top of `gradepilot/gradepilot.py`, priority mode, Mohler demo data. No API calls: it reads AI scores
that were already computed. Grading and routing logic stays in `gradepilot.py`; the app only calls it.

## Screens
1. **Start** - pick a batch (all Mohler answers or one assignment), the cheap AI grader, and the TA budget. "Grade and rank"
   runs `route` (priority mode) and shows how sure the AI is.
2. **Review queue** - the TA reads the most doubtful answers first and types a score. The AI score can be hidden
   (anchoring). "Demo shortcut" fills the rest with the dataset's first human rater, as in the project's simulation.
3. **Report** - runs `finalize`; shows where final scores came from, agreement with rater 1 (demo only), the consensus
   queue, and downloads.
4. **Results** - for the presentation: agreement vs. TA budget, GradePilot order vs. random order, plus the project's
   headline table (copied from the main README, not recomputed).
5. **TA study** - a real person grades the first answers of the review queue (default 40, AI score shown for half, hidden
   for half, random order). Saves score and seconds per answer to `study/logs/<participant code>_<time>/`. Analyse all sessions with
   `python scripts/50_ta_study.py` -> `study/results/ta_study_v1.txt`.

## Run
```bash
cd Gradepilot
cp -R demo/mohler_data data              # only if data/ is missing
pip install -r requirements.txt
streamlit run app/app.py --server.address localhost
```
Runs write to `app_out/` (ignored by git).

## Not implemented
Guarantee mode (calibration sample, A/B/C/N diagnosis card), consensus discussion screen, upper model, real API grading,
ASAP/Powergrading data (licence: local only), multi-TA use.

## TA study data in this repository
`study/logs/P1/` is the one session run for the project (one team member, 40 answers; renamed to a participant code).
`study/results/ta_study_v1.txt` and `ta_study_v1.png` are the outputs of `scripts/50_ta_study.py` and
`scripts/51_ta_study_plot.py` on that session.

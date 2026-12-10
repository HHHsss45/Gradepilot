# GradePilot workflow

A short-answer grading workflow in which a cheap LLM grades every answer, a verifier estimates how likely each AI score is
to be right, and human TAs spend their time where it matters: a random calibration sample, the most doubtful answers,
and answers on which people are likely to disagree. An upper model re-grades doubtful answers only when the course
diagnosis shows that it helps.

The idea behind it: the professor's intended score is the target; TAs and LLMs are both imperfect proxies for it. The
workflow uses the cheap proxy for clear-cut answers, keeps humans for judgement, discussion and consensus, and makes the
remaining uncertainty explicit.

## Two modes

| | priority mode | guarantee mode |
|---|---|---|
| when | ordinary class sizes (e.g. 30 students x 5 questions) | large batches: the calibration sample is about 10% of the batch or less (about 1,000+ answers: large lectures, common exams across sections, standardised tests) |
| TA input before routing | none | grades a random calibration sample of this batch (default 100) |
| what you get | answers ranked by P(AI score correct); the TA reviews from the top | course diagnosis, automatic acceptance with an error guarantee, ranked review queue |
| promise | none (ranking only) | with probability >= 1 - delta, at most alpha of this batch's answers carry a wrong automatic score |

The guarantee is a promise about the batch the calibration sample came from. It was tested and does **not** transfer
from earlier assignments or other questions (project log, step 12), and it is not a per-question promise.

## Course diagnosis (guarantee mode, from the calibration sample only)
Checked in this order (thresholds fixed in advance, project log step 11):
- **C - systematic difference**: AI scores differ from the TA's by >= 10% of the maximum on average (95% CI excludes 0).
  The instructor decides: keep the AI scores, align them to the TA's standard (a second score file is produced), or revisit the rubric.
- **A - automatic**: exact agreement with the TA >= 90%: rely on automatic acceptance.
- **B - upper model**: the upper model agrees with the TA better than the cheap model by >= 0.05 QWK on the calibration
  sample: answers that are not auto-accepted go to the upper model.
- otherwise **N**: cheap model plus TA review.

## Steps
```
# 0. grade with the cheap model and the verifier (API cost; project scripts)
python3 scripts/04_grade_llm.py --model openai/gpt-6-luna --tag <run> --input answers.csv --examples examples.csv
python3 scripts/23_jev.py                       # Jev: P(grader's score correct)
# 1. (guarantee mode) calibration sample for the TA
python3 gradepilot/gradepilot.py sample --answers answers.csv --out calibration_todo.csv
#    -> TA fills ta_score; for diagnosis B also grade these 100 with the upper model (scripts/04 with the opus model)
# 2. route
python3 gradepilot/gradepilot.py route --mode guarantee --answers answers.csv --grades <run>/graded.csv \
    --jev <jev>/parsed.csv --jev-field jev_gpt_ok --opus <opus>/graded.csv --ta calibration_todo.csv --out out/route
#    -> out/route/diagnosis.json, routing.csv (route + TA review rank), opus_todo.csv if upper-model scores are missing
# 3. TA reviews answers in ta_rank order as far as the budget allows; append them (answer_id, ta_score, calibration=0)
# 4. finalize
python3 gradepilot/gradepilot.py finalize --answers answers.csv --grades <run>/graded.csv --jev <jev>/parsed.csv \
    --jev-field jev_gpt_ok --opus <opus>/graded.csv --ta ta_scores.csv --routing out/route/routing.csv --out out/final
#    -> final_scores.csv (+ final_scores_ta_aligned.csv for diagnosis C), consensus_queue.csv, report.md
```
Priority mode: `route --mode priority [--opus-pct 20]` with no TA file; then steps 3-4.

## Demo without API calls
`simulate` replays the workflow on the project data, with the first human rater standing in for the TA:
```
python3 gradepilot/gradepilot.py simulate --dataset asap --mode guarantee --budget 0.10 --out demo/asap
python3 gradepilot/gradepilot.py simulate --dataset mohler --unit E04 --mode priority --budget 0.40 --out demo/e04
```
Saved runs: `data/demo_v1/` (one draw each; the averages over 100 draws are in `data/analysis/wf_guarantee_v1.txt`
and `wf_priority_v2.txt`).

## Requirements
Python 3.10+, numpy, pandas, scipy. LLM calls go through OpenRouter (`OPENROUTER_API_KEY` in `.env`).
Data files are not in the repository (licences of ASAP-SAS, Mohler, Powergrading); see the main README for how to obtain them.

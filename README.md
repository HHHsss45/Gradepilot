# GradePilot: An AI Grading Workflow That Sends TAs Only the Answers They Need to See

**Summary**

- A low-cost AI model grades every answer first, and TAs look only at the answers the AI is most likely to have graded wrong.
- Likely-wrong answers are found with a verifier model (Jev) that gives "the probability that this AI score is correct"; TAs review answers from the lowest probability up. (When the number of answers to grade is large, the TA first grades a random sample of 100 answers, which sets a threshold; answers above it are accepted automatically with a statistical guarantee on the error rate.)
- In simulations on three public grading datasets (Section 2.1), TAs read only 6.5–15% of the answers and still reached accuracy similar to or better than "another TA grades everything."
- However, the result depends on what is taken as the correct score: when the official score (the score of the first rater recorded in the data) is taken as correct, the workflow was lower on one dataset (ASAP) than a second TA grading every answer.

---

## 1. Introduction

### 1.1 Problem
For both team members, the hardest part of being a TA was grading exams. Grading short written answers takes a long time, and human raters often disagree. In the data used in this project, the share of answers on which two people gave exactly the same score ranged from 52% to 96% depending on the dataset. Because human grading is both time-consuming and limited in consistency, LLM grading is a natural alternative. An LLM can grade thousands of answers quickly against the same criteria at low cost (the low-cost models in this project cost about $0.01–0.03 per 100 answers). When the same answer was graded again, its score also matched more often than two humans' scores did (Section 4.4). But LLM grading still makes errors, and one cannot tell in advance where they will occur, so it cannot be trusted with all of the grading. We therefore designed a human-in-the-loop workflow in which the AI grades first and people step in only on the answers that need them.

### 1.2 Question
> When an AI grades first, **which answers, and how many,** must a TA review to keep accuracy close to all-human grading?

The focus of this project is therefore not "how well can AI grade" but **error prediction and the allocation of human review**. AI grading accuracy changes with every new model, but we expected a structure that decides "which answers a person should see" to remain usable as models change. We accordingly evaluated **accuracy against the share of answers a TA reads**, not AI-only QWK (agreement between human and AI scores, Section 1.3).

### 1.3 Success criteria

- QWK ≥ 0.70, and **a gap of at most 0.10 from human–human QWK**. We followed a criterion widely used in evaluating automated scoring (Williamson, Xi & Breyer, 2012).
- **QWK** (quadratic weighted kappa) measures how well two sets of scores agree. 0 is chance-level agreement and 1 is perfect agreement. Larger score differences are penalized more, so a 3-point miss counts as worse than a 1-point miss. It is the official metric of the ASAP competition (Section 2.3).
- There are always two baselines.
    - ① **Accuracy baseline, "another TA grades everything" (TA only)**: is the result as accurate as having a person grade every answer, as is done today?
    - ② **Selection baseline, "the same TA effort spent on random answers"**: does the accuracy gain come from the TA reading answers at all, or from picking out the suspicious ones?

### 1.4 Perspective
A TA, too, is a **proxy** carrying out the instructor's intent, and in that sense is not fundamentally different from an LLM. The goal, then, is not for AI to replace people, but for cheap AI to handle the clear-cut answers quickly so that people can focus on subjective judgment, discussion and agreement. This perspective shapes the design that follows.

---

## 2. Data and evaluation criteria

### 2.1 Data

| Dataset | Content | Questions | Evaluated answers | Answer length (median) | Human raters |
|---|---|---|---|---|---|
| ASAP-SAS (hereafter ASAP; Automated Student Assessment Prize – Short Answer Scoring: the short-answer track of an automated scoring competition held by the Hewlett Foundation on Kaggle in 2012) | US secondary-school science and English short answers | 10 | 999 | 39 words | 2 |
| Mohler (Mohler et al., ACL 2011) | University data structures course, 10 problem sets (Mohler's groups of questions) | 81 (62 evaluated) | 1,535 | 16 words | 2 |
| Powergrading (hereafter PG; Basu et al., TACL 2013) | Citizenship-test-style short answers (US) | 10 | 1,000 | 3 words | 3 |

The evaluated answers are those that also have scores from the upper-tier AI model (opus). The data quality check removed 40 ASAP answers with transcription errors.

### 2.2 Two kinds of "correct score"
This distinction is needed to read the results.

- **Official score**: the score of the first rater (rater_1). In the simulation this score is treated as the TA's grade (no real TAs were used).
- **Independent truth**: a hidden true score estimated from human scores only (Dawid–Skene latent truth). It is less tied to the habits of a particular TA (for example, leniency).

The two can lead to different conclusions. On Mohler, the TA (rater_1) gave systematically higher scores than the other rater (an author of the paper) and the AI models. When the hidden true score is estimated (this estimate includes one AI vote), it differs from the official score on 44% of Mohler answers and 6% of ASAP answers. On Mohler, therefore, "aligning with the TA moves away from the independent truth" (Section 5.3).

> **Limitation.** Mohler has only two human raters, so when they disagree the data alone cannot say who is more accurate. The hidden-truth estimate relies on a prior and on one AI vote, and it is not independent evidence from the observation that the AI scores lower than the TA. It should therefore be read not as "the TA was wrong" but as "the TA and the other raters use systematically different standards." We did not check whether the direction is the same in each Mohler problem set.

### 2.3 Metrics

- **QWK** (quadratic weighted kappa): the official ASAP-SAS metric. 1 means perfect agreement.
- **Share of answers a TA reads**: (calibration sample + reviewed answers) / all answers. The calibration sample is 100 answers that the TA draws at random from the same batch and grades before grading begins; it is the basis for the automatic acceptance threshold and the course diagnosis (Section 3.2). TA time was not measured (Section 6.2).
- **AUROC**: how well an error signal separates wrong scores from correct ones. It is the probability that, for one wrong and one correct answer chosen at random, the signal rates the wrong one as more suspicious. 0.5 is chance level and 1 is perfect (Hanley & McNeil, 1982).

### 2.4 Models used

| Model (OpenRouter ID) | Provider | Tier | Use |
|---|---|---|---|
| `openai/gpt-6-luna` | OpenAI | Low-cost | First-pass grading (main model) |
| `anthropic/claude-haiku-5.5` | Anthropic | Low-cost | First-pass grading (comparison model) |
| `deepseek/deepseek-v4.1-flash-1017` | DeepSeek | Low-cost | Pilot only |
| `anthropic/claude-sonnet-5.5` | Anthropic | High-cost | Pilot only |
| `anthropic/claude-opus-5.5` | Anthropic | High-cost | Re-grading suspicious answers, upper reference |
| `typesafe/jev-1.14` (Jev) | TypeSafe | Verifier | p, "the probability that this score is correct" |

- All models were called through the OpenRouter API. Grading models ran at temperature 0 and answered in JSON (score, rationale, confidence).
- Jev does not generate text; it is a decision model that answers a question of fixed form with a probability. We used the probability of "Is this rater's score exactly the score a trained human would give?" The provider describes its probabilities as calibrated, but this report relies only on values we measured on our own data.

---

## 3. Methods

### 3.1 How we got there (summary; details and numbers for each experiment are in Appendix 1)
Each step is summarized by what we learned and why it led to the next step.

1. **Data preparation and pilot**: we converted the three datasets to a common format and, in a 90-answer pilot, compared five AI models and three prompts (no examples / examples drawn from the data / official scoring examples).  
   → Examples raised accuracy, but no combination came within 0.10 of humans on ASAP. **AI-only grading is not enough; we need to know where the AI goes wrong.**
2. **Main grading run and human baseline**: we graded 4,535 answers with two low-cost AI models, and part of them with the upper-tier AI model (opus).  
   → The AI's standing differed by dataset: above humans on Powergrading, below humans on ASAP, and on Mohler even agreement between humans was low. **A large part of the AI's errors were concentrated where the "correct score" itself was unstable.**
3. **Error prediction**: we compared which signal best tells us "this score is wrong."  
   → The AI's self-reported confidence was strongest (the verifier model Jev, tested later, was similar or slightly better); it also worked on unseen questions and halved TA review. It could also predict answers on which humans would disagree. **Could sending suspicious answers to the upper-tier model first reduce TA work further?**  
   \* Why Jev became the main signal: its ability to pick out errors and the final accuracy (QWK difference of 0.01 or less) were similar to self-reported confidence, but its probability values could be trusted as probabilities. gpt's self-reported confidence averaged 0.92 while its actual accuracy on ASAP was 0.66, a large overconfidence (calibration error ECE: ASAP 0.26, Mohler 0.32). Jev's ECE was small, at 0.05 and 0.14, so the same threshold means the same thing regardless of the grading model. Under the same guarantee, its auto-accept rate on Mohler was also higher (42% vs 27% with haiku). Jev needs a separate call, which costs input tokens ($0.042 per million tokens; output is free), but this came to $0.003–0.01 per 100 answers ($0.27 for all 4,535 answers in this study), which was negligible. The final workflow therefore uses Jev as its main signal.
4. **Cascade and Jev**: we tested a three-stage cascade, low-cost model → opus (upper-tier model) → TA, and the verifier question Jev.  
   → The gain from opus was clear only on ASAP, and Jev reduced the share of answers sent to opus. On the first 299 answers, "sending suspicious answers to opus reaches the success criterion without the TA reviewing a single answer," but at 999 answers about 5% TA review was needed. **We need a way to guarantee statistically "when an AI score can be trusted as is."**  
   \* As a result, the final design does not make opus a fixed stage; opus re-grades the answers that were not auto-accepted only in courses where the course diagnosis shows opus agreeing with the TA clearly better than the low-cost model.
5. **Using TA labels, and the guarantee**: when a TA grades k answers (for example, 10) on a new question, we tested how to use those scores (hereafter "TA labels") in AI grading, and whether Learn-then-Test can guarantee automatic acceptance.  
   → The guarantee was possible with a TA sample of about 100 answers. But we found that correcting the AI with TA labels also teaches it that TA's habits. **What to align with should be decided not by a machine but by people, and ultimately by whoever set the question.**  
   \* Learn-then-Test (LTT, Angelopoulos et al., 2021): a statistical method for choosing the cutoff (threshold τ) above which AI scores are accepted as is. For each candidate τ, the null hypothesis is "with this τ, wrongly accepted answers exceed α (10%)"; these are tested in turn on the TA-graded calibration sample, and only rejected τ are used. As a result, "wrongly auto-accepted answers ≤ 10%" is guaranteed with 95% probability (only within the batch the calibration sample was drawn from).
6. **Integrated evaluation**: we ran the slimmed-down pipeline from start to finish in one pass.  
   → The same pipeline relied mainly on different stages depending on the dataset. PG ended mostly in auto-acceptance, ASAP needed opus re-grading and TA review, and on Mohler the AI and the TA used systematically different grading standards, so human judgment and agreement were needed. **Rather than fixing the route in advance, choose it with a "course diagnosis" on the calibration sample.**
7. **Validating the final workflow**: we checked whether it fits real courses.  
   → The 100-answer calibration sample needed for the guarantee is too many for an ordinary course. If an assignment has only 100–200 answers, calibration alone has the TA read 50–100% of them. We therefore tried reusing the calibration from one Mohler problem set on the next, but the AI's error patterns differed between problem sets and the guarantee broke. In the end we split the workflow into a "priority mode" for ordinary courses (a review order only, no calibration, no guarantee) and a "guarantee mode" for when the total number of answers to grade is large enough that 100 answers is not a burden.

### 3.2 Final workflow

Figure F1-a below shows guarantee mode. The role table applies to both modes; the course diagnosis is run only in guarantee mode, which has a calibration sample. The flow of priority mode is in Section 3.3 (Figure F1-b).

**Figure F1-a. GradePilot workflow (guarantee mode)**

```mermaid
flowchart TD
    A[All student answers] --> B[Low-cost AI model grades all<br/>gpt-6-luna]
    B --> C[Jev: probability p that this score is correct]
    C --> D[Calibration sample: TA grades<br/>100 random answers from the same batch]
    D --> E[From the calibration sample:<br/>course diagnosis + threshold τ]
    E -.->|Diagnosis C: mean AI–TA score gap ≥ 0.10| R[Report to the instructor<br/>choose 'as is' or 'TA-aligned'<br/>default: as is]
    E --> F{p ≥ τ ?<br/>Learn-then-Test}
    F -->|yes| G[Auto-accept<br/>keep the low-cost model score]
    F -->|no| H{Diagnosis B?<br/>opus agrees with the TA<br/>by QWK 0.05 or more better<br/>than the low-cost model}
    H -->|yes| I[opus re-grades]
    H -->|no| J[Keep the low-cost model score]
    I --> K[TA review<br/>lowest opus confidence first]
    J --> L[TA review<br/>lowest p first]
    K --> M{Consensus queue?<br/>TA changed the score a lot, or<br/>opus and low-cost scores differ a lot}
    L --> M
    M -->|yes| Q[Two people or rubric discussion]
    M -->|no| N[Final scores + course report]
    Q --> N
    G --> N
```

\* With diagnosis A (exact AI–TA agreement ≥ 0.90), opus is not used and the workflow relies on auto-acceptance.

\*\* "A lot" in the consensus queue condition means a difference of at least 40% of the maximum score (how far the TA changed the AI score, or the gap between the opus and low-cost model scores).

\*\*\* The TA reviews in the order above for as many answers as the review budget allows.

\*\*\*\* Priority mode has no calibration sample and no τ; all answers are sorted by p from lowest, and the TA reviews from the top (Figure F1-b).

| Stage | Who | Key points |
|---|---|---|
| First-pass grading | Low-cost AI model (gpt-6-luna) | Few-shot prompt (a prompt that includes example answers for the same question scored by humans)<br>Input: question (ASAP includes the reading passage), scoring criteria (ASAP rubric / Mohler model answer / PG list of accepted answers), score range, example answers, student answer<br>Settings: temperature 0, JSON output (score, rationale, confidence) |
| Probability of correctness p | Jev verifier question | Probability of "Is this rater's score exactly the score a trained human would give?" Interpretive advantage: the same threshold τ means the same thing regardless of the model |
| Calibration sample | TA, 100 answers from the same batch | Basis for the guarantee and the course diagnosis. Breaks if borrowed from another assignment (Section 5.4) |
| Course diagnosis | Rules fixed in advance | Table below |
| Auto-accept | Learn-then-Test | Guarantees with 95% probability that "wrongly auto-accepted answers in this batch ≤ 10%" (α = 0.10, δ = 0.05) |
| Re-grading | Upper-tier AI model (opus) | Only with diagnosis B |
| Review | TA | Answers sent to opus: lowest opus self-reported confidence first; the rest: lowest p first (replaced after testing in Section 5.5) |
| Agreement | Two people / rubric discussion | Answers changed a lot in TA review, or answers on which the two models' scores differ a lot |

**Course diagnosis rules** (calibration sample of 100 only, checked in the order C → A → B → N)

| Type | Condition | Action |
|---|---|---|
| C | Mean AI−TA difference (relative to the maximum score) ≥ 0.10, with a 95% interval excluding 0 | Report to the instructor. Default is 'as is'; a 'TA-aligned' version is provided as well |
| A | Exact AI–TA agreement ≥ 0.90 | Rely on auto-acceptance |
| B | QWK(opus, TA) − QWK(low-cost, TA) ≥ 0.05 | Send the remaining answers to opus |
| N | Otherwise | Low-cost scores + TA review |

⚠ The thresholds were set after seeing the results (post hoc). See Section 6.2, limitation 2.

### 3.3 Two modes

Users can choose the mode, but in general priority mode is used when the total number of answers to grade for one assignment or exam is under 1,000.

- **Priority mode (default)**: ordinary courses with about 100–200 answers per assignment. Provides a review order only, with no calibration and no guarantee.
- **Guarantee mode (conditional)**: when the total number of answers to grade is about 1,000 or more, so that 100 calibration answers are 10% of the total or less.

**Figure F1-b. GradePilot workflow (priority mode)**

```mermaid
flowchart TD
    A[All student answers] --> B[Low-cost AI model grades all<br/>gpt-6-luna]
    B --> C[Jev: probability p that this score is correct]
    C --> D[Sort all answers by p, lowest first<br/>no calibration sample or threshold]
    D --> E{Use opus?<br/>optional; share x% set by the user}
    E -->|yes| F[opus re-grades the x%<br/>with the lowest p]
    E -->|no| G[Low-cost model scores for all answers]
    F --> H[TA review order<br/>answers sent to opus: lowest opus confidence first<br/>the rest: lowest p first]
    G --> H
    H --> I[TA reviews from the top as time allows<br/>the rest keep their AI scores]
    I --> J{Consensus queue?<br/>TA changed the score a lot, or<br/>opus and low-cost scores differ a lot}
    J -->|yes| K[Two people or rubric discussion]
    J -->|no| L[Final scores + course report]
    K --> L
```

*Unlike guarantee mode, there is no automatic acceptance threshold (τ) and no course diagnosis. It does not guarantee an error bound; it only says "where to look first."*

### 3.4 Simulation method
Instead of real TAs, answers reviewed by the TA are replaced with the rater_1 score from the existing data. Guarantee mode redraws the calibration sample 100 times and averages. API calls were made once during the experiments, and the workflow evaluation is recomputed from the stored scores only (no new API cost).

---

## 4. Results

### 4.1 Main table: guarantee mode (gpt-6-luna + Jev, α = 0.10, 100 calibration answers, mean of 100 runs)

| Dataset | Method | Share a TA reads | QWK (official score) [95% interval] | QWK (independent truth) | API $/100 answers |
|---|---|---|---|---|---|
| **ASAP** | TA only | 100% | 0.915 | 0.821 | 0 |
| | Low-cost only / opus only | 0% | 0.745 / 0.812 | 0.756 / 0.816 | 0.03 / 1.56 |
| | **Workflow** | 10% | 0.815 [0.71, 0.88] | 0.817 | 0.95 |
| | **Workflow** | 15% | **0.839** [0.74, 0.90] | **0.840** | 0.95 |
| | **Workflow** | 30% | 0.886 [0.80, 0.93] | 0.879 | 0.95 |
| | Same effort, random review | 10 / 15 / 30% | 0.770 / 0.782 / 0.820 | 0.777 / 0.787 / 0.820 | 0.03 |
| **Mohler** | TA only | 100% | 0.434 | 0.737 | 0 |
| | Low-cost only / opus only | 0% | 0.467 / 0.552 | 0.771 / 0.762 | 0.01 / 0.51 |
| | **Workflow** | 6.5% | 0.540 [0.44, 0.64] | **0.755** | 0.29 |
| | **Workflow** | 16.6% | 0.599 [0.48, 0.73] | 0.687 | 0.29 |
| | Same effort, random review | 6.5 / 16.6% | 0.484 / 0.514 | 0.761 / 0.743 | 0.01 |
| **Powergrading** | TA only | 100% | 0.818 | 0.849 | 0 |
| | Low-cost only / opus only | 0% | 0.869 / 0.875 | 0.842 / 0.882 | 0.01 / 0.34 |
| | **Workflow** | 10% | 0.882 [0.83, 0.93] | **0.848** | 0.04 |
| | Same effort, random review | 10% | 0.882 | 0.849 | 0.01 |

- [95% interval]: the 2.5–97.5 percentile interval combining random draws of the calibration sample (100 runs) and a question-level bootstrap. The independent-truth column shows means only.
- Auto-accept rate (share of answers accepted with p ≥ τ without passing through the TA or opus): ASAP 30%, Mohler 43%, Powergrading 90%. Share sent to opus: ASAP 44%, Mohler 39%, PG 0%.
- Guarantee violation rate (share of runs with wrongly auto-accepted answers > 10%): 0.00–0.04, within the 0.05 target.
- **Interpretation**: even with 85–94% less TA reading, the workflow matches or exceeds "TA only" on the independent truth. But compared with spending the same effort on random answers, the clear gain is **on ASAP only** (around +0.05). On Mohler and PG the low-cost model is already at human level, so where the TA looks made little difference, and on Mohler random review was even slightly higher on the independent truth (0.761 vs 0.755).

### 4.2 Priority mode and Figure F2

![F2](figures/f2_ta_load_vs_qwk.png)

**Figure F2.** (a) ASAP, priority mode (no calibration, no opus). In suspicion order, the TA reaches the success line (human − 0.10 = 0.815) after reviewing 15%; random order needs 30%. Human level (0.915) is reached at 45% in suspicion order and 70% in random order. Both lines reach 1.0 at 100% because in the simulation the TA score is the official score (rater_1). (b) Guarantee mode, QWK on the independent truth. Numbers above the blue bars are the share a TA reads. On ASAP the workflow is clearly higher than the same amount of random review, but on Mohler random review (gray) is slightly higher, and on PG all three are nearly the same.

- **Per Mohler problem set (real course scale, 100–196 answers per problem set)**: in 7 of 10 problem sets, using AI scores alone with no TA review already matched or exceeded "another TA grades everything" (on the official score); the other 3 needed the TA to review 10–40% of the answers to reach that level. On the independent truth, AI ≥ human in 8 of 10 problem sets.
- **Powergrading**: AI scores alone, with no TA review, were already above human level.

### 4.3 Consensus queue
The consensus queue exists because answers on which even humans disagree are not settled by one more TA; two people need to look at them together, or the rubric needs to be improved.
The size of the queue is not set in advance; it is the number of answers that meet a condition fixed beforehand (the TA changed the AI score by at least 40% of the maximum score, or the opus and low-cost model scores differ by at least 40% of the maximum score).
The consensus queue held ASAP 6.5–9.9%, Mohler 1.8–7.3% and Powergrading 0.1% or less of the answers, depending on TA effort. Answers on which humans disagreed were more common in the queue than their base rate: 1.4–1.6 times on ASAP, 1.9–2.0 times on Mohler (theoretical maximum 2.1 times) and about 8 times on Powergrading (PG's queue had only 1–2 answers, so this is indicative only). The queue does pick out "answers that one more TA would not settle."

### 4.4 Consistency (exact agreement of scores for the same answer)

| | ASAP | Mohler | Powergrading |
|---|---|---|---|
| Between humans (rater_1 vs rater_2) | 0.868 | 0.524 | 0.955 |
| AI rerun (same answer twice) | 0.883 | 0.910–0.921 | 0.982–1.000 |

⚠ "Between two people" and "the same model twice" are different things. There is no data in which one person graded the same answer twice.

### 4.5 Sample output
Part of the course report that GradePilot produces (Powergrading, guarantee-mode demo):

```text
# GradePilot course report
- Mode: guarantee; answers: 1000; signal: jev
- Sources of final scores: auto_accepted 900, ta 100
- TA workload: 100 answers read (10.0% of the batch); upper model: 0 answers; API cost about $0.40 ($0.04 per 100 answers)
- Guarantee: threshold tau = 0.01; with probability >= 0.95, at most 10% of this batch's answers carry a wrong automatic score
- Course diagnosis: type A - AI agrees with the TA on most calibration answers: rely on automatic acceptance.
```

---

## 5. Failed experiments and the design changes they led to
We ran more than 40 experiments. Below are only **the failures that changed the final design**. The other experiments are summarized in Appendix 1.

### 5.1 Combining several signals was no better than confidence alone
As candidate error signals we tested disagreement between the two low-cost models, similarity to the model answer, and self-consistency (grading the same answer several times and checking whether the scores agree). The AI's self-reported confidence had the strongest AUROC, ASAP 0.73, Mohler 0.84–0.85 and PG 0.90–0.95 (Jev, tested later, was similar or slightly better: ASAP 0.743, Mohler 0.915), and a combined model made no difference on ASAP. Self-consistency was especially weak (AUROC ASAP 0.548 / Mohler 0.608 vs Jev 0.743 / 0.915). 82–84% of answers received the same score in all three gradings, but the error rate among them was 35–43%, so no threshold satisfied the guarantee and the auto-accept rate was 0%. **That repeated gradings of the same answer agree was not evidence that the score was correct.**

### 5.2 Optimism from a small sample
On 299 answers, opus passed the ASAP success criterion (QWK 0.828, gap from humans 0.086). With 999 answers it was 0.812 with a gap of 0.103, just missing the criterion. The same 299 answers were still at 0.828, and the 700 new answers were at 0.806. In the cascade (low-cost model → suspicious answers to opus → TA), too, the target was reached on 299 answers without the TA reviewing a single answer, but at 999 answers the TA had to review about 5% of them. From then on we rechecked every key result on large samples with repeated draws.

### 5.3 "Training" the AI on TA labels makes it resemble that TA
We built a method that, when a TA provides k labels on a new question, corrects the AI scores toward that TA (Bayesian learning). On Mohler, k = 10 alone raised QWK on the official score sharply, from 0.68–0.81 to 0.86–0.87. But on the independent truth it **dropped sharply**, from 0.69–0.74 to 0.38–0.45. Rather than learning the true score, the AI appears to have followed that TA's grading standard (a tendency to score higher than the other rater). The limitation in Section 2.2, that the independent-truth estimate is weak, applies to this interpretation as well.
→ **What to align with (that TA vs an objective truth) is a design choice, not something a machine should decide.** So when the final workflow finds such a gap (diagnosis C), it reports to the instructor and produces both results, with 'as is' as the default.

### 5.4 Borrowing the calibration sample from another assignment breaks the guarantee
To reduce TA effort, we applied the calibration from one Mohler problem set to the next. The guarantee violation rate averaged 0.15–0.30, and in 2–4 of 8 problem sets it was 0.7–1.0. A control of the same size was at 0.02–0.04. Two ASAP questions calibrated on other questions gave 0.48 and 0.94.
→ The guarantee holds **only for a calibration sample drawn from the same batch**. We therefore separated a priority mode for ordinary courses (no guarantee) from a guarantee mode for large-scale grading.

### 5.5 The TA review order we started with was no better than random
The TA review order in the final workflow had been carried over unchanged from the earlier cascade experiment (Section 3.1, step 4). It was "answers where the low-cost model and opus disagree first, and within them, lowest p first," and it had not been chosen by comparison with other orders. We therefore compared it under the same conditions with five other orders (including random). The original order beat random by only +0.001–0.003. After opus re-grading, the remaining errors are opus's errors, and the low-cost model's signal cannot detect them. **Lowest opus self-reported confidence first** was consistently best (on the ASAP official score, +0.012/+0.012/+0.020 at TA 5/10/20%, ahead in all 100 runs). The AUROC of opus confidence was ASAP 0.761, Mohler 0.894, PG 0.949. Following the decision rule fixed in advance, we replaced the order; the numbers in Section 4 are after the replacement.

---

## 6. Discussion

### 6.1 Assessment

- **What worked**: with far less TA reading, the workflow matched all-human grading on the independent truth. Errors in automatic acceptance can be bounded with a statistical guarantee, and we also identified when that guarantee breaks (when moved to another batch).
- **What fell short**: on the official score, ASAP is below humans (0.839 vs 0.915 at 15% TA, 0.886 at 30%). The gain from "choosing where to look by suspicion order" was clear only on ASAP; on Mohler and PG the low-cost model was already good enough that it made no difference compared with random review.
- **Most important finding**: a large part of the errors comes not from the AI but **from instability on the "correct score" side**. On answers where the two raters agreed, Mohler AI QWK rises from 0.40–0.47 to 0.74–0.84 (however, answers on which two people agree may be concentrated among easier answers, so part of this rise may reflect answer difficulty). That is why the last stage of the workflow is not "the TA fixes it" but "people reach agreement" (the consensus queue).

### 6.2 Limitations

1. **There was no validation with real TAs.** All results are simulations, and TA review was replaced with the rater_1 score from the existing data. We did not measure real TAs' anchoring (the tendency to follow the AI score they see) or time, and this setup favors results on the official score.
2. **The diagnosis thresholds are post hoc.** With ASAP + gpt the diagnosis is unstable, split between C 49% / B 34%, and the result splits in two, 0.829 vs 0.767, depending on whether opus is used. Changing the thresholds again would be another post hoc adjustment, so we did not change them.
3. **The data are narrow.** Three datasets, 82 questions, English short answers and short written responses. Design and evaluation used the same data (no dataset-level held-out validation). Mohler has 81 questions but one course and one TA.
4. **The auto-accept guarantee holds only for the batch as a whole.** "Wrongly auto-accepted answers ≤ 10% (with 95% probability)" is a guarantee about the share across the whole grading batch from which the calibration sample was drawn. Within that batch, individual assignments or questions can exceed 10%, and if the calibration sample is borrowed from another batch the guarantee does not hold (Section 5.4).
5. **The "independent truth" comparison has weaknesses.** It is estimated from two humans (three for PG), so on Mohler its discriminating power is weak. Also, the "TA only" row is computed against a truth estimate that drops rater_2 and adds one AI vote, so its baseline is not exactly the same as that of the workflow rows (recomputing on a common baseline is an open task).
6. **Variation between API calls in AI grading.** Calling the API again on the same answer with the same model, prompt and settings (temperature 0) can change the score. When 500 random answers were graded again, the share with exactly the same score was ASAP 88%, Mohler 91–92% and PG 98–100%, and dataset-level QWK moved by about ±0.03 (the cause is presumed to be model-internal reasoning that varies between calls; not verified). Results were computed from one run per model, so we do not claim superiority on differences smaller than 0.03. The [95% interval] in Section 4.1 does not include this variation either.
7. **Possible exposure of the evaluation data in LLM training.** opus reproduced some Mohler answers verbatim. However, we found no evidence that this inflated its scoring performance (opus ≈ low-cost model on the independent truth).
8. **The app implements only minimal functionality.** Considering API cost among other things, we reused AI results already graded and focused on the experiments and workflow design; the app was built only with the minimal functionality needed to show the flow (Section 8). Not every feature of the workflow is fully implemented in the app.

### 6.3 Implications and future work

1. **The question the experiments changed.** In LLM grading, the practical question is less "does AI grade as well as a person" than **"where should people spend their time."** With the same TA effort, results depended on where the TA looked (about +0.05 over random review on ASAP). However, this gain was clear only in courses where the low-cost model was still below humans.
2. **The premise "TA score = correct score" is weak.** A grading system should not quietly align systematic AI–TA differences to one side; it should show them to the instructor. What to align with is an educational judgment for the instructor. However, the evidence for this observation comes mainly from one course, Mohler.
3. **A single fixed pipeline does not fit.** The same flow split by course into mostly auto-acceptance (Powergrading), the upper-tier model plus TA (ASAP), and agreement on standards (Mohler). A short calibration sample per course to choose the route is needed. However, the thresholds that split the routes were set post hoc.
4. **Use the expensive model only when needed.** API cost per 100 answers was $0.04 for Powergrading, which used no upper-tier model, $0.29 for Mohler, which sent part of the remaining answers to the upper-tier model, and $0.95 for ASAP. The gain from the upper-tier model was clear on only one of the three datasets, ASAP.
5. **Simpler uncertainty signals worked better.** Self-reported confidence and the verifier model's probability picked out errors better than agreement among repeated gradings or a combination of signals. However, self-consistency compared only three gradings per answer (the original plus two more). Prior work (Korthals et al., 2026) graded 20 times, so the small number of repetitions may be one reason for the weak result.
6. **The human role shifts.** The work left for people is not grading every answer but providing example answers (answers with scores attached) and rubrics that show the grading standard, random checks, reviewing the most suspicious answers, and agreeing on standards for answers on which even humans would disagree. In this project, too, the AI grading prompt included example answers scored by humans (Appendix 1, A2). However, we did not measure how real TAs work under this division of roles.
7. **Future work ①: validate with real TAs.** All results here were simulations (Section 6.2, limitation 1). In a real course, TAs should review in the order GradePilot sets, and review time, the tendency to follow the AI score (anchoring) and the accuracy of the final scores should be measured.
8. **Future work ②: validate the fixed rules on new data.** The course diagnosis thresholds were set post hoc, and design and evaluation used the same three datasets (Section 6.2, limitations 2 and 3). With the current rules and thresholds unchanged, the workflow should be re-evaluated on data from courses, languages and answer formats not used here.

---

## 7. How to reproduce

### 7.1 Quick start (no API key or private data needed)
```bash
git clone https://github.com/HHHsss45/Gradepilot.git
cd Gradepilot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp -R demo/mohler_data data          # only if there is no full data/ folder
python3 gradepilot/gradepilot.py simulate --dataset mohler --mode guarantee --budget 0.10 --out demo_out/mohler
cat demo_out/mohler/final/report.md
```
The Mohler data and the AI scores produced on it are included in `demo/`, so the commands above reproduce the result. The Mohler data are licensed under CC BY 4.0 (copying, modification and redistribution are allowed with attribution); the source and the changes we made are in [`demo/mohler_data/README.md`](demo/mohler_data/README.md).

### 7.2 ASAP and Powergrading
Because of their licenses, this repository does not contain the original data of these two datasets, files derived from them, or the text of their questions and answers (the Powergrading license allows publishing results but prohibits including a material portion of the data). Where to get them, where to put them, the order to run things in and the steps that need an API are in [`docs/DATA_SETUP.md`](docs/DATA_SETUP.md). Once downloaded, use `--dataset asap` or `--dataset powergrading` in the `simulate` command above.

### 7.3 Map of key scripts

| Script | What it does | API cost |
|---|---|---|
| `scripts/04`, `20`, `23`, `37` | AI grading, Jev and opus calls | Yes (OpenRouter key required) |
| `scripts/45_workflow_priority_v3.py` | Priority mode evaluation | None |
| `scripts/46_workflow_guarantee_v2.py` | Guarantee mode evaluation (table in Section 4.1) | None |
| `scripts/44_calibration_transfer.py` | Calibration transfer failure (Section 5.4) | None |
| `scripts/48_review_order.py`, `49_opus_confidence.py` | Review order check (Section 5.5) | None |
| `scripts/47_tool_check_v2.py` | Whether GradePilot (gradepilot.py) reproduces the evaluated design | None |
| `scripts/92_showcase_figures.py` | Figure F2 and the number sheet for this document | None |

---

## 8. App development

The workflow in Section 3.2 runs as a command-line tool (`gradepilot/gradepilot.py`). To show how a TA would use it, we built a small web app on top of it. We also used the app for the only test in this project with a real person grading (Section 8.3).

A 30-second demo video is at https://youtu.be/KSVsre4LvjM.

### 8.1 What the app does

- **Stack**: Streamlit (`app/app.py`). The app calls `gradepilot.py` (`load`, `route`, `finalize`, `qwk`) and does not re-implement grading or routing, so the app and the analyses give the same numbers.
- **Scope**: priority mode (Section 3.3) on the Mohler demo data. It reads the AI scores already in `demo/` (Section 7.1), so it needs no API key and makes no API calls.

| Screen | What the TA sees |
|---|---|
| 1. Start | Pick a batch (all 1,535 Mohler answers or one assignment), the low-cost model and the TA budget (the share of answers the TA reads). "Grade and rank" runs `route` and shows P, the probability that each AI score is correct. |
| 2. Review queue | The answers with the lowest P come first. The TA reads the question, reference answer and student answer, and types a score. The AI score and its reason can be hidden to avoid anchoring. A demo shortcut fills the rest with rater 1, as in the simulation. |
| 3. Report | Runs `finalize`: final score per answer and where it came from (AI kept or TA), agreement with rater 1, the consensus queue (Section 4.3), and CSV downloads. |
| 4. Results | Agreement vs. TA budget, review in GradePilot order vs. random order, computed live from the saved AI scores, plus the headline table from Section 4.1 (copied, not recomputed). |
| 5. TA study | A real person grades the top of the review queue, with the AI score shown for a random half. The app logs the score and seconds for each answer (Section 8.3). |

### 8.2 How to run

```bash
cd Gradepilot
cp -R demo/mohler_data data          # only if there is no data/ folder
pip install -r requirements.txt      # includes streamlit, altair, matplotlib
streamlit run app/app.py --server.address localhost
```
Runs are written to `app_out/` (ignored by git). Details are in [`app/README.md`](app/README.md).

### 8.3 TA study: one real person in the review queue

**Why.** The simulation copied rater 1's score into every reviewed answer, so it never measured how long review takes or whether seeing the AI score pulls the TA toward it (Section 6.2, limitation 1).

**Design.** One team member (participant P1) graded the 40 most doubtful Mohler answers for gpt-6-luna (lowest P first) in screen 5. The order was random, and the AI score and its reason were shown for a random 20 and hidden for the other 20 (seed 1710). The app saved the score and the seconds per answer. Data: `study/logs/P1/`. Analysis: `scripts/50_ta_study.py` and `scripts/51_ta_study_plot.py` → `study/results/ta_study_v1.txt` and `ta_study_v1.png`.

| Condition | n | Median seconds | Gave exactly the AI's score | Matched rater 1 exactly |
|---|---|---|---|---|
| AI score hidden | 20 | 27.6 | 25% | 10% |
| AI score shown | 20 | 58.8 | 40% | 30% |
| All | 40 | 36.1 | 33% | 20% |

![TA study](study/results/ta_study_v1.png)

- **Time.** The median was 36 seconds per answer. At that rate, the review queue at a 10% budget (154 answers) is about 1.5 hours, against about 15 hours to read all 1,535 answers. Queue answers are the hardest ones, so 36 s is probably an overestimate for grading everything.
- **Anchoring.** With the AI score shown, P1 gave exactly the AI's score 40% of the time, against 25% with it hidden (+15 points, permutation p = 0.26). This is the direction anchoring predicts, but it is not significant.
- **Why we make no speed claim.** Shown answers were slower (59 vs. 28 s), but shown screens also had the AI's reason to read, and 12 of the 20 shown answers fell in the first half of the session. The first 10 answers took a median of 71 s and the last 10 took 23 s. In the second half alone, the gap was small (27 vs. 23 s).
- **Hard answers.** On these 40 answers the dataset's own two raters agree exactly on only 7 (18%), so low agreement with rater 1 is expected.

What this changed in the app: the review queue lets the TA hide the AI score.

### 8.4 Limitations of the app

- One person and 40 answers is a pilot, not validation. Section 6.2, limitation 1, and future work ① (Section 6.3) still stand.
- Not implemented: guarantee mode (calibration sample and diagnosis card), the upper-tier model, live API grading, ASAP and Powergrading (license, Section 7.2), a consensus discussion screen and use by several TAs at once.

---

## References (main)

- Mohler, Bunescu & Mihalcea (2011). Learning to grade short answer questions using semantic similarity measures and dependency graph alignments. ACL.
- Basu, Jacobs & Vanderwende (2013). Powergrading: a clustering approach to amplify human effort for short answer grading. TACL.
- The Hewlett Foundation (2012). Short Answer Scoring (ASAP-SAS). Kaggle.
- Dawid & Skene (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. JRSS C.
- Angelopoulos et al. (2021). Learn then Test: calibrating predictive algorithms to achieve risk control. arXiv:2110.01052.
- Cohen (1968). Weighted kappa. Psychological Bulletin.
- Williamson, Xi & Breyer (2012). A framework for evaluation and use of automated scoring. Educational Measurement: Issues and Practice.
- Korthals, Akrong, Geller, Rosenbusch, Grasman & Visser (2026). Towards reliable LLM grading through self-consistency and selective human review: Higher accuracy, less work. Machine Learning and Knowledge Extraction, 8(3), 74.
- Hanley & McNeil (1982). The meaning and use of the area under a ROC curve. Radiology.

---

## Appendix 1. Experiment details

This appendix organizes the seven steps of Section 3.1 by experiment. Numbers come from the step-by-step research log and analysis output files; unless marked otherwise they are QWK. The evaluation scope differs by step (pilot 90 answers → main run 4,535 answers → after the opus extension, ASAP 999 / Mohler 1,535 / PG 1,000 answers).

### A1. Data preparation (steps 0–2, Q)

- We converted the three datasets to the same column structure (question, answer, maximum score, rater_1/2/3).
- In the quality check, 40 ASAP answers with transcription errors were removed from evaluation. Answers with questionable human scores (common in Mohler) were flagged but not removed, because the instability of human scores is itself an object of study.
- Main grading sample, 4,535 answers (82 questions): ASAP 10 questions × 200 random (2,000), Mohler all answers except those used as few-shot examples (62 questions, 1,535), PG 10 questions × 100 random (1,000). Examples were drawn first so that they do not overlap with the evaluation sample, and were placed in the few-shot prompt of Section 3.2. Per question, ASAP has about 2 per score level, Mohler 3 (high, middle and low score bands) and PG 4 (2 correct + 2 incorrect), with priority given to answers on which the human raters agreed.

### A2. Pilot: choosing models and prompts (steps 3–6)

- 90 answers (ASAP 3 questions × 30, stratified by score level), temperature 0, JSON output (score, rationale, confidence).
- **Five models, no examples (zero-shot)**: exact agreement opus 0.644, sonnet 0.633, deepseek 0.616, gpt-6-luna 0.589, haiku 0.567. Between humans, 0.87–0.93. All models tended to grade leniently. With 90 answers, the differences between models were hard to distinguish statistically.
- **Comparing examples (few-shot)**: examples drawn from the data (B), official ASAP scoring examples with commentary (A), and both (A+B).

| Model | No examples | B | A | A+B |
|---|---|---|---|---|
| haiku-5.5 | 0.567 | 0.656 | 0.644 | 0.678 |
| gpt-6-luna | 0.589 | 0.622 | 0.711 | 0.689 |
| opus-5.5 | 0.644 | 0.678 | 0.733 | 0.711 |

(Exact agreement. deepseek omitted.)

- Examples helped every model, and most of the improvement came from one question that has its own question-specific criteria. A few examples did not fix systematic over-scoring.
- **We adopted B.** A was slightly better, but only ASAP has official commentary. We followed the principle of adopting only methods usable on all three datasets.
- The main grading models were set to the two low-cost models (haiku-5.5, gpt-6-luna), with opus as the upper reference. ⚠ Choosing models and prompts from a 90-answer pilot is weak evidence.

### A3. Main grading run and human baseline (step 7, analysis 1)

- The two low-cost models graded all 4,535 answers (haiku $1.29, gpt $0.83); opus initially graded only 500. This was later extended to ASAP 999 / Mohler 1,535 / PG 1,000 answers (step 9).

| Dataset | Human (rater_2 vs 1) | haiku | gpt | opus |
|---|---|---|---|---|
| ASAP | 0.913–0.915 | 0.705 | 0.730 | 0.812 |
| Mohler | 0.434 | 0.400 | 0.467 | 0.552 |
| Powergrading | 0.818 | 0.833 | 0.869 | 0.875 |

(ASAP haiku and gpt are on 2,000 answers, opus on 999. Mohler and PG are on all of the same answers.)

- On ASAP the AI was 0.10–0.21 below humans and weakest on the holistically scored English reading questions (0.24–0.53). On Mohler the AI scored lower than the TA (standardized mean difference, SMD, −0.45 to −0.66), and the human–human baseline itself was below 0.70. On PG the AI was above humans.
- On answers where the two raters agreed, Mohler AI QWK rose from 0.40–0.47 to 0.74–0.84 (the same caveat as in Section 6.1 applies: agreed answers may be easier ones). **The AI's "errors" were concentrated where the human correct score was unstable.**

### A4. Error prediction and review curves (analyses 2, 3, 3b)

- **Signal comparison (AUROC)**: self-reported confidence was strongest, at ASAP 0.73, Mohler 0.84–0.85, PG 0.90–0.95. Next came "a score not at either end of the scale" and disagreement between the two low-cost models (0.57–0.76). Similarity to the model answer carried no signal on ASAP (0.47–0.48).
- **Unseen questions**: error prediction held when validated with question-level splits (ASAP 0.72–0.73, Mohler 0.83–0.94, PG 0.80–0.96). A combined predictor was no better than confidence alone.
- **Review curves**: to reach the human baseline − 0.10 on ASAP, random review needed 50–55%, while confidence order needed only 20–25% (999 answers). That halves the review load.
- **Transfer across datasets**: an error predictor trained on ASAP kept its ranking on other datasets (AUROC 0.77–0.97) but lost its probability calibration (ECE 0.09–0.15). This means a new course needs a small amount of recalibration, which led to the calibration sample.
- **Predicting answers on which humans disagree**: AUROC was Mohler 0.87 and PG 0.94, and ASAP 0.57–0.58. On Mohler, 85–89% of the top 10–30% sent to the TA were answers on which humans also disagreed. One more TA would not settle these, and this became the basis for the consensus queue.

### A5. Cascade and Jev (analysis 4, Jev run)

- **Three stages**: low-cost model → top 60% by error probability to opus → TA. On ASAP the target was reached with 5% TA review (0.817–0.823, $1.13 per 100 answers). On 299 answers the target was reached even without TA review (TA 0%), but this did not hold at 999 answers (Section 5.2).
- On Mohler and PG the low-cost model was already good enough, and the upper stages added nothing. On the independent truth, opus's advantage was clear only on ASAP (0.816 vs low-cost 0.723–0.756).
- **Jev**: used directly for grading, it was at the level of the low-cost models (ASAP 0.716). Used as a gate signal, it reduced the share sent to opus on ASAP from 60% to 40% ($1.13 → $0.78 per 100 answers). The gain weakened on some subsets, so we present it only as "promising."

### A6. Using k TA labels, and the guarantee (follow-up study, API $5.72)

- LLM graders err in the same direction. So when they are fed into a model that assumes independent raters (Dawid–Skene), the AIs outvote the humans. The AIs must be grouped as a single vote.
- How to use TA labels depended on the error structure. When errors vary from question to question, "fixing" fits (ASAP, PG); when they are systematic, "fixing + Bayesian learning" fits (Mohler, 0.68–0.81 → 0.86–0.87 at k = 10). But the gain from learning disappeared on the independent truth (0.69–0.74 → 0.38–0.45; Section 5.3).
- Using embeddings alone, without an LLM, needed 80 labels per question to reach the level of an LLM + 10 labels. An LLM is worth dozens of labels per question.
- **Learn-then-Test guarantee**: while guaranteeing "wrongly auto-accepted ≤ 10%" with 95% probability, the auto-accept rate was ASAP 32%, Mohler 29–46%, PG 99%. Choosing the threshold empirically broke the guarantee with 38–62% probability. About 100 TA-graded answers are needed per course.
- Few-shot re-grading and a per-question hierarchical error classifier gave no or little gain and were dropped from scope.

### A7. Integrated evaluation and reproducibility/validity checks (steps 8–10)

- We repeated calibration of 100 → low-cost grading → signal → guaranteed auto-acceptance → TA → handling of the rest 100 times. The same pipeline split into PG at about 89% auto-acceptance, ASAP through opus and the TA, and Mohler into a conflict of "that TA vs the truth." The guarantee violation rate was 0.00–0.06.
- **Rerun agreement** ($0.23): grading again with the same settings gave exact score agreement of ASAP 88%, Mohler 91–92%, PG 98–100%. Dataset-level QWK moved by ±0.03. We therefore do not claim superiority on smaller differences.
- **Training-data contamination check** ($0.50): opus strongly reproduced Mohler answers verbatim (3-gram overlap 0.197 vs control 0.026). However, there was no evidence that this inflated its scoring performance.
- **Self-consistency** ($2.39): AUROC was 0.18–0.23 below confidence, and the auto-accept rate under the guarantee was 0% (Section 5.1).

### A8. Validating the final workflow (steps 11–15)

- The evaluation design (baselines, metrics, decision rules) was fixed in the research log before running, and then evaluated.
- **Calibration transfer**: applying the calibration from one Mohler problem set to the next gave a mean violation rate of 0.15–0.30 (control 0.02–0.04). This led to the split into two modes.
- **Priority mode**: on ASAP, the TA reached human − 0.10 at 15% (random: 30%). Per Mohler problem set, 7 of 10 problem sets were at or above the "another TA" level with AI scores alone and no TA review. A post hoc warning rule had no discriminating power and was dropped.
- **Stability of the course diagnosis**: PG → A 100%, Mohler → C 62–100%. ASAP + gpt was unstable at C 49% / B 34%.
- **GradePilot check**: `gradepilot.py` reproduced the evaluated design within ±0.005 on Mohler and PG. The −0.010 to −0.016 difference on ASAP was a sampling effect of the diagnosis.
- **TA review order**: six orders were compared in pairs. The original order was the same as random and was replaced with the opus-confidence order (Section 5.5).

### Cost
The total API cost of the experiments was about $30 (pilot about $7; including the main run, the opus extension, the checks and the follow-up study; an estimate summing the usage of two keys). The workflow evaluation and the figures in this document used stored scores only and had no additional cost.

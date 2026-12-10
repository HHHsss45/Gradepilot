# Getting the data and reproducing the results

This repository contains **only the Mohler demo data** (`demo/mohler_data/`, CC BY 4.0). Because of their licenses, ASAP-SAS and Powergrading are not included: neither the original data, nor files derived from them, nor the text of their questions and answers. Download them yourself as described below and put them in `data/raw/`. The `data/` folder is listed in `.gitignore` and is not committed.

## 1. License summary

| Dataset | Source | Terms (gist) | In this repository |
|---|---|---|---|
| Mohler | Hugging Face `nkazi/MohlerASAG` (Mohler et al., ACL 2011) | CC BY 4.0 | A demo subset and the AI scores on it are included, with attribution |
| ASAP-SAS | Kaggle competition "The Hewlett Foundation: Short Answer Scoring" (`asap-sas`) | Kaggle competition rules; you must accept the rules to download | Not included |
| Powergrading | Microsoft Download Center, "Powergrading Short Answer Grading Corpus" (`Powergrading-1.0-Corpus.zip`) | MSR license: non-commercial research use only. Results may be published, but a material portion of the data may not be included | Not included |

## 2. Where to put the files
Folder names must be exactly as written in the scripts (including the numbers and spaces).

```text
data/raw/
├── 1. ASAP-SAS/
│   ├── train_rel_2.tsv                 # scored training data (used in the analysis)
│   ├── public_leaderboard_rel_2.tsv    # for the check in script 01
│   ├── Data_Set_Descriptions/          # unzipped Data_Set_Descriptions.zip (questions and rubrics; read by script 02)
│   └── Training_Materials/             # unzipped Training_Materials.zip (official anchor answers; used by script 09 only)
├── 2. Mohler/
│   └── raw-oe-00001.parquet            # Hugging Face nkazi/MohlerASAG
└── 3. Powergrading/
    ├── questions_answer_key.tsv        # files inside Powergrading-1.0-Corpus.zip
    └── studentanswers_grades_698.tsv
```

- **ASAP-SAS**: sign in to Kaggle → accept the Rules on the competition page → download the files above from the Data tab.
- **Mohler**: download `raw-oe-00001.parquet` from Files on the Hugging Face dataset page.
- **Powergrading**: download and unzip the zip from the Microsoft Download Center, and read the license file (RTF) included with it.

## 3. Private helper files (optional)
The following two files are manual transcriptions of ASAP material and are not distributed with this repository. If you create them yourself, put them in `data/private/`.

| File | Contents | Without it |
|---|---|---|
| `data/private/asap_figure_transcriptions_v1.json` | Descriptions of the figures in ASAP questions 3, 4 and 10 | Script 02 inserts a placeholder where the figure would be and keeps running. However, the question text and the LLM prompt will differ slightly from those used in the project |
| `data/private/asap_anchor_rows_A_v1.json` | 20 official ASAP anchor answers with scoring notes | Only script 09 (few-shot A, not adopted in the end) stops |

## 4. Reproduction order

| Stage | Script | API cost | Output |
|---|---|---|---|
| Common format | `02_build_common.py` | None | `data/processed/` |
| Quality check | `14`–`16` | None* | `data/quality/` |
| Main experiment sample | `17_make_main_sample.py` | None | `data/main/sample_v1.csv` (fixed seed) |
| AI grading | `04_grade_llm.py` | **Yes** | `data/llm_runs/main_fsB_v1_<model>/` |
| Jev signal | `23_jev.py` | **Yes** | `data/llm_runs/main_jev14_v1/` |
| opus extension inputs and merge | `39`, `38` | None (the grading itself is done with 04, which has a cost) | `data/llm_runs/opus_combined_v1/`, `data/analysis/signals_v3.csv` |
| Analysis and workflow evaluation | `18`–`49` (`_v2` and `_v3` are the latest versions) | None | `data/analysis/` |
| Figures and numbers | `92_showcase_figures.py` | None | `figures/`, `data/analysis/showcase_numbers_v1.txt` |
| Tool simulation | `gradepilot/gradepilot.py simulate --dataset asap`, etc. | None | The output folder you specify |

\* Some quality-check decisions (script 15) combine judgments Claude made after reading the answers, so reproducing the same result requires the decision files in `data/quality/` (private).

**Notes**
- The API steps need an OpenRouter key. Put `OPENROUTER_API_KEY=...` in `.env`. The total API cost of the project was about $30.
- LLM outputs change slightly when rerun (dataset-level QWK ±0.03), so the ASAP and PG numbers should be expected to reproduce within this range.
- To avoid overwriting result files, if you want to change something, make a new version of the script and save to a new file.
- Before publication, the files in this repository were checked to make sure they contain no ASAP or Powergrading source text (questions, passages, rubrics, student answers).

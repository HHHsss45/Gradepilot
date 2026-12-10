# Mohler demo data: source and license

- **Original data**: Mohler, M., Bunescu, R., & Mihalcea, R. (2011). Learning to grade short answer questions using semantic similarity measures and dependency graph alignments. *ACL 2011*. https://aclanthology.org/P11-1076
- **Version used**: Hugging Face `nkazi/MohlerASAG`. https://huggingface.co/datasets/nkazi/MohlerASAG
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0). https://creativecommons.org/licenses/by/4.0/

## Changes from the original data
- Converted to the project's common format (column names, score-range notation) and kept only the 1,535 answers that were not used as few-shot examples (`main/sample_v1.csv`).
- Added the AI grading results produced in the project (gpt-6-luna, claude-haiku-5.5, claude-opus-5.5) and the Jev probabilities for these answers (`llm_runs/`).
- These derived files are distributed under the same CC BY 4.0 terms.

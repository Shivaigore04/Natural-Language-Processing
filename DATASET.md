# Dataset card

## Source (provenance)
**CUAD v1 - Contract Understanding Atticus Dataset**, published by The Atticus Project.
- Official repository: https://github.com/TheAtticusProject/cuad (file `data.zip`, commit `67faa0e`)
- Project page: https://www.atticusprojectai.org/cuad
- Paper: Hendrycks, Burns, Chen, Ball, *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*,
  NeurIPS 2021 Datasets and Benchmarks, https://arxiv.org/abs/2103.06268
- Contents: 510 commercial contracts that companies filed publicly with the US SEC (EDGAR system),
  with 13,101 labelled clauses in 41 categories. According to the paper the labels were made by trained
  law students and checked by experienced lawyers.

`prepare_data.py` downloads that file and rebuilds everything below deterministically (seed 42).
`src/category_descriptions.csv` is copied unchanged from the same repository.

## Second dataset: ContractNLI (for the contradiction / entailment model)
- Source: https://stanfordnlp.github.io/contract-nli (file `resources/contract-nli.zip`,
  repository https://github.com/stanfordnlp/contract-nli, commit `eced652`)
- Paper: Koreeda and Manning, *ContractNLI: A Dataset for Document-level Natural Language Inference for
  Contracts*, Findings of EMNLP 2021, https://arxiv.org/abs/2110.01799
- 607 non-disclosure agreements, 17 hypotheses, human labels (entailment / contradiction / not mentioned)
  with evidence spans; official train (423) / dev (61) / test (123) splits.
- Licence: CC BY 4.0 (file TERMS in the archive).
- Preprocessing: the premise is the annotators' evidence span(s); for "not mentioned" pairs, two related
  spans of the same contract. Scores therefore assume the evidence has already been found.

## Licence (CUAD)
CC BY 4.0 (stated on the publisher's dataset page https://huggingface.co/datasets/theatticusproject/cuad-qa).
The publisher notes that it makes no representation about the licence status of the underlying contracts,
which are public SEC filings. Attribution: The Atticus Project, CUAD v1.

## Splits (no contract appears in two splits)
| split | contracts | used for |
|---|---|---|
| train | 368 (from CUAD's official training titles) | training every learned component |
| dev | 40 (held out from the training titles) | choosing thresholds and resource experiments |
| test | 102 (CUAD's official test set) | the final evaluation only |

## What I changed (preprocessing)
- E-mail addresses and telephone numbers are overwritten (same length, so label positions stay valid).
- The demo collections store each contract in one of five formats (TXT, PDF, DOCX, HTML, JSON) in turn,
  to exercise document processing. The text is the same; the file format is a conversion made by me.
- **Constructed (synthetic) documents**, clearly marked by their file name: `*_second_copy.txt` is a copy of
  a real contract with the governing-law state changed (a genuine contradiction); `*_amendment_1.txt` is an
  invented amendment dated 2030 (a difference explained by a later version). They exist because CUAD
  contains no labelled contradictions.

## Evaluation queries and reference answers
`data/eval/test_queries.jsonl`, `data/eval/dev_queries.jsonl`.
- Reference answers and source evidence are taken from the CUAD expert annotations, not written by a model:
  answerable clause questions use the labelled spans, unanswerable ones ask for a category that the experts
  marked as absent from that contract. Comparison, list and bridge questions are derived from those labels.
- Contradiction/amendment answers are known by construction.
- Question wording is different from the phrases used to train the intent classifier.
- 40 sampled reference answers were reviewed, see `data/eval/review_sheet.csv`.

## Scope and limitations
- English, mostly US commercial agreements from EDGAR; not case law, not statutes, not other legal systems.
- Some contracts contain redactions (`[***]`) and filing artefacts from the original filings.
- PDFs made here contain a text layer; scanned documents would need OCR, which is not included.
- Names of companies and some individual signatories appear because they are part of public filings.
- Reference answers inherit any annotation mistakes in CUAD.
- The system is a research prototype and does not give legal advice.

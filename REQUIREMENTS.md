# The brief, requirement by requirement

Status: **Met** = built and checked. **Met, limited** = built and checked, with a weakness to admit. **You** = only the student can do it.

| brief | requirement | where | evidence | status |
|---|---|---|---|---|
| Domain | one listed domain | legal intelligence | CUAD, ContractNLI | Met |
| Data | own, lawful; provenance, scope, limits | `prepare_data.py`, `DATASET.md` | both CC BY 4.0 | Met |
| A | three or more formats | `src/ingest.py` | five used in the test collection, eight supported | Met |
| A | document classification | `src/doctype.py` | 82.4% on 102 test contracts | Met |
| A | duplicates and near-duplicates | `src/ingest.py`, `src/index.py` | `tests.py` | Met |
| A | NER and relationships | `src/extract.py`, `train.py ner` | F1 0.686 (regex 0.596); relations are rule-based | Met, limited |
| A | metadata, incremental adding | `src/index.py` | `tests.py` | Met |
| A | justify preprocessing and representation | report section 4 | | Met |
| B | three or more retrieval methods, lexical and semantic | `src/retrieve.py` | report section 5 | Met |
| B | automatic selection by query | router + rank fusion | 71.7% with, 62.1% without | Met, limited (weights set by hand) |
| B | exact, semantic, temporal, relationship queries | `src/retrieve.py` | temporal and graph are weak on their own | Met, limited |
| B | one retrieval algorithm from scratch, with maths | BM25, IVF in `src/index.py` | report section 5 | Met |
| C | three or more transformer tasks | similarity, intent, NER, NLI | report section 6 | Met |
| C | fine-tune, compare with baseline, justify | `train.py` | recall@5 0.891 against 0.644 | Met |
| D | decompose, several retrievals, combine | `src/pipeline.py` | comparison 86.7% against 0% without | Met, limited (fixed question forms) |
| E | identify contradictions | `src/pipeline.py` | 10/10 constructed cases | Met, limited (constructed data) |
| E | period, entity, scope, terminology | `check_contradictions.py` | 5/5 invented cases | Met, limited (small functional test) |
| E | facts, conflicts, inferences, missing, uncertainty, sources | answer format, `app.py` | | Met |
| F | verify support; missing evidence; retrieve more or abstain | `src/verify.py`, `src/pipeline.py` | question check: 10 of 10 off-topic questions refused (8 without); second round has had no measurable effect | Met, limited |
| F | evaluate the verifier on its own | `evaluate.py verifier` | 93.3% on 2,091 pairs | Met |
| G | size, chunks, depth, embeddings, index, context, latency | `evaluate.py resources` | report section 11 | Met |
| 5 | 50 or more queries with verified answers and evidence | `data/eval/` | 272; expert labels, 341/341 spans found | Met; 40 answers reviewed by the student with AI assistance, 3 judged wrong |
| 5 | queries separate from training and tuning | `check_ground_truth.py` | no shared contracts | Met, limited (dev and test share wording) |
| 5 | metrics, baselines, runtime, failures, ablation | `evaluate.py test` | report sections 10 to 12 | Met |
| App | upload, unseen questions, evidence, compare strategies | `app.py` | driven in a headless browser | Met |
| Code | source, config, dependencies, instructions | `README.md` | clean-copy rebuild; training not repeated there | Met |
| Report | architecture, design, comparisons, ablation, failures, advice | `REPORT.docx` | | Met |
| AI use | declaration | `AI_DECLARATION.md` | | Drafted; open checklist items and signature are **You** |
| Defence | understand the code and choices | `REPORT.docx` | | **You** |

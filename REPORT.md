# Intelligent Multi-Document Investigation System: Legal Intelligence

NLP examination project. Technical report. Name: Shivai Gore. Matriculation number: 100005883

## 1. Summary
The system investigates a collection of commercial contracts. It reads eight file formats, works out what each
document is, answers questions that need one or several contracts, quotes its sources, reports contradictions and
explains differences that are not real contradictions, and says when the documents do not contain an answer.
It runs on a normal CPU without any language-model service.

On 272 test questions about 102 contracts that were never used for training or tuning, the full system answered
**71.7%** correctly. A basic retrieval pipeline on the same data reached 10.3% to 12.5%.
The system does not write free text: answers are quotations or short templated statements built from extracted
values. This was chosen so that every statement can be traced to a passage.

## 2. Domain and dataset
Domain: **legal intelligence** (one of the domains in the brief).

- **CUAD v1** (The Atticus Project, CC BY 4.0): 510 real commercial contracts from SEC filings with expert clause
  labels in 41 categories. 368 contracts for training, 40 for development, the official 102 for testing.
- **ContractNLI** (Koreeda and Manning 2021, CC BY 4.0): human-labelled entailment judgements on non-disclosure
  agreements, used for the entailment/contradiction model.
- **Constructed documents:** neither dataset contains contradicting contract versions, so copies with a changed
  governing law and invented amendments were added (file names end in `_second_copy` or `_amendment_1`).

Provenance, preprocessing, licence and limitations are documented in DATASET.md. All data is public. E-mail
addresses and telephone numbers were overwritten.

## 3. Architecture
![Architecture](docs/architecture.png)

Design principles: (1) work per contract first, because a question about one contract must not be answered from
another; (2) use a small trained model wherever a measured baseline shows it helps, and a rule where the rule is
better; (3) every answer carries its evidence.

## 4. Document processing (requirement A)
| requirement | how |
|---|---|
| three or more formats | TXT, MD, PDF, DOCX, HTML, JSON, EML, CSV (`src/ingest.py`) |
| document classification | contract type from the heading keyword, otherwise TF-IDF + logistic regression |
| duplicates / near-duplicates | SHA-256 of the normalised text; MinHash over word 4-grams (threshold 0.7) |
| entities and relations | fine-tuned NER plus regular expressions; triples party_to, contracts_with, governed_by, dated |
| metadata | type, parties, date, governing law, format, source, version family |
| incremental adding | only the new file is processed; vectors and BM25 postings are appended (checked in `tests.py`) |

**Preprocessing and representation.** Whitespace and control characters are cleaned; sentences are split with
rules that protect legal abbreviations and break very long sentences at semicolons. Chunks are whole sentences of
about 120 words with one sentence of overlap, so a clause is not cut in the middle. The patterns for
laws and company names use upper and lower case; the MiniLM models, including NER, convert all text to lower
case; BM25 uses lower-cased tokens without stop words. Each chunk has two representations: a bag of words
(exact legal terms) and a 384-dimensional embedding (paraphrases).

|measure on the 122-document test collection|value|
|---|---|
|documents|122|
|chunks|11056|
|build seconds|263.0|
|document type accuracy|0.824|
|governing law accuracy|0.892|
|agreement date accuracy|0.849|
|party found rate|0.99|
|near duplicates flagged|16|
|documents with versions|46|
|relations|1744|
|formats|txt 41, pdf 21, docx 20, html 20, json 20|

|contract-type classifier (accuracy)|dev|test|
|---|---|---|
|heading keyword only|0.85|0.686|
|MiniLM embeddings + LR|0.75|0.637|
|TF-IDF + LR|0.8|0.676|
|**keyword, else TF-IDF (used)**|0.875|0.824|

## 5. Adaptive retrieval (requirement B)
Strategies: **bm25** (lexical), **dense** (semantic), **clause** (probability of the asked clause type), **graph**
(entities and relations), **temporal** (dates), **hybrid** (BM25 + dense), **adaptive**, **rerank** (adaptive
followed by a cross-encoder). Exact terminology is served by BM25, meaning by dense and clause retrieval, time by
the temporal strategy and date filters, relationships by the graph strategy and the knowledge graph.

**Adaptive mechanism.** The query is labelled exact, temporal, relationship or semantic from its wording; each
label has its own weights (`config.json`) for weighted reciprocal rank fusion of bm25, dense, clause and graph (the
temporal strategy is not fused; it runs on its own and in the second retrieval round):

score(c) = sum over strategies s of w_s / (k + rank_s(c)), with k = 5 (chosen on the
development questions).

**Own implementations (no library).** BM25 and an IVF approximate index, both in `src/index.py`.

BM25: score(q,d) = sum over terms t in q of IDF(t) * tf(t,d) * (k1+1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl)),
IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)), with k1 = 1.5 and b = 0.75.

IVF: k-means on unit vectors (cosine similarity = dot product) gives centroids c_j; each vector is stored in the
list of its nearest centroid; a query scans only the `probe` lists with the largest q·c_j.

### Retrieval results, test clause questions (150), searching the whole collection
|strategy|recall@1|recall@5|recall@10|MRR|ms per query|
|---|---|---|---|---|---|
|bm25|0.073|0.16|0.227|0.111|8.2|
|dense|0.113|0.213|0.28|0.156|12.2|
|clause|0.033|0.107|0.167|0.067|1.4|
|graph|0.093|0.187|0.287|0.141|40.2|
|temporal|0.013|0.033|0.033|0.021|756.5|
|hybrid|0.1|0.247|0.32|0.164|18.1|
|adaptive|0.133|0.287|0.36|0.197|24.5|
|rerank|0.18|0.347|0.4|0.241|222.0|

### Same questions, searching inside the named contract
|strategy|recall@1|recall@5|recall@10|MRR|ms per query|
|---|---|---|---|---|---|
|bm25|0.087|0.187|0.313|0.137|5.8|
|dense|0.34|0.587|0.68|0.45|10.8|
|clause|0.733|0.807|0.827|0.769|0.0|
|graph|0.1|0.193|0.293|0.146|1.7|
|temporal|0.173|0.3|0.367|0.23|13.0|
|hybrid|0.187|0.527|0.633|0.322|17.6|
|adaptive|0.56|0.82|0.847|0.664|16.8|
|rerank|0.173|0.467|0.733|0.304|203.0|

Searching the whole collection is hard (many contracts have the same clause types), which is why the system first
identifies the contract. Inside a contract the clause classifier is by far the strongest single signal. **Honest
finding:** inside the contract the clause strategy alone puts the right passage first more often than the adaptive mix
(recall@1 0.733 against 0.56), while recall@5 is about the same (0.807 against 0.82). The router weights were set by
hand and not optimised, so they dilute the strongest signal at the top of the list; the mix is much better across the
whole collection.

### Effect of the strategy on final answers
|system|overall|clause|unanswerable|parties|multi-step|comparison|contradiction|explained diff.|
|---|---|---|---|---|---|---|---|---|
|adaptive (used)|71.7%|65.3%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|bm25|49.6%|25.3%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|dense|64.3%|52.0%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|hybrid|62.1%|48.7%|76.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|rerank|59.9%|44.7%|76.0%|100.0%|47.1%|86.7%|100.0%|70.0%|

## 6. Transformer components (requirement C)
All start from all-MiniLM-L6-v2 (6 layers, 22.6 million parameters), small enough to fine-tune on a CPU.
A larger model was not practical on this hardware. Training code: `train.py`.

| task | training data | head and loss |
|---|---|---|
| semantic similarity | 1,600 (question, labelled clause) pairs, 3 negatives from the same contract | bi-encoder, contrastive cross-entropy |
| intent classification | 1,007 question templates and the publisher's category descriptions | 42 classes, cross-entropy |
| named entity recognition | 1,054 text windows with expert party, date and law labels | token classification (BIO) |
| entailment / contradiction | 9,191 pairs (ContractNLI train + 2,000 built from CUAD train) | 3 classes, cross-entropy |

Relationship extraction is rule-based on top of the NER output.

### Semantic similarity (1,038 clause lookups in 102 unseen contracts)
|retriever (find the labelled clause inside its contract)|recall@1|recall@3|recall@5|MRR|
|---|---|---|---|---|
|BM25 (baseline)|0.439|0.634|0.715|0.561|
|MiniLM, not fine-tuned|0.391|0.563|0.644|0.507|
|**MiniLM, fine-tuned**|0.684|0.854|0.891|0.776|

### Intent classification (200 test questions worded differently from training)
|intent classifier|test accuracy|test macro F1|
|---|---|---|
|TF-IDF + logistic regression|0.555|0.454|
|MiniLM frozen + logistic regression|0.65|0.419|
|**MiniLM fine-tuned**|0.765|0.5|

### Named entity recognition (test contracts)
|entity|regex precision / recall / F1|fine-tuned MiniLM precision / recall / F1|
|---|---|---|
|PARTY|0.639 / 0.354 / 0.455|0.556 / 0.803 / 0.657|
|DATE|0.683 / 0.949 / 0.794|0.581 / 0.847 / 0.69|
|LAW|0.948 / 0.948 / 0.948|0.81 / 0.883 / 0.845|
|ALL|0.714 / 0.512 / 0.596|0.589 / 0.82 / 0.686|

The fine-tuned model is better overall and much better for party names, but **regular expressions beat it for
dates and governing law**. The pipeline therefore takes parties from the model plus a company-name pattern, and the
governing law from a pattern inside the passages the classifier marks.

### Entailment and contradiction
|NLI model (accuracy)|ContractNLI test (2,091)|built from test contracts (600)|hand-written (24)|
|---|---|---|---|
|word-overlap features (baseline)|0.49|0.788|0.583|
|MiniLM frozen|0.721|0.573|0.458|
|**MiniLM fine-tuned**|0.917|0.975|0.625|

**A mistake found during development.** A first model trained only on pairs built by editing sentences scored 99%
on test pairs built the same way but 38% on hand-written pairs: it had learned the editing rules. It was replaced by
training on ContractNLI. The hand-written score (62.5%) is still weak and shows that short paraphrases unlike
contract wording remain difficult.

### Clause classifier
|clause classifier (mean average precision, 39 types)|dev|test|
|---|---|---|
|**TF-IDF words (used, chosen on dev)**|0.57|0.599|
|pretrained MiniLM embeddings|0.362|0.362|
|fine-tuned MiniLM embeddings|0.467|0.485|
|mix, 0.75 words + 0.25 fine-tuned|0.569|0.597|

**Unexpected result:** plain word features beat the fine-tuned embeddings. Legal clause types have very typical
vocabulary, and one averaged 384-number vector loses it. A mix of both was tried with five weights; on the development
contracts the word features alone were best (0.57 against 0.569), so the classifier uses no embeddings. The
fine-tuned embeddings are used for dense retrieval.

## 7. Multi-step retrieval (requirement D)
The planner recognises and decomposes:

1. **Comparison** ("Do A and B have the same governing law?"): retrieve the value from each contract, then compare.
2. **List** ("Which of these contain audit rights: A; B; C?"): one clause check per contract, then combine.
3. **Bridge** ("Which other agreements under the same governing law as A contain ...?"): step 1 finds A's law,
   step 2 finds other contracts with that law in the knowledge graph, step 3 checks the clause in each.
4. **Collection filter** ("Which agreements are governed by New York law / dated before 2010?").

That the answer depends on combined evidence is shown by the ablation: without multi-step processing, comparison
drops from 86.7% to 0% and multi-step from 47.1% to 0%. Decomposition is rule-based and covers these forms only.

### Follow-up questions (conversation memory)
The web interface keeps a **session memory** (the questions and answers of the chat) and a **state memory** (last
contract, last clause type, last complete question), both in `src/memory.py`. A follow-up is rewritten into a complete
question before it reaches the pipeline: "And when does it end?" becomes "When does the collaboration agreement of
Anixa Biosciences, Inc. end?". The rewritten question is shown to the user. Memory is used only if the question points
back ("it", "this contract", "And ...") and its own words fit the detected clause type (the 0.475 threshold of section
9), so an unrelated question is not answered from the last contract.

The rules were developed on the 60 development questions of section 9. They were then checked once on the 35 questions of
section 10 that name no contract, reworded as follow-ups: 20 of 25 clause questions were linked to the right contract and
none of the 10 off-topic questions. If a question says "it" but cannot be linked, the user is warned that all contracts
were searched. This checks the linking, not the answers. The 272 test questions are asked one by one without memory, and
their answers did not change.

## 8. Contradictions and evidence (requirement E)
Versions of a contract are linked into a family (near-identical text, or an amendment sharing a party and type).
The stated values (governing law, dates, periods, liability cap) of all versions are compared. A difference is
reported as **explained** when it comes from a later amendment (version/period), a different scope (for example
notice for breach against notice for renewal) or different parties (entity); equal values in different words are
noted as terminology; otherwise it is a **genuine contradiction**. For clauses without a comparable value the NLI
model compares the passages.

The output keeps supported facts (with file and passage), conflicting evidence, inferences, missing information and
uncertainty separate. On the test questions: constructed contradictions 10/10 detected, no false contradiction on
any other question, explained differences 7/10. These cases are synthetic and all concern the governing law, so
they show that the mechanism works, not how often it would succeed on real contract versions.

**Each kind of difference named in the brief** was also checked with one invented case
(`check_contradictions.py`): genuine contradiction, reporting period, terminology, scope and entity, 5 of 5 as
expected. This is a functional check, not a benchmark. While writing it, scope handling turned out to cover only
renewal, breach, convenience and insolvency wording; a governing-law clause covering one matter only would have
been called a contradiction, and this was fixed after the first full test run (the 272 answers scored the same). A first
scope case using very plain notice wording was not recognised by the clause classifier at all: it is reliable only
on contract-style wording.

## 9. Verification and abstention (requirement F)
No language-model self-check is used. A claim is accepted only if every number, date, amount and name in it occurs
in the cited passage (rules), and it is either quoted from the passage or entailed according to the NLI model.
Before answering, the clause classifier decides whether the contract contains the asked clause at all; if not, the
system abstains. For questions without a named contract, weak first evidence triggers a second, wider retrieval
round before abstaining.

**Question check.** The intent classifier always picks one of its clause types, also for a question about something
else. "What is the submission deadline?" was read as "Effective Date" and answered with an unrelated contract passage
marked as supported. For questions that name no contract, the question is therefore compared with the description of
the detected clause type (cosine similarity of the original MiniLM). Below 0.475 the clause type is dropped. An answer
without a clause type needs a cross-encoder score of at least 0.8; otherwise the system abstains. Both thresholds were
chosen on 60 separate development questions (30 about clauses, 30 unrelated, `data/eval/open_dev_questions.json`):
with the check 30 of 30 unrelated questions are refused, without it 22; 29 of 30 clause questions are answered in
both cases.

### The verifier evaluated on its own
|data|verifier|accuracy|precision (unsupported)|recall (unsupported)|F1|
|---|---|---|---|---|---|
|ContractNLI test (2,091, human labels)|rules only|0.463|0.0|0.0|0.0|
|ContractNLI test (2,091, human labels)|nli only|0.933|0.95|0.924|0.937|
|ContractNLI test (2,091, human labels)|rules and nli|0.933|0.95|0.924|0.937|
|built from test contracts (600)|rules only|0.633|1.0|0.42|0.591|
|built from test contracts (600)|nli only|0.983|0.997|0.976|0.987|
|built from test contracts (600)|rules and nli|0.985|0.997|0.979|0.988|
|hand-written (24)|rules only|0.458|1.0|0.188|0.316|
|hand-written (24)|nli only|0.667|0.9|0.562|0.692|
|hand-written (24)|rules and nli|0.667|0.9|0.562|0.692|

|signal for 'is the clause there at all?'|ROC AUC (150 answerable vs 50 unanswerable)|
|---|---|
|**clause classifier (used)**|0.82|
|embedding cosine|0.729|
|cross-encoder|0.604|

The clause classifier's value here counts a question as 0 when the intent classifier is less than 0.3 sure of the
clause type, so it also contains the errors of that step.

The NLI model does most of the work; the rules add little (1 more error caught on the constructed set) and alone
catch nothing on ContractNLI. A first version judged the evidence sentence by sentence and scored 75.8% on
ContractNLI; on the ContractNLI development pairs that choice was clearly worse (86% against 92%), so the whole
passage is now used (93.3% on test).

## 10. Evaluation (brief section 5)
- 272 distinct test questions (150 clause, 50 unanswerable, 20 parties, 17 multi-step, 15 comparison,
  10 contradiction, 10 explained difference).
- **Reference answers** come from CUAD's expert annotations, not from a model. `check_ground_truth.py` confirms that
  all 341 reference spans are in the cited documents and that no expert label contradicts an "unanswerable"
  question. The student read 40 sampled answers next to the contract text (`data/eval/review_sheet.csv`): 37 were
  judged correct and 3 wrong (q008, q152, q185). AI tools had checked the same answers before, see AI_DECLARATION.md.
  The test questions were left unchanged.
- **Separation:** test contracts appear in neither training nor development data. Thresholds were chosen on 109
  development questions (accuracy there 77.1%), those of the question check on
  60 more. Development and test questions use the same wording patterns (but different contracts).
- **Scoring:** clause answers count if a quoted passage contains the labelled span (or half of a long one);
  unanswerable questions count if the system abstains; lists must match exactly (mean F1 reported too: 0.784).

### Full system against baselines
|system|overall|clause|unanswerable|parties|multi-step|comparison|contradiction|explained diff.|
|---|---|---|---|---|---|---|---|---|
|**full system**|71.7%|65.3%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|basic_rag_bm25|11.8%|7.3%|0.0%|95.0%|0.0%|13.3%|0.0%|0.0%|
|basic_rag_dense|10.3%|11.3%|0.0%|50.0%|5.9%|0.0%|0.0%|0.0%|
|basic_rag_dense_with_abstention|10.3%|11.3%|0.0%|50.0%|5.9%|0.0%|0.0%|0.0%|
|basic_rag_hybrid|12.5%|10.0%|0.0%|90.0%|0.0%|6.7%|0.0%|0.0%|

The baselines return the best passage without planning. They can never abstain correctly; an abstention threshold
on cosine similarity did not help. Their good score on parties questions comes from the lenient rule that any
correct party name in the returned text counts.

### Ablation study
|system|overall|clause|unanswerable|parties|multi-step|comparison|contradiction|explained diff.|
|---|---|---|---|---|---|---|---|---|
|full system|71.7%|65.3%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|without router|62.1%|48.7%|76.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|without intent|26.1%|19.3%|18.0%|100.0%|0.0%|86.7%|0.0%|0.0%|
|without multistep|64.0%|65.3%|78.0%|100.0%|0.0%|0.0%|100.0%|70.0%|
|without clause tagger|40.1%|26.0%|36.0%|100.0%|11.8%|86.7%|100.0%|70.0%|
|without verifier|71.7%|65.3%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|without second round|71.7%|65.3%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|
|without resolver|12.1%|9.3%|4.0%|85.0%|0.0%|0.0%|0.0%|0.0%|
|without question check|71.7%|65.3%|78.0%|100.0%|47.1%|86.7%|100.0%|70.0%|

- **Contract identification** and **intent** are the most important parts (accuracy falls to 12.1% and
  26.1%).
- **Clause classifier**: 71.7% to 40.1%.
- **Router**: 71.7% to 62.1% against a fixed BM25 + dense mix.
- **Fine-tuning of the embeddings**: inside the contract, dense recall@5 is 0.587 with and 0.327 without.
- **Verifier**: no change in accuracy, as expected: it does not choose answers, it marks statements and raises the
  stated uncertainty. It is therefore evaluated on its own (section 9).
- **Second retrieval round**: no change, because all test questions name a contract and the clause classifier has
  already read the whole contract. On open questions it ran but changed no outcome.
- **Question check**: no change, because it applies only to questions that name no contract (next part).

### Questions that name no contract
All 272 questions name a company. To measure the other case, 25 clause questions about "any of these contracts" and
10 off-topic questions were run on the test collection (`evaluate.py open`).

|system|clause questions correct (25)|off-topic questions refused (10)|second round used|
|---|---|---|---|
|with question check (used)|18|10|9|
|without question check|19|8|6|
|without second round|18|10|0|

The question check refuses the two off-topic questions that were answered with irrelevant contract text before, and
costs one clause question. The samples are small. The second retrieval round changed no outcome.

### What was changed after first seeing test results
Reported so that the numbers can be judged correctly:
- The intent classifier's first version scored 74.5% on the test questions; adding the publisher's category
  descriptions and more epochs gave 76.5%. This choice was made after seeing a test score.
- The NLI training data was replaced (section 6).
- Scope handling for contradictions was extended (section 8).
- The verifier's passage handling, its threshold, the place of the second retrieval round and the relevance signal for
  open questions were changed after a first full test run.
- The question check (section 9) was first applied to all questions. This lowered accuracy on the 272 test questions
  from 74.3% to 72.8% (measured while the models were being replaced, so only indicative). It was then limited to
  questions that name no contract. This was decided after seeing test results.
- All models were trained again on the student's computer (the embeddings and the clause classifier twice; the second
  version is used), and the thresholds were tuned again on the development questions. An earlier version of
  this report gave 74.6% with the previous models and thresholds; the result is now **71.7%**. The system was not adjusted further to win this back, because that would
  mean tuning on the test data.
- The tables in sections 4, 5 and 7 to 12 come from one evaluation run with the final models. The last correction (the
  stricter score for open questions without a clause type) was made after it. The 272 test questions were then run
  again and gave identical answers; the open-question results and the two ablations it can affect (without intent,
  without resolver) were repeated.

## 11. Resource-constrained optimisation (requirement G)
Measured on the development data on the student's laptop (Intel Core Ultra 5 226V, 8 cores, no GPU used). Timings vary
with the machine.

|words per chunk|chunks|index build s|dense recall@5|MRR|answer accuracy|s per answer|
|---|---|---|---|---|---|---|
|60|8516|138.2|0.633|0.434|0.78|0.22|
|120|4571|100.1|0.717|0.519|0.771|0.26|
|200|2279|64.6|0.683|0.578|0.706|0.4|
|300|1342|46.1|0.683|0.549|0.716|0.5|

|top k|evidence recall|answer accuracy|s per answer|
|---|---|---|---|
|1|0.283|0.734|0.17|
|3|0.517|0.761|0.21|
|5|0.55|0.771|0.26|
|10|0.667|0.78|0.36|
|20|0.783|0.78|0.47|

|embedding model|dense recall@5|MRR|chunks/s|size MB|
|---|---|---|---|---|
|all-MiniLM-L6-v2|0.317|0.228|61.9|45.4|
|MiniLM fine-tuned|0.717|0.519|56.9|45.2|
|bge-small-en (int8)|0.383|0.267|70.4|34.0|

|transformer layers|million parameters|recall@5|MRR|chunks/s|
|---|---|---|---|---|
|2|15.5|0.117|0.073|146.4|
|4|19.0|0.333|0.175|82.6|
|6|22.6|0.717|0.519|59.4|

|max tokens per passage|recall@5|MRR|chunks/s|
|---|---|---|---|
|64|0.667|0.513|174.0|
|128|0.717|0.546|87.5|
|192|0.717|0.519|58.3|
|256|0.717|0.512|52.6|

|vector index (11,056 vectors)|recall@10 vs exact|ms per query|
|---|---|---|
|exact|1.0|0.356|
|ivf probe 1|0.513|0.086|
|ivf probe 4|0.743|0.372|
|ivf probe 8|0.871|0.958|
|ivf probe 16|0.951|1.811|
|ivf probe 32|0.989|4.401|

|retrieval in the answering step|s per answer (dev)|
|---|---|
|bm25|0.28|
|dense|0.24|
|adaptive|0.26|
|rerank|0.48|

**Trade-offs and final choice.**
- **120-word chunks:** best dense recall@5 (0.717). 60 words answered one question of 109 more (0.78 against 0.771)
  but needs almost twice as many vectors; 200 and 300 words give lower answer accuracy (0.706 and 0.716).
- **Depth 5:** depth 10 and 20 gain 0.009 accuracy (one question) for 1.4 and 1.8 times the time.
- **Fine-tuned MiniLM, 6 layers:** recall@5 0.717 against 0.317 for the original and 0.383 for bge-small, at about the
  same size. Two layers are 2.5 times faster but recall@5 falls to 0.117; four layers give 0.333.
- **192 tokens:** 128 tokens gave the same recall@5 (0.717) and a slightly better MRR (0.546 against 0.519) and is
  faster. 192 was kept because 120-word chunks often exceed 128 tokens; 128 would be a reasonable choice as well.
- **Exact search:** 0.36 ms for 11,056 vectors. IVF was faster only at probe 1, where recall@10 falls to 0.513, so it is
  not used at this size.
- **Generation latency:** answers are assembled, not generated, so time is dominated by retrieval and the
  classifiers (about 0.2 to 0.5 s).

## 12. Failure analysis
77 of 272 test answers were wrong.

|cause (mechanical diagnosis)|errors|
|---|---|
|wrong intent (asked clause type misread or not recognised)|18|
|wrong passage chosen|16|
|abstained although the clause exists|13|
|answered although the clause is absent|11|
|wrong multihop result|9|
|contract named in the question was not identified|5|
|wrong apparent result|3|
|wrong comparison result|2|

Examples:
- **Wrong intent:** "What is the most a party can be made to pay...?" (liability cap) and "How long does ... run
  initially?" (expiration date) are worded unlike the training questions. The classifier is less than 0.3 sure, so the
  question is handled without a clause type and the answer is usually wrong. Most of these errors concern exclusivity,
  liability cap, assignment and expiration date.
- **Validation is misleading:** intent accuracy is 100% on held-out templates but 76.5% on differently worded
  questions. More varied training questions are needed.
- **Contract not identified:** the question says "Hemispherx Biopharma, Inc." but the document uses another form of
  the name, so the system reports that it has no such document.
- **Abstained although present:** the clause classifier scores unusual formulations below the threshold.
- **Answered although absent:** related text (insurance reimbursement, a date of another event) passes the classifier.
- **Wrong passage:** contracts contain several dates; the one chosen is not the one the experts labelled.
- **Family errors:** 3 explained differences failed: one gave the right law but did not report the difference (q254),
  one used the wrong contract (q258) and in one the contract was not identified, so only a passage was quoted (q272).
- **Errors in the reference:** for q152 the system's answer agrees with the student's review but is counted as wrong,
  because the expert label is wrong.

## 13. Limitations
- English, mostly US commercial contracts; no case law or statutes; no OCR for scans.
- Question forms for decomposition and follow-up questions are rule-based; the memory is lost when the page is reloaded.
- Contradiction tests are constructed, not natural.
- Reference answers inherit CUAD's annotation errors: 3 of the 40 reviewed answers (7.5%) were judged wrong. The sample
  is small, the review was AI-assisted, and the other answers were not read one by one.
- The question check was measured on 10 off-topic test questions only and does not cover questions that name a contract.
- Very small encoder; no large generative model. Not legal advice.

## 14. Recommendations
1. Keep: identify the contract first, clause classifier, fine-tuned embeddings, exact search.
2. Tune the router weights on development data (give the clause signal more weight inside a contract).
3. Add more varied intent training questions (now the largest cause of errors), or show the user the
   detected clause type and let them change it.
4. Match company names more loosely (abbreviations, first word) and confirm with the user when unsure.
5. Test contradiction handling on real amendment chains from SEC filings.

## 15. References and external resources
- Hendrycks, Burns, Chen, Ball (2021). CUAD. arXiv:2103.06268. https://github.com/TheAtticusProject/cuad
- Koreeda, Manning (2021). ContractNLI. arXiv:2110.01799. https://stanfordnlp.github.io/contract-nli
- Robertson, Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
- Cormack, Clarke, Buettcher (2009). Reciprocal rank fusion. SIGIR.
- Jegou, Douze, Schmid (2011). Product quantization for nearest neighbor search (inverted-file index). IEEE TPAMI.
- Reimers, Gurevych (2019). Sentence-BERT. EMNLP.
- Wang et al. (2020). MiniLM. NeurIPS.
- Broder (1997). On the resemblance and containment of documents (MinHash).
- Models: sentence-transformers/all-MiniLM-L6-v2, BAAI/bge-small-en-v1.5, cross-encoder/ms-marco-TinyBERT-L-2.
- Libraries: PyTorch, Transformers, ONNX Runtime, scikit-learn, NumPy, pypdf, python-docx, BeautifulSoup,
  Streamlit, reportlab.

The code and this report were produced with AI assistance; see AI_DECLARATION.md.

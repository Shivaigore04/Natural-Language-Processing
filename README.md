# Intelligent Multi-Document Investigation System (legal intelligence)

Investigates a collection of commercial contracts: classifies documents, extracts parties / dates / governing law,
answers questions that need one or several contracts, quotes sources, reports contradictions and says when the
documents do not contain an answer. Runs on a normal CPU; no API key and no language-model service.

## Setup (Python 3.11 or newer; tested with 3.13 and 3.14; the reported results were made with 3.14)
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # if a pinned version does not exist for your Python, remove the "==..." part
python get_models.py               # pretrained models (about 80 MB), checksum verified
```
Trained models: they are in `models/`. If you received them as `trained_models.part*` files, copy these into this
folder and run `python join_models.py`.
Without them, train them yourself:
```bash
python prepare_data.py             # downloads CUAD, builds data/ (a few minutes)
python train.py                    # all six components; about 3-4 hours on 2 CPU cores
```
(`prepare_data.py` is needed for training; the test collection and questions are already included.)

## Run
```bash
streamlit run app.py               # web interface: upload, ask, evidence, compare strategies
python tests.py                    # end-to-end checks on unseen documents
python check_contradictions.py     # one case per kind of contradiction / explained difference
python cli.py add data/corpus_dev  # build a collection from a folder or files
python cli.py ask "Under which law is the collaboration agreement of Anixa Biosciences, Inc. to be interpreted?"
python cli.py compare "Who are the parties to the collaboration agreement of Green Cross Corp.?"
```
In the web interface, "Load sample collection" loads 47 documents (a few minutes the first time). To show a
contradiction there, ask: *Which law governs the license agreement of NMF Senior Loan Fund I, Inc.?*
Follow-up questions work after a question about a contract, for example *And when does it end?*

## Reproduce the results
```bash
python prepare_data.py             # needed: creates data/gold and data/corpus_dev
python check_ground_truth.py       # reference answers against the documents
python evaluate.py test            # retrieval, answers, baselines, ablations, failures (about 1 hour)
python evaluate.py verifier        # the verification mechanism on its own
python evaluate.py open            # questions that name no contract
python evaluate.py resources       # resource experiments (about 1 hour)
python evaluate.py tune            # re-chooses thresholds on the dev questions (rewrites config.json)
```
Accuracy figures should repeat closely with the same model files; timings depend on the machine, and re-training
on other hardware changes model scores slightly.

## Files
| path | content |
|---|---|
| `prepare_data.py` | downloads and prepares CUAD, builds the evaluation questions |
| `train.py` | trains every learned component and its baselines |
| `src/ingest.py` | file formats, chunking, duplicate detection |
| `src/extract.py` | entities, values, relations |
| `src/index.py` | BM25 and IVF from scratch, incremental document store |
| `src/retrieve.py` | retrieval strategies and router |
| `src/models.py` | transformer components |
| `src/pipeline.py` | planning, multi-step retrieval, contradictions, answer |
| `src/verify.py` | verification |
| `src/accuracy.py` | measured accuracy of similar test answers, shown with every answer in the app |
| `src/memory.py` | session and state memory for follow-up questions (web interface) |
| `config.json` | model and retrieval configuration |
| `app.py`, `cli.py` | interfaces |
| `REPORT.docx` / `REPORT.md` | technical report |
| `REQUIREMENTS.md` | each requirement of the brief, where it is met and what is left |
| `DATASET.md` | provenance, licence, limitations |
| `AI_DECLARATION.md` | AI usage declaration |
| `results/` | the measured results quoted in the report |

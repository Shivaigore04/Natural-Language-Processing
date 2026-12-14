# AI usage declaration

**Tool:** Claude (Anthropic), used as a coding agent in a cloud workspace, 12-14 December 2026.
**Second session:** Claude Code (Claude Sonnet 5.5 and Claude Opus 5.5) in VS Code on the student's own computer,
14 December 2026. It set up the project, found and corrected one error, repeated the evaluation
and updated the report.
**Other tool:** Codex (OpenAI, through ChatGPT), 14 December 2026: a first pass over the 40 reference answers in the
review sheet. The student reviewed the answers

## Significant prompts
1. (with the examination brief attached) "i need to do this project, all the requirements should be fulfilled and
   help me build the project. this is nlp project, analyze the pdf well, and explain it to me properly what to do"
2. "which dataset have you taken ..." / "has the model been fine tuned, which algorithms ..." (questions about an
   earlier supply-chain version, which is not part of this submission)
3. "help me build project for legal intelligence"


4. 14 December, questions while the work was running: "meaning ?" and "what was the issue, which file is damaged,
   fix the file" (about a file that could not be sent).
5. With an attached summary of the brief produced by another AI tool (it describes a different project on
   data-protection law, which is not part of this submission): "from where have you taken the dataset, why are there
   no contradictions, have you done the fine tuning, model evaluation, are all these requirements fulfilled
   properly, if not then complete the fulfillments and explain the whole project, is anything remaining from the
   requirements check properly"

Second session (Claude Code, 14 December 2026):

6. "plz anlayse the project and read the read me file and check what is the error"
7. "yes" (to installing the requirements into `.venv` and running the tests), then "load" (the sample collection)
8. A screenshot of the web interface after uploading the examination brief as a test document, without a question
9. "yes" (to correcting the wrong answer described under "Errors found and corrected")

_Add every further prompt you use._

## Generated with AI
All source code, the architecture, the data preparation, the constructed contradiction documents, the evaluation
questions, the experiments, the documentation and the report were produced by the AI from these prompts.
Not produced by the AI: the contracts and expert labels (CUAD), the NLI labels (ContractNLI), the pretrained models
and the libraries. The hand-written NLI test pairs in `src/nli_data.py` were written by the AI.

Second session, also written by the AI:
- the question check in `src/pipeline.py` (`question_fit`, `checked`) and its two thresholds in `config.json`;
- a new case in `tests.py`;
- `data/eval/open_dev_questions.json`: 60 questions (30 about clauses, 30 unrelated) used to choose the thresholds;
- the updated numbers and new passages in `REPORT.md` and `REPORT.docx`, `REQUIREMENTS.md` and `DEFENCE_NOTES.md`;
- a comparison run without the question check in `evaluate.py`;
- session and state memory in `src/memory.py`, its test cases and the changed question page in `app.py`;
- the additions to this declaration.

## Verification done by the AI
- Trained every component and measured it against a baseline; the report's tables are generated from `results/`.
- `check_ground_truth.py`: reference spans found in their documents (341/341), no unanswerable-label conflicts,
  no shared contracts between test and train/dev.
- `tests.py` on invented documents; web interface driven in a headless browser.
- Checked the dataset sources and licences online.

Second session:
- Installed the pinned requirements on Python 3.14 (Windows) and ran `tests.py`: passed.
- Loaded the 47 sample documents and asked sample questions on the command line.
- Confirmed that the new case in `tests.py` fails without the correction and passes with it.
- Compared the system with and without the correction on the development and the test questions.
- Repeated the whole evaluation with the final models: 71.7% of the 272 test questions correct (74.6% with the earlier
  models). On questions that name no contract, 10 of 10 off-topic questions are refused (8 without the correction) and
  18 of 25 clause questions are correct (19 without it). The correction does not change the 272 test answers.
- Checked the memory: 20 of 25 follow-up questions were linked to the right contract and none of 10 unrelated questions;
  the 272 test answers stayed the same.
- Compared the text and tables of `REPORT.docx` with `REPORT.md`: no differences.

## Work done by the student
- Chose the legal domain and directed the work through the prompts listed above.
- Used the web interface on their own computer and uploaded a document of their own. Following up on this upload, the AI
  found the wrong answer to "What is the submission deadline?", which was then corrected.
- **Human review of the reference answers:** the student (Shivai Gore) read the contract text for all 40 sampled answers
  and recorded a decision for each in `data/eval/review_sheet.csv`: 37 correct, 3 wrong (q008, q152, q185). The review was AI-assisted: Codex
  and Claude had checked the same answers before, and the student had seen Claude's suggestions and used its wording
  in the three comments.
- **Checks in the web interface:** the student ran the app on their own computer on 14 December 2026 with the sample
  collection. The questions were suggested by Claude; the student asked them and looked at the answers:
  - "And when does it end?" (follow-up on the Anixa agreement): linked to the right contract; the end of the term was quoted.
  - "What is the submission deadline?": "Not found in the collection".
  - "Can the contract be assigned?": the assignment clause was quoted; the student judged that it answers the question.
  - "Which law governs the license agreement of NMF Senior Loan Fund I, Inc.?": contradiction New York / Texas shown.
- Takes responsibility for the submission.

## Errors found and corrected
- An earlier suggestion of "rail safety" as the domain was wrong: it is not in the brief's list.
- First NLI model learned the editing rules (99% on built pairs, 38% on hand-written); replaced with ContractNLI.
- Intent classifier: category descriptions and more epochs added (74.5% to 76.5%) after seeing a test score.
- Verifier judged evidence sentence by sentence (75.8% on ContractNLI); now the whole passage (93.3%).
- A second retrieval round that could not change the decision was moved to open questions.
- Contradiction scope handling did not cover a clause limited to one matter; fixed, and each kind of difference
  is now checked in `check_contradictions.py`.
- Questions that name no contract (second session): "What is the submission deadline?" was answered with an unrelated
  contract passage and marked as supported. The intent classifier had labelled it "Effective Date", and only the
  passage was checked, not whether the question fits that clause type. A similarity check between the question and
  the clause description was added.
- The AI's first versions of this correction were themselves wrong. One still answered the question from a passage
  about a "Selection Deadline", which the first test case did not notice. The next was also applied to questions that
  name a contract and lowered accuracy on the 272 test questions from 74.3% to 72.8% (provisional figures, see next
  point). The check was then limited to questions that name no contract. **This decision was made after seeing test
  results.**
- The AI made these measurements while a training run was replacing the models, and noticed this only afterwards.
  They are therefore only indicative; the results in the report were measured again with the final models.
- While updating the report, the AI found that its correction was still incomplete: a question for which no clause type was
  recognised did not need the stricter score. This was corrected after the evaluation; the 272 test answers stayed the
  same, and the affected results were measured again.
- The first version of the memory linked 5 of 30 unrelated practice questions that begin with "And" to the last contract
  ("And when is the exam?"). It now compares the user's own words with the clause type, and links none of them.
- Contract-type classifier alone was weaker than a heading keyword; the two were combined (chosen on dev).

## Still to be done by the student
- [x] Run the system on your own computer. (The AI installed and started it there; the student used it in the browser.)
- [ ] Confirm that the second-session entries above are complete and correct.
- [ ] Confirm which models are submitted: `models/` holds the ones trained with `train.py` on your computer on
  14 December (embeddings and clause classifier from the second run, the others from the first). The report uses these.
- [x] Fill in `data/eval/review_sheet.csv` (40 reference answers).
- [ ] Read the code until you can explain and defend it.
- [ ] Record your own checks, changes and corrections here.

Name: Shivai Gore  
Matriculation number: 100005883  
Date: 14-12-2026  
Signature: Shivai  

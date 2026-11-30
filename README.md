# AI safety in company communication

IDS 570 Text as Data final project. This repository contains the corpus, analysis code, and saved outputs for comparing safety terminology in selected OpenAI, Anthropic, and xAI documents. The written report is maintained separately.

## Research design

The main comparison uses three 2025 risk frameworks. Two public essays, a Grok 4 model card, and a short safety landing-page snapshot provide supplementary contexts. Different genres are kept separate when interpreting company differences. The corpus contains seven documents and 30,824 alphabetic words; four original source PDFs total 62 pages. Publication dates, retrieval dates, URLs, and hashes are recorded in `outputs/expanded/source_manifest.csv`.

The analysis includes:

- Keyword and compound extraction: 421 safety-family occurrences, including 157 literal occurrences of safety.
- Whole-corpus spaCy named-entity recognition, concept–entity co-occurrences, and an audit queue.
- BERT representations of focal safety tokens, exploratory clustering, cross-document similarity, and PCA.
- TF–IDF and logistic regression with transparent weak labeling and document-grouped evaluation.
- Source-checked close-reading evidence with printed page numbers and separate PDF viewer locations.

The safety lexicon includes safety, safe, safer, safest, safely, and safeguard forms. Compound counts overlap word counts. Occurrence windows can overlap; grouping by source document keeps overlapping windows on the same side of each evaluation split.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | Corpus preparation, NLP analyses, weak labeling, classifier, and validation scripts |
| `data/raw/` | Frozen, indexed source extractions and retrieval metadata |
| `data/original_pdfs/` | Four official company PDFs used to check key passages |
| `data/processed/` | Original six-document pilot corpus and annotation sheets |
| `data/expanded/` | Seven-document corpus, occurrence windows, and separate annotation files |
| `data/review/` | Original 20-case human review and a separately attributed immediate-function audit |
| `outputs/expanded/` | Current lexical, NER, BERT, and classifier outputs |
| `outputs/final/` | Summary tables, lexical figure, and source-checked reading evidence |
| `outputs/` | Earlier pilot outputs, retained for provenance |
| `CODEBOOK.md` | Interpretive categories, annotation instructions, and weak-label limitations |

## Reproduce the analysis

Use Python 3.12. The lock file records the environment used for the analysis, including the spaCy language model. It does not include a Python environment or BERT model weights.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python src/build_expanded_corpus.py
python src/run_models.py ner
python src/run_models.py bert
python src/build_weak_labels.py
python src/run_classifier.py --label-mode weak --labels data/expanded/weak_rule_annotations.csv
python src/build_final_outputs.py
python src/validate_outputs.py
```

Run commands from the repository root. The first BERT run downloads the pinned checkpoint; later runs can reuse the cache. The code defaults to a sibling `.model_cache` directory. Set `HF_HOME` and `MPLCONFIGDIR` to choose other cache locations. Saved BERT vectors and results are already included.

To check the saved outputs without rerunning BERT:

```sh
python src/validate_outputs.py
```

Optional commands:

- `python src/download_source_pdfs.py`: retrieve the four official PDFs without changing the frozen analysis texts.
- `python src/run_pilot.py`: reproduce the original lexical pilot under `outputs/`.
- `python src/prepare_review_examples.py`: regenerate the assistant-proposed teaching examples, kept separate from independent labels.

## Labels and interpretation

`weak_rule_annotations.csv` records explicit focal-sentence cue rules. They produce 118 technical and 25 governance labels, with 118 distinct sentence strings across 62 connected overlap groups. Other cases receive MIXED_CUES or ABSTAIN. These are cue outcomes, not validated meanings.

The three-fold document-grouped classifier achieves macro-F1 0.489, compared with 0.452 for the majority baseline. It identifies only one of 25 weak governance examples in held-out documents. Scores measure agreement with heuristic labels, not independent human accuracy. Company/policy-name masking and additional cue masking are recorded as sensitivity checks.

The final model flags 66 probabilities between 0.4 and 0.6, including 59 nontraining windows. These uncalibrated probabilities guide close reading; they do not establish mixed meanings or frame prevalence. Full predictions, evaluation folds, features, and metrics are saved under `outputs/expanded/`.

`data/expanded/annotation_review.csv` contains the author's original judgments for 20 purposively selected occurrences. The original sample has eight GOVERNANCE, one TECHNICAL, four MIXED, and seven OTHER judgments. `data/review/original_human_review.csv` preserves the sample with reasons and source links. These judgments support close reading and do not provide a random test set or an independent accuracy estimate.

`data/review/immediate_function_review.csv` records a subsequent assistant application of the author's selected rule: code the focal term's immediate function, while retaining broader public reassurance and company image in interpretation notes. Eleven proposed labels differ from the original human codes. The audit attributes those revisions to the assistant and does not present them as individually human-confirmed labels. Original human fields are preserved unchanged. A MIXED reading requires a direct connection between technical protection or evidence and institutional action.

The model was not retrained after this review, and the reported classifier metrics remain the weak-label results. The default `python src/run_classifier.py` uses original human labels and will record `awaiting_review_labels` while either focal class has fewer than 25 reviewed examples. Use the explicit weak-mode command above to reproduce the supplied results. Do not copy weak labels or assisted revisions into human-review fields.

The NER outputs contain false positives, including AI and policy titles classified as organizations. The 36-item entity audit remains assistant-produced. The 12 PDF-checked close-reading entries retain their initial assistant readings alongside any original human code and separately attributed immediate-function revision. Their `human_reviewed` field indicates that the focal occurrence was included in the human review; it does not endorse every assistant interpretation in the row. No independent annotation agreement or human accuracy statistic is claimed.

## Source provenance

Company documents are primary evidence. Source URLs and retrieval metadata are retained with the data. Frozen extracted text is the analysis source; downloading a newer page or extracting a PDF again must not silently replace it. Publication and retrieval dates are different, and the current corpus does not establish a 2023–2026 trend. `verified_document_pages` in the close-reading table uses page numbers printed in the retained PDFs; `verified_pdf_viewer_pages` retains the one-based viewer positions for navigation. These can differ when a document has cover or contents pages.

The source documents remain attributable to their respective publishers. This repository preserves them for the course analysis and does not assign a new license to their contents.

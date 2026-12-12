# Stepik hand-in checklist

This checklist follows the requirements shown in the Stepik task page (2.1, “Ссылка на код с решением”).

## Repository and access
- [ ] GitHub repository URL is included in the Stepik answer.
- [ ] Repository is public or otherwise accessible to the reviewer.
- [ ] Final submission commit/tag is identified.
- [ ] No raw private dialogues, credentials, API keys or audit labels are committed.

## Reproduction
- [ ] Source code or notebook is included.
- [ ] Dependency list and supported Python version are documented.
- [ ] README explains how to run inference using the supplied source files.
- [ ] Exact command creates `answer.csv`.
- [ ] Exact command validates the generated answer.
- [ ] CSV header, row count, unique IDs, ID alignment and target format are verified.

## Method and evidence
- [ ] Short explanation of the selected approach and why it was chosen.
- [ ] Validation procedure is described, including group/fold design and leakage controls.
- [ ] Macro-F1 and all four per-vertical F1 values are reported with split/protocol labels.
- [ ] One representative error is described using synthetic or anonymized text.
- [ ] Explain what the error revealed and which next experiment it motivated.
- [ ] Clearly separate confirmed Stepik score from local development metrics.

## Finalization
- [ ] Final code commit is frozen.
- [ ] Final `answer.csv` is generated from the documented command.
- [ ] Verification script passes.
- [ ] GitHub link is tested in a logged-out/private browser session.
- [ ] Stepik response is concise and includes repository link, code/notebook, dependencies and instructions.

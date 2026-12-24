# Repository audit

The existing project contains dataset inspection and validation, splitting, video preprocessing, MediaPipe landmark extraction, feature building and normalization, three model classes, training, evaluation, export, inference, and a FastAPI/React application.

## Findings

- `main.py` and `workflows.py` already provide a CLI and automatic workflows. Local and Colab use different stage lists. The local automatic workflow includes held-out test evaluation.
- `config.py` supports data and artifact environment overrides. ML settings remain spread across modules.
- The splitter supports signer grouping and video stratification. Signer availability and class coverage must be checked against the actual dataset.
- Preprocessing saves float32 arrays. At the default dimensions each array uses approximately 48 MiB per video. Existing outputs need validation before reuse.
- Landmark and feature modules already define useful schemas. Their output and normalization contracts need to stay compatible with inference.
- Training supports checkpoint resume. Architecture settings are hardcoded in the model factory. Resume compatibility and interrupted writes need additional coverage.
- Export includes weights, labels, normalization and checksums. It needs architecture and feature metadata for independent loading.
- The tracked Colab notebooks are currently deleted in the working tree. Preserve unrelated deletions and create the requested workflow notebook.

## Baseline

`python -m pytest ml/tests -q` passed 9 tests using the existing virtual environment and `PYTHONPATH=.;ml`. Full dataset processing and a live Colab run have not been performed.

# Sign Language Project

Sign language video processing, model training, and inference.

## Project layout

- `apps/backend/` and `apps/frontend/` contain the applications.
- `ml/configs/` contains machine learning configuration files.
- `ml/notebooks/` contains analysis and training notebooks.
- `ml/src/sign_language/` contains the Python package, organized into data, preprocessing, features, models, training, evaluation, inference, and utilities.
- `ml/tests/` contains machine learning tests.
- `data/` contains local datasets and intermediate data.
- `artifacts/` contains generated reports and model outputs.
- `docs/` and `scripts/` contain documentation and helper scripts.

## Running the machine learning package

Activate the virtual environment and install dependencies with `pip install -r requirements.txt`.

From the project root, set `PYTHONPATH` to `ml/src` before running modules. In PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path ml/src).Path
python -m sign_language.data.inspect_dataset
```

Update `DATASET_ROOT` in `ml/src/sign_language/config.py` to point to your dataset.
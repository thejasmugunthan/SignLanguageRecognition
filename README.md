# Indian Sign Language Recognition

A reproducible pipeline for isolated sign classification using MediaPipe Holistic and PyTorch. The project supports LSTM, GRU and Transformer models, with a FastAPI and React application for inference.

## Google Colab

Open [the workflow notebook](ml/notebooks/isl_colab_workflow.ipynb). Select a GPU runtime and place the extracted dataset in `MyDrive/ISL_Project/data/raw/INCLUDE_Dataset`. Run the setup and stage cells in order. The notebook defaults to the `updgred-architecture` branch, which must be available on GitHub.

After a disconnection, rerun setup and the shared runner cell, then uncomment `workflow()` in the recovery cell. Outputs and checkpoints remain on Drive. See [Colab setup](docs/colab_setup.md) and [recovery](docs/resume_and_recovery.md).

## Local development

Use Python 3.11. Install dependencies from the repository root.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt pytest
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m pytest ml/tests -q
~~~

Run small synthetic checks locally. Use Colab for full dataset processing and training.

~~~powershell
python scripts/smoke_pipeline.py
~~~

The smoke check uses generated videos and simulated landmarks. It requires an OpenCV MJPG writer.

## Pipeline commands

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --stage inspect --resume
python -m sign_language.pipeline.run --workflow auto --resume
python -m sign_language.evaluation.evaluate --final-test
~~~

The automatic workflow compares models on validation macro F1 and exports the winner. Final test evaluation is explicit. Set `ISL_DATA_ROOT`, `ISL_DATASET_ROOT` and `ISL_ARTIFACT_ROOT` to override paths. Set `ISL_CONFIG` to override the settings file.

## Local application

Download a complete exported bundle from Drive and set its path. Start the API in one terminal.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
$env:ISL_BUNDLE_DIR = (Resolve-Path artifacts/exports/v1).Path
python -m uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000
~~~

Start the frontend in another terminal.

~~~powershell
cd apps/frontend
npm ci
npm run dev
~~~

Open http://127.0.0.1:5173 and allow camera access. The browser provides speech synthesis.

## Guides

- [Architecture](docs/architecture.md)
- [Pipeline commands](docs/pipeline.md)
- [Data management](docs/data_management.md)
- [Training](docs/model_training.md)
- [Evaluation and export](docs/model_evaluation.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Repository audit](docs/repository_audit.md)

# Sign Language Project

A sign language video processing and model development project.

## Layout

- apps/backend and apps/frontend contain the applications.
- ml/sign_language contains the Python package.
- ml/notebooks and ml/tests contain notebooks and tests.
- ml/configs contains machine learning configuration files.
- data/splits contains split manifests. data/processed contains preprocessed arrays.
- artifacts/reports contains validation and preprocessing reports.
- docs and scripts contain documentation and helper scripts.

## Run the pipeline

Place the original dataset in data/raw/INCLUDE_Dataset. Activate the virtual environment and install dependencies from requirements.txt.
From the project root in PowerShell, run

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path

python -m sign_language.data.inspect_dataset
python -m sign_language.preprocessing.dataset_validator
python -m sign_language.preprocessing.dataset_splitter
python -m sign_language.preprocessing.video_preprocessor
~~~

The splitter uses signer groups when complete signer metadata is available. Otherwise it uses stratified video-level splitting, which does not establish signer-independent evaluation.

Reports and local data are ignored by Git. Video preprocessing writes float32 RGB arrays of shape 64 x 256 x 256 x 3, which requires substantial disk space.
## Local and Colab workflow

Use Python 3.11. From the repository root in the VS Code PowerShell terminal:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt pytest
python main.py
~~~

The menu supports model inspection, dataset inspection and validation, splitting, video preprocessing, landmark extraction, feature building, normalization, training, validation, webcam inference and final testing. Use option 10 to select a model on validation data. Use option 12 after selection for the final test.

For noninteractive commands:

~~~powershell
python main.py --stage 1
python main.py --stage 3
python main.py --stage 9 --model lstm
python main.py --stage 9 --model lstm --resume
python main.py --stage 10
python main.py --stage 12
~~~

Place INCLUDE under data/raw/INCLUDE_Dataset. Run stages 2 through 8 in order before training. Heavy processing and training should run in Colab using ml/notebooks/isl_colab_workflow.ipynb. The notebook mounts Drive and sets ISL_DATA_ROOT and ISL_ARTIFACT_ROOT. Local defaults are data and artifacts. Set ISL_REBUILD=1 to force video preprocessing again. Video arrays can require substantial storage.

Resume uses the latest completed epoch. Use the same data, configuration and model. Only load trusted resume checkpoints. A video split fallback cannot establish signer independence.

## Export and local application

In the environment containing the trained artifacts, set PYTHONPATH to the ml directory and run:

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.tools.export_model --version v1
~~~

The bundle is written to artifacts/exports/v1, or to the configured artifact root. In Colab use the same Python module with the notebook's env. Download the entire bundle directory to the local computer.

In the first VS Code terminal, set the bundle path and start the API from the repository root.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
$env:ISL_BUNDLE_DIR = (Resolve-Path artifacts/exports/v1).Path
python -m uvicorn apps.backend.main:app --host 127.0.0.1 --port 8000
~~~

In a second terminal:

~~~powershell
cd apps/frontend
npm ci
npm run dev
~~~

Open http://127.0.0.1:5173 and allow camera access. The browser provides speech synthesis. The API defaults to CPU. Use ISL_INFERENCE_DEVICE to override the device. The API reports model readiness at http://127.0.0.1:8000/health.

## Verification and branches

Run Python tests with PYTHONPATH set to ml using python -m pytest ml/tests -q. Run npm run build in apps/frontend. Real camera accuracy, full INCLUDE training and Colab execution require separate validation with the actual dataset and exported model.

The feature branches are stacked in order. feat/pipeline-cli leads to feat/local-web-app, then feat/colab-drive-workflow. Review and merge in that order. Keep datasets, checkpoints and exports outside Git.

## Automatic workflow

Select **13** in `python main.py` to run local model inspection, dataset inspection, validation, splitting, video preprocessing, landmark extraction, feature building, normalization, training, validation and final test evaluation. It stops on the first failed stage. The menu trains all three models by default.

Set `ISL_DATASET_ROOT` to the extracted local INCLUDE folder before starting. The default is `data/raw/INCLUDE_Dataset`. Local processing may take substantial time and disk space.

To train one model, run `python main.py --workflow auto --model lstm`. Other values are `gru`, `transformer` and `all`. Use `--resume` only with your own trusted checkpoints and unchanged data. Generated features and reports may be overwritten. Use separate data and artifact roots for independent experiments. Final test evaluation should be reserved for the selected model.

Select **14** or run `python main.py --workflow app` to start FastAPI and React after exporting a trained model and installing frontend dependencies.

In Colab, `--workflow auto` runs the ML stages through validation. Final test evaluation remains option 12 there.

## Complete Colab notebook

Open [isl_complete_colab.ipynb](ml/notebooks/isl_complete_colab.ipynb) in Google Colab. Select a GPU runtime, upload INCLUDE to MyDrive/SignLanguageRecognition/data/raw/INCLUDE_Dataset, and run cells in order.

The notebook creates a Python 3.11 environment, installs CUDA-enabled PyTorch and project dependencies, checks imports and GPU access, runs the pipeline, and exports the selected model. Set the model and run name in the training cell. Outputs are stored under MyDrive/SignLanguageRecognition/artifacts/runs/<run_name>.

Run setup once per Colab runtime. Full training requires a connected hosted GPU runtime and the actual dataset.

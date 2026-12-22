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

Activate the virtual environment and install dependencies from requirements.txt.
From the project root in PowerShell, run

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
# Set this if the default dataset location differs.
$env:SIGN_LANGUAGE_DATASET_ROOT = "C:\path\to\INCLUDE_Dataset"
python -m sign_language.data.inspect_dataset
python -m sign_language.preprocessing.dataset_validator
python -m sign_language.preprocessing.dataset_splitter
python -m sign_language.preprocessing.video_preprocessor
~~~

The splitter uses signer groups when complete signer metadata is available. Otherwise it uses stratified video-level splitting, which does not establish signer-independent evaluation.

Reports and local data are ignored by Git. Video preprocessing writes float32 RGB arrays of shape 64 x 256 x 256 x 3, which requires substantial disk space.
# Pipeline

Set PYTHONPATH to the repository's ml directory. Configure ISL_DATA_ROOT, ISL_DATASET_ROOT and ISL_ARTIFACT_ROOT as needed.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --stage inspect --resume
python -m sign_language.pipeline.run --workflow auto --resume
python -m sign_language.pipeline.run --workflow auto --resume --force-stage landmarks
~~~

Stages are inspect, validate, split, preprocess, landmarks, features, normalize, train, evaluate and export. Automatic evaluation uses validation data only. Use the final test command in model_evaluation.md after selection.

The main.py menu and numeric stage commands remain available. The automatic workflow delegates to the shared runner. Run heavy jobs in Colab.

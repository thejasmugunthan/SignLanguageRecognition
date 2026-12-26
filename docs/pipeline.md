# Pipeline

For the offline 50-sign candidate, use [the ISL-50 workflow](isl50.md). The commands below apply to the legacy INCLUDE runner.

Set PYTHONPATH to the repository's ml directory. Configure ISL_DATA_ROOT, ISL_DATASET_ROOT and ISL_ARTIFACT_ROOT as needed.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --stage inspect --resume
python -m sign_language.pipeline.run --workflow auto --resume
python -m sign_language.pipeline.run --workflow auto --resume --force-stage landmarks
~~~

Stages are inspect, validate, split, preprocess, landmarks, features, normalize, train, evaluate and export. Automatic evaluation uses validation data only. Use the final test command in model_evaluation.md after selection.

The main.py menu and numeric stage commands remain available. Use `python main.py --workflow legacy` to invoke this shared runner. For the Mac workflow see the README.

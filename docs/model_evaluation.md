# Model evaluation and export

Validation compares all three models using macro F1 by default. The selection metric can be changed in the settings file. Reports include per-class metrics, confusion matrices and training curves.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --stage evaluate --resume
python -m sign_language.pipeline.run --stage export --resume
python -m sign_language.evaluation.evaluate --final-test
~~~

The final test command evaluates the previously selected model. Keep the test set out of model selection and tuning. Exported bundles are stored under artifacts/exports by default. Set ISL_BUNDLE_DIR to load a bundle in inference. Existing version directories are protected.

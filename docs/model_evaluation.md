# Model evaluation and export

Validation compares all three models using macro F1 by default. The selection metric can be changed in the settings file. Reports include per-class metrics, confusion matrices and training curves.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --stage evaluate --resume
python -m sign_language.pipeline.run --stage export --resume
python -m sign_language.evaluation.evaluate --final-test
~~~

The final test command evaluates the previously selected model. Keep the test set out of model selection and tuning. Exported bundles are stored under artifacts/exports by default. Set ISL_BUNDLE_DIR to load a bundle in inference. Existing version directories are protected.

## Interpreting scores

The full vocabulary stays active. Macro F1 averages over labels present in the evaluated set. Check evaluated_classes and total_classes alongside per-sign support and the CSV confusion matrix. The validation shortlist requires at least two reference clips, 80% precision and 80% recall for a sign. These provisional cutoffs do not establish reliability. The final test command reports demo_trials and, when available, demo_accuracy on this frozen subset.

For local checkpoints the app looks for the lowest score cutoff from 0.20 to 0.99 yielding at least 30 accepted validation predictions and 85% accuracy among them. It caches the result in artifacts/reports/webcam_threshold.json. If no cutoff qualifies or a standalone bundle is used, the fallback is 0.70. A clip also needs hand detection in at least a quarter of sampled frames. These are heuristics. Validate rest poses, poor framing and out-of-vocabulary gestures separately.

Report new participants separately from dataset tests. For each participant report correct attempts divided by all attempts, misses, wrong signs, coverage and finish-to-result latency. Count a rejection as a miss. Do not tune on these users. For sentence checks compare source words with the suggested text before edits and record any changed negation, number or name.

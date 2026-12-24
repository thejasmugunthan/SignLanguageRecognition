# Resume and recovery

The runner stores pipeline_state.json in the artifact root's manifests directory. It records the run, code and dataset signatures, stage statuses and output paths. A completed stage is reused only when its outputs pass validation.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --workflow auto --resume
python -m sign_language.pipeline.run --workflow auto --resume --force-stage landmarks
~~~

A forced stage invalidates its dependents. Existing exported versions are preserved. Video and landmark caches are checked before reuse. Training resumes from a completed epoch and repeats an interrupted epoch. A previous checkpoint is retained for recovery when the latest is corrupt.

To explicitly resume the best training epoch for one model, run:

~~~powershell
python -m sign_language.training.train --model lstm --resume-best
~~~

Only load trusted training checkpoints. Keep the same configuration and data. Drive filesystem semantics can vary, so retain backups of important artifacts.

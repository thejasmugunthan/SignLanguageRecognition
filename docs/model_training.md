# Model training

The shared configuration controls model dimensions, dropout, batch size, epochs, learning rate, weight decay, patience, seed and workers. CUDA is used when available. Mixed precision is enabled on CUDA when configured.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --stage train --resume
python -m sign_language.training.train --model gru --resume
~~~

Training saves best weights, latest training state, a previous checkpoint and the best training state. Checkpoints contain architecture, optimizer, scheduler, scaler and random state. Compatibility checks include data and configuration identity.

On CPU the trainer skips gradient scaling. Epoch selection maximizes validation macro F1 and uses loss to break ties. The scheduler uses validation loss. Training saves the last completed epoch and can recover from a missing or damaged latest checkpoint using the previous one. Use only trusted local recovery files.

Version 2 features use shoulder-relative positions and wrist-relative finger coordinates. Training adds monotonic time warps and inverse square-root class weights. To compare with a baseline, copy the default config, set feature_schema_version to 1, augment and balanced_loss to false, and use separate data and artifact roots with the same raw dataset and split seed. Enable one change per comparison. Record macro F1 on validation before choosing a configuration. Use ISL_CONFIG to select the file. Changes to code or settings invalidate the run signature.

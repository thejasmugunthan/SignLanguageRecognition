# Model training

The shared configuration controls model dimensions, dropout, batch size, epochs, learning rate, weight decay, patience, seed and workers. CUDA is used when available. Mixed precision is enabled on CUDA when configured.

~~~powershell
$env:PYTHONPATH = (Resolve-Path ml).Path
python -m sign_language.pipeline.run --stage train --resume
python -m sign_language.training.train --model gru --resume
~~~

Training saves best weights, latest training state, a previous checkpoint and the best training state. Checkpoints contain architecture, optimizer, scheduler, scaler and random state. Compatibility checks include data and configuration identity.

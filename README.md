# Indian Sign Language Recognition

A reproducible pipeline for isolated sign classification using MediaPipe Holistic and PyTorch. The project supports LSTM, GRU and Transformer models, with a FastAPI and React application for inference.

## Train the new 50-sign candidate on the Mac

Use Python 3.11 in the project environment. Run the download separately. It keeps all 8,623 original videos (about 142 GB) and the pretrained weights. Use the dry run to check space.

```sh
source .venv/bin/activate
python -m pip install -r requirements-isl50.txt
python download_all.py --dry-run
python download_all.py
```

Once the archive is ready, run the offline workflow. Repeat the same command after an interruption.

```sh
python main.py --workflow auto
```

The workflow checks local files, extracts features, tunes the model, calibrates rejection and evaluates held-out signers. Reports and checkpoints stay under `artifacts/candidates/isl50/`. The launcher and demo remain unchanged. See [the 50-sign guide](docs/isl50.md) for expert review, recovery and volunteer testing.

## Legacy INCLUDE training on the Intel Mac

Use Python 3.11, Node.js and the extracted INCLUDE dataset under `data/raw/INCLUDE_Dataset`. Run from the repository root. The Mac workflow uses local CPU training and needs no Drive account.

```sh
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
(cd apps/frontend && npm ci)
python main.py --status
```

Start or recover an interrupted run with `python main.py --workflow legacy --resume`. Check status first. One runner writes to the artifact directory at a time. Keep the Mac awake and allow space for about 54 GB of video arrays plus features, checkpoints and logs. The inspection ETA covers inspection alone. For a live view of the current stage use `tail -f artifacts/logs/inspect.log` or substitute the stage name.

The runner trains LSTM, GRU and Transformer models, compares validation scores and exports the winner. After freezing the model and vocabulary, run the following commands to evaluate on the reserved test videos and start the app.

```sh
python main.py --stage 12
python main.py --workflow app
```

Open [the local app](http://127.0.0.1:5173). The launcher waits for model readiness. To use a specific export set `ISL_BUNDLE_DIR` to its absolute directory. Keep the server on loopback. This is a single-user demo.

## Demonstrate and evaluate

1. Start the camera and choose **Record sign**. Sign with hands and shoulders in frame. Select **Finish sign** after the motion. Capture ends automatically at 90 received frames. Repeat for each word.
2. Check the words. Undo mistakes, then choose **Form sentence**. Review the editable suggestion before **Speak sentence**. The optional word speech mode reads only individual predictions.
3. In **Webcam test**, use a new volunteer who did not appear in training. Record one attempt per prompt, including misses. Save results before changing participant. The browser exports local JSON with a random participant ID and per-trial predictions and timing. No video is stored. Use one export per participant. Report partial sessions and shortlist results separately.
4. Select **Validation shortlist** for signs meeting the validation criteria. A star marks a candidate, not a guarantee of accuracy. The classifier still considers the full vocabulary. When no sign qualifies the option stays disabled.

The offline grammar component uses a small bigram language model over constrained English candidates. It covers greetings and short patterns such as *I + happy* and *she + teacher*. It preserves unsupported sequences for manual editing. It cannot translate continuous signing or add missing signs to the vocabulary. Speech uses the installed macOS Daniel voice. Check availability with `say -v '?'` before a demo.

## Verification

```sh
PYTHONPATH=ml python -m pytest ml/tests -q
python scripts/smoke_pipeline.py
(cd apps/frontend && npm run build)
```

The smoke run creates temporary videos with simulated landmarks. Real accuracy requires the full dataset and new participants. See [the evaluation protocol](docs/model_evaluation.md).

## Guides

- [Architecture](docs/architecture.md)
- [Pipeline commands](docs/pipeline.md)
- [Data management](docs/data_management.md)
- [Training](docs/model_training.md)
- [Evaluation and export](docs/model_evaluation.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Repository audit](docs/repository_audit.md)
- [Experimental RGB and ST-GCN training](docs/hybrid.md)

# Train and evaluate the offline 50-sign candidate

Run from the project root on the Mac with Python 3.11. The demo at StartDemo.command and its files in artifacts/connect/demo50 stay untouched. These commands train an isolated-sign classifier. Continuous signing, grammar upgrades and expansion to 500 signs are later work.

## 1. Download and retain the originals

```sh
source .venv/bin/activate
python -m pip install -r requirements-isl50.txt
python download_all.py --dry-run
python download_all.py
```

The standalone downloader uses [ISL-Connect videos](https://huggingface.co/datasets/bsenselab/ISL-Connect-videos/tree/004aadb655f58090ba60656bf57762d5954f107f) and [Kinetics R3D-18 weights](https://download.pytorch.org/models/r3d_18-b3b3357e.pth). Check source terms before sharing. The dry run can contact the catalog. The full run keeps 8,623 videos (141.85 GB) in `data/isl50/videos/` and 134 MB of weights in `data/isl50/r3d_18.pth`. Allow at least 150 GB free before starting an empty archive. The 12-frame pilot arrays lack body and facial features, so they cannot replace source videos.

Rerun the downloader to resume partial files. For unreliable connections try `python download_all.py --workers 2`. Completed files are checked by SHA-256. A damaged original is preserved with an unverified suffix. Run `python download_all.py --verify-only` for an offline audit.

Ask fluent ISL reviewers to check the signed forms in `data/isl50/review.csv`. Keep the identity columns intact. Use pending, approved or rejected in decision, and supply a reviewer ID for each decision. Pending records are eligible for development and counted separately. Rejected sources are omitted. A disputed fixed test clip stops evaluation so the benchmark cannot silently change. Review and consent require people.

## 2. Train through evaluation offline

```sh
python main.py --workflow auto
```

No downloads, exports or server launches occur here. Missing inputs stop the run. Use the separate downloader to repair them. Expect a lengthy first run on an Intel Mac. Keep it awake and on power. Repeating the command checks all source hashes again, reuses compatible cached features and resumes from completed epochs. The terminal prints progress. The existing `--status` command tracks the legacy pipeline.

| Signer IDs | Role | Original clips before review |
|---|---|---:|
| 001–011 | Training and augmentation | 6,401 |
| 012 | Trial and checkpoint selection | 563 |
| 013 | Temperature and rejection calibration | 476 |
| 014–015 | Evaluation only | 1,183 |

Each clip supplies 32 frames, four frozen video embeddings and 67 body, hand and facial landmarks per frame. The tracker resets between recordings. Training adds one synchronized variation of lighting, background and viewpoint plus landmark noise and dropout. The ST-GCN processes movement. Attention combines body, hand, face and RGB features before a temporal Transformer classifies the sign.

The workflow selects CUDA, Apple MPS or CPU. On this Intel Mac, 3D convolution falls back to CPU while the graph and Transformer can train on MPS. Two AdamW trials vary learning rate and dropout. Validation loss controls learning-rate reduction, checkpoint selection and early stopping after five stale epochs (30 maximum). The last completed epoch includes optimizer and scheduler state. Only load trusted local checkpoints.

The system rejects insufficient hand tracking, low calibrated confidence and low overall class evidence. Rejection is a heuristic calibrated on known signs. Measure false accepts separately on out-of-vocabulary signs, idle gestures and non-signing video before release.

Each version writes a separate folder under `artifacts/candidates/isl50/`. Use the path printed by the workflow.

- `sources.json` records signer assignments and source hashes.
- `training.json` and `trial-*.pt` contain validation histories and recovery state.
- `candidate.pt` contains the frozen classifier, labels and rejection policy.
- `test_predictions.json` and `report.json` give individual predictions, accuracy, wrong words, rejections, per-signer and per-sign results, plus latency on ten clips after warm-up. The latency includes decoding and extraction, excluding the web interface.
- `ml/configs/isl50_benchmark.json` pins the historical demo predictions, source hashes and demo checksum from hybrid50-v1. Its 100 clips form a subset of the test set. The demo returned 22 correct, 29 wrong and 49 rejected. The previous hybrid returned 38 correct and 62 wrong. Pass only with at least 39 correct and at most 29 wrong on these same clips. These signers are held out of candidate fitting but have been evaluated before.

## 3. Test with fresh volunteers

Use an unused local directory under data. The template has 150 prompts. Keep participant IDs pseudonymous. Obtain consent to store and score recordings, verify all three signers are new to the project, and retain each first attempt including failures. Use one short video per prompt. Paths are relative to the CSV. Mark consent, fresh and first_attempt as yes only after verifying each condition. Protect recordings and honor agreed retention periods.

```sh
export PYTHONPATH=ml:.
mkdir -p data/volunteers
python -m scripts.isl_volunteers data/volunteers/trials.csv --template
```

After collecting the clips, replace RUN_ID with the folder name printed during evaluation.

```sh
python -m scripts.isl_volunteers data/volunteers/trials.csv --candidate artifacts/candidates/isl50/RUN_ID
```

This scores both models on identical clips. It rejects duplicate files and exact matches to the run's development archive. File hashes cannot verify participant identity. The original report stays frozen. See `volunteers.json` for the independent result. Rejections count as misses. At least 128 of 150 attempts must be correct and the fixed benchmark must pass before considering expansion. Neither result changes the demo. Accuracy of 85–90% and latency below two seconds remain targets.

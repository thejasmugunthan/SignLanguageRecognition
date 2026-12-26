# ISL-Connect pilot

Run from the project root on the Mac with the existing virtual environment and frontend dependencies.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD/ml:$PWD"
python scripts/run_pilot.py
```

Open http://127.0.0.1:5174. The original model remains separate. Use Conversation for practice or one-sign video uploads. Check the word before speaking it. The 30-word vocabulary limits sentence formation. Review and edit the text manually.

For a formal trial, select Webcam test, choose one of three distinct new participants, start the camera, record the prompted sign, then finish. Each participant signs all 30 once. After Finish, attempts persist even on timeout. Consent and separate participant identities must be verified in person. No video is retained. Timing runs from Finish to the browser receiving the response. Avoid using the formal test for practice.

Copy connect_review.csv next to fresh videos and update filenames. Have an ISL reviewer check each signed form against the intended sign and confirm independence from previous training and testing before changing both flags to true. Do not use the INCLUDE diagnostic as reviewed evidence. The external run freezes its results.

```sh
python scripts/external_connect.py --manifest /path/to/connect_review.csv
python -m scripts.connect_control
```

The controller checks 90% unseen accuracy, 80% reviewed external accuracy, at least 26/30 per participant and 86/90 responses strictly under 2 seconds. Rejections count as missed. The last completed evidence step starts full download and training automatically if all checks pass. Run the controller again after an interruption. Monitor artifacts/connect/full/workflow.log. Full weights require separate evaluation before deployment.

## Reproduction in a fresh workspace

Landmarks come from [ISL-Connect](https://huggingface.co/datasets/bsenselab/ISL-Connect-landmarks) at the revision pinned in scripts/download_connect.py. Retain source attribution and check dataset terms before redistribution. Users 1–9 train the pilot, 10–11 select checkpoints, 12–13 test, and 14–15 remain reserved for full evaluation.

```sh
python scripts/download_connect.py
python scripts/train_connect.py --labels data/isl_connect/pilot.json --output artifacts/connect/pilot
python scripts/external_connect.py --diagnostic
```

The diagnostic requires the local INCLUDE test split. Do not tune on the held-out results. For a new model use a separate output directory and fresh independent evaluation.

## Mixed 30-sign experiment

From the repository root with the virtual environment active and PYTHONPATH=ml:. set, run the following commands in a fresh workspace with the original pilot, INCLUDE split CSVs and raw landmark caches available.

```sh
python -m scripts.expand_pilot
python scripts/train_connect.py --root data/isl_connect/expanded/Mediapipe --labels data/isl_connect/pilot.json --output artifacts/connect/expanded
python scripts/train_connect.py --root data/isl_connect/expanded/Mediapipe --labels data/isl_connect/pilot.json --include --output artifacts/connect/mixed
python -m scripts.compare_connect --models expanded mixed
python scripts/run_pilot.py --mixed
```

Open http://127.0.0.1:5175. In a separate terminal, use `export ISL_CONNECT_DIR="$PWD/artifacts/connect/mixed"` before the external evaluation or gate command to keep evidence separate. The mixed model uses the existing pilot hand representation. It restores INCLUDE landmark coordinates from the padded frame and samples roughly one INCLUDE clip per three Connect clips. Checkpoint selection averages validation macro F1 across the two datasets. Matching words can represent different signing variants. INCLUDE test results measure generalization within the combined data sources. They do not establish performance on new sources.

For an optional diagnostic, add `--outside /path/to/videos` to the comparison command. Use one MP4 file per clip named after its sign, optionally with a prefix ending in a hyphen. Check the matched clip count. This filename-based diagnostic never counts toward the reviewed external gate.

## 500-sign automatic orientation experiment

The original 500-sign app stays on port 5176. Launch the separate candidate with
`python scripts/run_pilot.py --adapt` at http://127.0.0.1:5177. Keep speech manual until you have checked the prediction. A confidence score is not a guarantee of correctness.

This experiment starts from the epoch-50 weights. It uses up to 14 examples per class from training signers 1–11 plus the matched INCLUDE training clips. For each clip it compares the original and mirrored landmark sequences. Mirroring exchanges the hand slots and visibility flags and reverses horizontal coordinates. This can confuse directional signs. A high score from either orientation can also turn an uncertain result into an incorrect word.

To reproduce from the existing recovery artifacts, keep the label order, dataset and recovery caches unchanged. Use a fresh experiment directory or archive previous experimental outputs first. Commands run from the project root with the virtual environment active and PYTHONPATH=ml:. set.

```sh
python -u -m scripts.adapt_connect
python -u -m scripts.select_adapt
python -m scripts.diagnostic_cislr
python -m scripts.compare_connect --outside data/cislr_check --models full_recovered full_adapt
```

With the candidate app running in a separate terminal, run `python -m scripts.replay_connect` to measure JPEG webcam replay. Replay timing measures Finish through the WebSocket response on localhost. The results cannot qualify as participant evidence.

The comparison uses 20 filename-matched [CISLR clips from SignBridge](https://github.com/bhavana2504-cse/SignBridge-Mission-26/tree/fbb040622483bc006618e6ea168c100c8da20db4/Videos). Paths and hashes are in data/cislr_check/sources.json. No reviewer has confirmed sign equivalence or signer independence. These clips are diagnostic only. No clips from this check were used to train the model. Do not distribute source material without checking permissions.

The automatic candidate uses the original weights because they scored higher than the six-epoch fine-tuning experiment on full validation with the same inference method. Both test signers have informed development. Obtain fresh, independently reviewed data before release. Do not infer readiness from the two-signer scores or from tests of the app code.

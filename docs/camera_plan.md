# Camera recognition improvement plan

1. Freeze the 30 demo prompts, all 500 prediction labels, existing checkpoints and split membership. Extract two INCLUDE training clips and one validation clip per prompt using the actual upload tracker. Keep missing-hand clips as failures in evaluation.
2. Fit a small correction to the existing model using the training tracks. Compare with the original dual-view model on raw validation videos and the full validation sets. Require better video accuracy and no more than one percentage point loss on either full validation set. Keep abstentions in the denominator and the confidence threshold unchanged.
3. Freeze the selected weights before diagnostics. Evaluate all 500 labels on the two previously studied signers and recheck the 20 outside videos over upload and simulated webcam. Neither qualifies as fresh independent evidence.
4. Retain 500-way recognition during 30-sign webcam sessions. Store the first response and timing per prompt without video. Enable corrections before speech in conversation mode only.
5. Verify the app and regression tests. Keep release blocked until at least 90% on fresh unseen signers, 80% on reviewed independent clips, 26/30 for each of three volunteers and 86/90 live results strictly under two seconds. Preserve previous applications for rollback.

## Local operation

From the project root, run the following commands to serve the selected checkpoint.

```sh
source .venv/bin/activate
export PYTHONPATH=ml:.
python scripts/run_pilot.py --camera
```

Open http://127.0.0.1:5178/. In Conversation, record or upload one isolated sign. Check the word and use Correct the last word if needed. Use Form sentence and check the editable text before pressing Speak sentence. No automatic speech occurs in this version.

Webcam test uses participant slots 1, 2 and 3. Have a different consenting new signer complete each slot. Use Conversation to practice. After Finish, each attempt is stored locally under the model checksum, including missed responses. No webcam video is saved. The 30 prompts test a subset of signs with the full vocabulary enabled. They cannot verify all 500 signs.

## Reproducible checks

The experiment uses the existing full_adapt checkpoint, saved splits, adapt/inputs.pt and recovery/validation.pt and unseen.pt. Preserve these and use a clean output location for a new experiment. The training command refuses to overwrite a completed run.

```sh
python -m scripts.camera_tracks
python -m scripts.train_camera
python -m pytest ml/tests -q
```

With the camera app running and the CISLR diagnostic set present, run `python -m scripts.check_camera`. This uses unscored replay. Do not use the app concurrently with the replay script. It writes results under artifacts/connect/camera_work.

Use two disjoint sets of genuinely new reviewed clips for the following commands. Use docs/connect_review.csv for the external set and docs/camera_fresh.csv for the new signer set. Use exact filenames relative to each manifest. Set the flags to true only after a reviewer has checked sign meanings, independence and signer provenance. No evaluation set may be used for fitting. The reports are write-once per model directory.

```sh
export ISL_CONNECT_DIR="$PWD/artifacts/connect/full_camera"
python -m scripts.external_connect --fresh-signers --manifest /path/to/fresh.csv
python -m scripts.external_connect --manifest /path/to/external.csv
python -m scripts.connect_control
```

The full-model check only reports status. It never starts another training run or replaces an existing app. The earlier automatic pilot trigger remains scoped to the 30-class pilot.

## Additional source experiment

The [ISL isolated-word dataset](https://huggingface.co/datasets/vidit031/isl-isolated-40words/tree/255ce7fd10da5d05bc30d59668ba256e5f02531c) contains material from multiple upstream sources. Only CISLR entries marked accepted and unique were sampled here. Preserve the [CISLR attribution](https://aclanthology.org/2022.emnlp-main.707/) and check upstream terms before distribution. Source IDs and hashes are in data/diversity/split.json. Signer identities and sign variants have not been independently verified.

Use `python -m scripts.diverse_tracks` to fetch and track the research clips and `python -m scripts.train_diverse` in a fresh experiment location to train the classifier head. This experiment does not update the live model. The extra clips cannot count as independent release evidence. Check the current camera model's saved participants with `python scripts/live_results.py`.

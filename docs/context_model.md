# Hands, body and face recognition experiment

## Reference architectures

[OpenHands, ACL 2022](https://aclanthology.org/2022.acl-long.150/) reports 94.7% for pose-based SLDPC and 91.2% for ST-GCN on the full INCLUDE experiment in Table 5. The relevant idea here is to learn temporal representations from pose landmarks and adapt the model to a smaller dataset. This experiment uses supervised training and does not import OpenHands weights.

[ISL-Connect, sections 6–7 and appendix C](https://arxiv.org/html/2612.32802v1) compares PopSign, MASA and I3D. In the 489-class leave-one-signer-out experiment at 30 fps, PopSign achieved 90.53% and MASA 86.63%. Transfer to INCLUDE yielded 62.89% over 78 visually matched signs. Those evaluation protocols differ from the 500-label classifier and the word-name matching used here. The study motivates measuring transfer independently. Our implementation borrows the idea of multi-resolution attention pooling with a learned gate from the MASA variant. It does not reproduce the paper's three encoders or auxiliary masked reconstruction objective.

## What runs locally

The 500-class classifier scores both hand orientations first. A separate network can provide evidence for 187 signs. It consumes 16 frames of relative coordinates and their temporal differences, body and hand visibility, wrist-relative fingers, shoulder-relative wrist trajectories, and 12 normalized distances describing lip, eye and brow motion. It uses convolution, a shared pre-normalization Transformer at two time scales, attention pooling and a learned scale gate. Facial landmarks are geometric features. The model does not classify emotions or identities.

The second pass runs only for hand scores below 0.95 when enough hand landmarks are present. The contextual prediction needs visible pose and hands on at least four frames each. An inconsistent pair of predictions can cause rejection. Model scores are uncalibrated. The hand classifier alone is used for high-scoring inputs and as a fallback when the context features are unavailable.

The contextual network trained on 2,080 usable mapped INCLUDE examples for 24 epochs. It then trained for 10 more epochs with mixed batches of INCLUDE examples and Amrita development clips. Each Amrita training clip had an original view and a segmented, background-altered view with brightness changes. Of 178 views, 176 passed hand visibility checks. No perturbed versions of held-out clips were used for fitting. The classifier sees only pose and shape geometry, not RGB frames. [Amrita SLR data attribution and split](amrita_evaluation.md).

The application streams hand tracking while recording. Hand points are sampled to at most 48 frames before recognition. A fresh tracker is created per recording. The end-to-end simulation records the time from Finish to response and the full replay wall time separately.

## Reproduction

Use the existing Python environment, frontend dependencies, full_camera weights, INCLUDE feature schema 2 and Amrita split. To retrain, use a fresh experiment workspace. Training and packaging refuse to replace saved results.

```sh
source .venv/bin/activate
export PYTHONPATH=ml:.
python -m scripts.context_cache
python -m scripts.train_context
python -m scripts.train_context --adapt
python -m scripts.fuse_context
python -m scripts.evaluate_context
python scripts/run_pilot.py --context
```

For an existing checkpoint, run only the last command after activating the environment. Open http://127.0.0.1:5180/. The previous camera app stays available on port 5178.

In another terminal with the same environment, run `python -m scripts.test_amrita_transport --port 8016` while the app is idle. This check submits videos through the normal upload and recognition socket endpoints. It never creates volunteer results.

## Limits

The INCLUDE comparison uses precomputed landmarks. Its split is by clip and does not establish signer independence. Out-of-vocabulary means the INCLUDE label did not match a model label after normalization. Synonyms or different sign forms may exist. The Amrita test recording group has already been used to assess earlier experiments and cannot qualify as fresh independent evidence. Treat all results as exploratory. Do not enable automatic speech for an unreviewed recognition.

## Expanded training experiment

The second version keeps the 500-label hand network fixed and fine-tunes the 187-label network from the adapted checkpoint. The archive yielded 159 extra training clips, of which 156 passed the visibility check. The remaining 52 extra test takes come from a previously evaluated recording group. The selection procedure uses validation data only. It penalizes wrong words and predictions on unmatched labels. The original model remains available on port 5180.

To start the saved candidate on port 5181 from the repository root, run the following commands.

```sh
source .venv/bin/activate
export PYTHONPATH=ml:.
python scripts/run_pilot.py --expanded
```

To reproduce the training run in a workspace with the original adapted model, cached features and Amrita archive, use the commands below. The training and packaging steps refuse to overwrite existing checkpoints.

```sh
python -m scripts.expand_context
python -m scripts.train_context --expanded
python -m scripts.fuse_context --expanded
python -m scripts.evaluate_context --expanded
python -m scripts.check_expansion
```

Run `python -m scripts.test_amrita_transport --port 8017` with the new app running. With the previous port 8016 benchmark also saved, run `python -m scripts.report_context --expanded`. The CSV pairs identical video hashes and targets. Socket timing starts at the finish message and includes rejections. It excludes frame capture and transmission.

### Paired results

| Evaluation | Original correct / wrong / rejected | Expanded correct / wrong / rejected |
| --- | --- | --- |
| INCLUDE matched labels, 430 clips | 375 / 10 / 45 | 377 / 9 / 44 |
| Additional Amrita takes, 52 clips offline | 14 / 4 / 34 | 17 / 3 / 32 |

The original accepted 86 of 186 unmatched INCLUDE clips. The expanded model accepted 80. These results support continued evaluation with manual confirmation. The 52 additional takes share a recording group with earlier evaluations, so they cannot establish performance on new signers.

| App route | Original correct / wrong / rejected | Expanded correct / wrong / rejected |
| --- | --- | --- |
| File upload | 5 / 5 / 17 | 8 / 4 / 15 |
| Webcam socket replay | 7 / 3 / 17 | 9 / 2 / 16 |

The two routes used the same 27 clips. Expanded replay returned 26 of 27 responses within two seconds after finish, including rejections. The 95th percentile was 1.69 seconds and the median full replay was 2.75 seconds. Other offline work ran concurrently. No live volunteers were tested. The local speech endpoint generated a valid WAV for the word Hello.

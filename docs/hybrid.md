# RGB and hand graph candidate

This experiment stays outside the live app. It uses the public [ISL-Connect videos](https://huggingface.co/datasets/bsenselab/ISL-Connect-videos) and [landmarks](https://huggingface.co/datasets/bsenselab/ISL-Connect-landmarks). Keep the source terms and attribution with any derived data. The two sources can contain the same recording. Their counts must not be added to estimate independent recordings.

The experiment assigns users 001–011 to training, 012–013 to validation and 014–015 to test before either training stage. Independence relies on the dataset's IDs. These participants may have appeared in earlier project evaluations. Use fresh volunteers for release verification.

The first stage learns from local HDF5 hand tracks. The second uses a 3D RGB convolution network together with two spatial graph and temporal convolution blocks. Each graph connects finger joints, palms and the two wrists. The graph retains hand shape, location, movement, detection and scale. A fused classifier adds a correction to hand logits. Each stage selects its checkpoint using validation accuracy. Both checkpoints are scored on the same paired test inputs, including missed detections.

Video sampling uses 12 frames per clip. MediaPipe runs on those frames before RGB downsampling. Acquisition caches only derived arrays and source hashes. Training varies exposure, lighting direction and peripheral background texture while protecting tracked hands. A shared perspective warp simulates modest viewpoint changes. It cannot reproduce occlusion or reveal details from another physical viewpoint.

## Run from the repository root

Activate the project environment and use an unused candidate name. This assumes the existing full ISL-Connect HDF5 directory and demo label map.

```sh
source .venv/bin/activate
export PYTHONPATH=ml:.
python -m scripts.hybrid_data
python -m scripts.train_hybrid hybrid-next
python -m scripts.train_hybrid hybrid-next --predict /path/to/clip.mp4
```

For the complete demo vocabulary, pass --full to both acquisition and training. Use --takes 2 on both for up to two clips per person and word. Downloads resume from completed arrays. Full acquisition can transfer many gigabytes. Each run writes labels, a source manifest, two checkpoints and results under artifacts/candidates. Prediction returns closed-set scores and has no rejection threshold.

Before changing StartDemo.command, compare the complete vocabulary against the frozen demo on the same new participants, reviewed sign variants and out-of-vocabulary trials. Include per-person accuracy, wrong accepts, rejections and latency. Previously inspected test scores are development evidence only.

## Compare with the demo

Run the following with the project environment above. The baseline script replays all cached test examples, downloading original videos again when necessary. It checks the source hash, uses the existing upload preprocessing and recognizer, and stores individual results under data/hybrid/baseline. The report script checks every pairing against the candidate manifest and refuses to overwrite an existing comparison.

```sh
python -m scripts.hybrid_baseline
python -m scripts.hybrid_report artifacts/candidates/hybrid50-v1
```

## Recorded 50-word run

The hybrid50-v1 run used 5,226 landmark training tracks and 1,039 validation tracks. Its 750 distinct video hashes cover one clip per label per signer, with 550 training, 100 validation and 100 test clips. Graph pretraining ran for 25 epochs and selected epoch 15. Paired training ran for 18 epochs and selected epoch 9 with 66% validation accuracy.

| System | User 014 correct | User 015 correct | Correct | Wrong | Rejected |
|---|---:|---:|---:|---:|---:|
| Frozen demo | 6/50 | 16/50 | 22 | 29 | 49 |
| Graph only | 6/50 | 19/50 | 25 | 75 | 0 |
| Hybrid | 10/50 | 28/50 | 38 | 62 | 0 |

Retain the demo. The new models always pick a word, and both make more wrong predictions. The graph checkpoint also differs in training data and fine-tuning, so the improvement cannot be attributed to RGB alone. Ten test recordings were already scored during the five-word pilot. Both test signer IDs were excluded from all candidate training and validation. This is a development benchmark with only two test people, not a fresh release trial.

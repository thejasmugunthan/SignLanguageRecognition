# Amrita SLR experiment

The 500-sign camera model remains available on port 5178. The separate experiment uses port 5179 and stores its own evidence. Webcam replay sends video frames through the ordinary recognition route. It does not submit participant trials.

## Data and attribution

Sasidharan et al. (2025), [Amrita SLR – Real Time ISL Dataset, version 1](https://doi.org/10.17632/dtg9s785v8.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The publisher describes seven signers and varied mobile cameras, backgrounds, distances and poses. That description covers the whole dataset. The subset may not represent every condition. Local changes include selecting a subset, resizing and sampling frames, extracting hand coordinates and augmenting timing and geometry.

The publisher archive is verified by SHA-256. The split manifest at data/amrita/split.json contains original member paths, labels, source hashes and recording groups. Training takes one deterministic example per matching generic filename pattern per label. Two named filename groups are reserved separately for validation and test, one clip per label per group. The names are proxies for recording groups. Signer independence and exact sign equivalence are unverified. These clips cannot satisfy the fresh volunteer or reviewed external evidence requirements.

## Reproduction

From a checkout with the current full_camera model and previous development caches, activate the virtual environment. Use an empty experiment output folder to preserve prior results.

```sh
source .venv/bin/activate
export PYTHONPATH=ml:.
python scripts/download_amrita.py
python -m scripts.amrita_tracks
python -c 'from scripts.train_amrita import precompute; precompute()'
python -u -m scripts.train_amrita
python scripts/run_pilot.py --amrita
```

From a second terminal with the same environment, run the following while the experiment server is idle.

```sh
python -m scripts.test_amrita_transport --port 8015
```

The classifier trains for eight epochs with a frozen feature extractor, new examples and replay from the previous 9,124-example training pool. Every prediction considers all 500 labels. An epoch qualifies only if Amrita validation accuracy improves and no existing validation accuracy declines by more than one percentage point. Epoch zero means the original weights were retained. Test data is scored after model selection. Rejections and tracking failures count as misses.

Check artifacts/connect/full_amrita/selection.json for the validation history, test.json for the paired comparison and artifacts/connect/amrita_work/transport_8015.json for HTTP and webcam simulation results. Replay latency measures elapsed time from Finish to the received response. Replay does not measure real camera setup or user behavior.

# Model release review

**Release blocked for unfamiliar signers.** The original Transformer remains unchanged in `artifacts/exports/run-61226b2373b1`. The comparison bundle is isolated in `artifacts/candidates/consensus-v1`. It is for reproducibility and evaluation only.

## What changed

MotionNet was trained on 3,052 training sequences for 40 epochs on the Mac. It uses 32 time steps from the active hand interval, upper-body pose, hand coordinates and detection masks. It excludes the face mesh. Training varies speed, timing, spatial scale and hand dropout. Validation macro F1 selects the checkpoint. The original Transformer did not change.

The combined system averages both models’ probability scores for ranking. Automatic transcription requires agreement, a score of at least 0.70 and hand detections in at least 25% of sampled frames. Scores are model outputs, not calibrated probabilities of correctness. The threshold was retained from the original export. Class names and weights are verified together. No new words were added.

## Evidence

The original test split was already used for reporting in the previous review. Treat these numbers as regression checks. The split is by video and may contain familiar signers.

| Model | Validation top 1 | Test top 1 | Test macro F1 | Correct automatic | Wrong automatic | Rejected |
|---|---:|---:|---:|---:|---:|---:|
| Transformer | 95.78% | 94.64% | 94.89% | 563 | 12 | 41 |
| MotionNet | 93.02% | 91.88% | 91.52% | 508 | 9 | 99 |
| Combined | 96.92% | 95.62% | 96.19% | 527 | 5 | 84 |

Both splits contain 616 clips spanning 262 signs. Top 1 and macro F1 use the highest ranked class before rejection. The combined model automatically recognized 36 fewer clips correctly while avoiding seven incorrect words. This tradeoff matters for live use.

Ten additional [SignBridge videos](https://github.com/bhavana2504-cse/SignBridge-Mission-26/tree/main/Videos) were kept outside training and selection. These include Friend, Hello, Hospital, Market, School, Student, Teacher, Thank you, Today and You. Exact file hashes were checked against all three local splits. Different files do not prove distinct people. These clips cover ten signs and do not measure general accuracy. The original Transformer ranked zero correctly. Both MotionNet and the combined system ranked three correctly. The combined model rejected all ten. Do not tune on these clips and then present them as fresh test evidence.

## Reproduce on a new version

Use a new output name. Set the project root as the working directory. The training script consumes existing schema 2 arrays and never trains on external clips. The evaluation script uses the existing local video splits. Reserve fresh people for final evaluation.

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD/ml:$PWD"
base=artifacts/exports/run-61226b2373b1
candidate=artifacts/candidates/motion-next
python scripts/train_motion.py --output "$candidate"
python scripts/evaluate_motion.py --bundle "$base" --candidate "$candidate"
python scripts/package_motion.py --source "$base" --candidate "$candidate" --destination artifacts/candidates/consensus-next
python scripts/check_external.py --bundle artifacts/candidates/consensus-next --manifest /path/to/trials.csv --output artifacts/reports/next-external.json
```

The external CSV needs video and sign columns. Paths are relative to the CSV. Use exact label keys or __idle__ for nonsigning clips. The checker refuses duplicate clips and files present in the dataset. Keep only consented recordings and record participant separation independently.

## Evidence required before release

Collect representative signing variations from multiple verified participants for training, with disjoint people for validation and a new reserved test cohort. Include real webcam lighting, framing, pauses, repeated words and idle gestures. Match sign variants with fluent ISL reviewers. Record per-person and per-sign results, coverage, missed words, false accepts on idle clips and response time. Set acceptance targets before opening the reserved test. The present data cannot establish readiness for public use.

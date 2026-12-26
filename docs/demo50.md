# Final-year demonstration

Double-click StartDemo.command on this Mac. Keep its Terminal window open. When already running, open http://127.0.0.1:5182/. The earlier 500-sign experiment remains separate on port 5181.

1. Read the supported words. Choose one sign per recording. Keep both shoulders and hands in frame.
2. Select Start camera, Record sign and Finish sign, or upload one short clip.
3. Review each recognized word. Uncertain suggestions require manual selection. Use Undo or Correct the last word when needed.
4. Select Form sentence, edit the result and select Speak sentence. The offline grammar covers limited patterns such as Mother + Happy. Other sequences can remain unchanged.
5. For formal testing use Webcam test with three new participants. Aim for at least 26 correct first attempts per person out of 30 and 95% of responses under two seconds. Keep those results separate from replays.

## Architecture and limitations

The demo uses MediaPipe Holistic on 16 sampled frames. It avoids a separate hand detector veto before holistic processing. Two dilated temporal convolution networks and a two-scale Transformer average their logits over 50 words and a rejection class. This class learns from other matched INCLUDE words. It cannot cover all gestures or backgrounds. The ensemble uses shoulder-relative positions, hand shape, facial distances, visibility and frame differences. It needs hands on at least two sampled frames and pose on four. A validation-selected score threshold of 0.35 filters uncertain results. Scores are not calibrated probabilities of correctness.

The 50 words were selected from training coverage and existing prompt preferences. The 27 Amrita words are included. The models trained on 2,446 feature sequences including augmented views. The test contains 104 correct, one incorrect and 13 rejected predictions on 118 matched INCLUDE clips. Of 498 unmatched clips, 48 were accepted. The 52 additional Amrita takes yielded 33 correct, six wrong and 13 rejected. These are repeated recording groups and the vocabulary is narrower than the earlier model. Neither comparison measures accuracy on unseen volunteers.

## Reproduction

With .venv activated and PYTHONPATH=ml:. exported, use python -m scripts.evaluate_demo for cached tests. With the demo running, python -m scripts.test_amrita_transport --port 8018 replays 27 clips over both routes. The transport report is in artifacts/connect/amrita_work/transport_8018.json. The saved demo requires no retraining. To rebuild in a separate prepared workspace use python -m scripts.train_demo with the original INCLUDE and Amrita feature caches and expanded training manifest. The output directory must be new.

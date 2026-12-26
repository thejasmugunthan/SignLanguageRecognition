# Mac repair verification

The repair work builds on main at adf92e7. The original audit describes the state before these changes. The application is a local college demo. Public hosting was not tested.

## Verified on the Intel Mac

- All 22 Python tests passed. Two warnings remain about the Starlette test client and PyTorch Transformer optimization. The dependency check and frontend TypeScript and Vite build passed.
- The path check mapped 4,284 raw files to 262 distinct category/sign keys. Before filtering, the deterministic video split assigned 3,052 / 616 / 616 files with all 262 keys present in each split. No video paths overlapped. No verified signer IDs were available.
- The synthetic pipeline passed all ten stages, resumed and recovered a damaged normalized array. Tests cover corrupt and missing training checkpoints and concurrent runner protection.
- A separate temporary run used four clips each of happy and sad. It extracted real landmarks, trained all three networks for one epoch, exported a winner and evaluated two test videos. Both checkpoint and export loaded in the API, and a recorded clip returned a WebSocket prediction. This sample is too small for accuracy conclusions.
- Replaying identical frames from one real clip through the training and application landmark paths gave zero maximum absolute difference in their 64 × 1,633 features. Camera compression, different recording speeds and people remain sources of variation.
- A headless browser with a simulated camera and mocked predictions exercised recording, sentence formation, a prompted trial, result download and camera shutdown. The Mac speech endpoint separately generated WAV audio with the Daniel voice.

## Pending evidence

The full local run was launched with automatic recovery. Query its current state with `python main.py --status`. Stage percentages cover one stage. For this launch the combined log is `artifacts/logs/mac-run.log`. If interrupted, use `python main.py --workflow legacy --resume`. Avoid editing training code or settings mid-run.

After completion, inspect per-sign support and the validation shortlist, freeze the model and evaluate once with `python main.py --stage 12`. Use the [webcam protocol](model_evaluation.md) with new volunteers. Report idle false positives, misses, repeated signs, latency and whether the reviewed sentence preserves meaning. A participant study and a live, disconnected rehearsal have not been performed. No overall accuracy improvement has been established.

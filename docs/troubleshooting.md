# Troubleshooting

- Missing dataset. Check ISL_DATASET_ROOT and the Drive mount.
- Missing signer IDs. Supply a matching signer CSV or inspect the video split warning.
- Insufficient disk space. Review reports/storage_estimate.json and available Drive space before processing.
- Corrupt output. Run the automatic workflow with --resume. It validates outputs and rebuilds affected stages.
- Incompatible checkpoint. Use the original configuration and data or start a new run in a separate artifact root.
- CUDA unavailable. Select a GPU runtime in Colab and check torch.cuda.is_available().
- MediaPipe import errors. Check the active Python version and requirements-colab.txt, then restart the runtime if needed.
- Failed video. Inspect preprocessing_report.csv and landmark_extraction_report.csv for the error. Correct the input and resume.

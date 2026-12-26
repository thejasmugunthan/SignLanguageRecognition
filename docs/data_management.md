# Data management

The default dataset location is data/raw/INCLUDE_Dataset. The training key is category/sign, including the numbered folder. A nested Extra folder belongs to the same sign. Flat class/video datasets also work. The app removes numbering for display. Override the path with ISL_DATASET_ROOT.

Set ISL_SIGNER_METADATA to a CSV with video and signer_id columns to supply genuine signer IDs. Video paths must match the relative paths in the validation report. A supplied signer file must cover every video. The split keeps signers separate and requires all labels in training. Without a file, the default video split reserves at least one validation and one test clip per class with three or more examples. Smaller classes remain in training. The split summary lists unevaluated signs. This split cannot establish performance on new people.

Processed RGB frames use uint8 arrays. At the default 64 frames of 256 by 256 pixels, each array needs about 12 MiB. The runner writes a storage estimate under reports. Landmarks, feature arrays, checkpoints and exports need additional space.

Set ISL_CONFIG to a JSON settings file based on ml/configs/default.json. Paths are controlled by environment variables. Use separate roots for independent experiments.

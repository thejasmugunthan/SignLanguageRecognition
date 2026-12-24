# Data management

The default dataset location is data/raw/INCLUDE_Dataset. Each immediate subdirectory represents a class. Override the path with ISL_DATASET_ROOT.

Set ISL_SIGNER_METADATA to a CSV with video and signer_id columns to supply genuine signer IDs. Video paths must match the relative paths in the validation report. Grouped splits are attempted when IDs are complete and class coverage permits. Otherwise the splitter uses video stratification and logs the limitation.

Processed RGB frames use uint8 arrays. At the default 64 frames of 256 by 256 pixels, each array needs about 12 MiB. The runner writes a storage estimate under reports. Landmarks, feature arrays, checkpoints and exports need additional space.

Set ISL_CONFIG to a JSON settings file based on ml/configs/default.json. Paths are controlled by environment variables. Use separate roots for independent experiments.

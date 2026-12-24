# Colab setup

1. Make the upgraded branch available in the GitHub repository when authorized. The notebook defaults to the updgred-architecture branch.
2. Open ml/notebooks/isl_colab_workflow.ipynb in Colab and select a GPU runtime.
3. Put the extracted dataset in MyDrive/ISL_Project/data/raw/INCLUDE_Dataset. Change BASE, DATASET or BRANCH in the setup cell if needed.
4. Run cells in order. The notebook mounts Drive, checks dependencies, configures paths and runs each stage.
5. After a disconnect, rerun setup cells 1 through 6 and the shared runner cell. Uncomment workflow() in the recovery cell.

The notebook preserves the runtime's PyTorch installation. Dependency compatibility must be verified in the active Colab runtime. Outputs and checkpoints live on Drive.

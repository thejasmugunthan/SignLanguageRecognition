# Architecture

The ISL system classifies isolated signs. Continuous sentence translation remains outside the current scope.

The shared runner connects dataset inspection, validation, splitting, video preprocessing, landmark extraction, feature engineering, normalization, training, validation, and export. The Colab notebook invokes the same modules used locally.

MediaPipe Holistic produces left hand, right hand, pose and face coordinates and detection masks. The feature builder concatenates these in a fixed order. Training and inference share normalization logic and model definitions. FastAPI and React remain separate application components.

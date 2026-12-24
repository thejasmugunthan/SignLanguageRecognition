from sign_language.config import DATA_ROOT, ARTIFACT_ROOT
import cv2
import logging
import time

from pathlib import Path

from sign_language.config import PROJECT_ROOT

from sign_language.inference.model_loader import (
    statistics_path,
    load_best_model,
    load_label_map
)

from sign_language.inference.feature_processor import (
    FeatureProcessor,
    FeatureNormalizer
)

from sign_language.inference.prediction_engine import (
    PredictionEngine
)

from sign_language.inference.prediction_smoother import (
    PredictionSmoother
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


FEATURE_DIR = (
    DATA_ROOT / "features" / "engineered"
)


def draw_landmarks(frame, results, processor):

    mp_drawing = processor.mp_holistic

    drawing = __import__("mediapipe").solutions.drawing_utils

    drawing.draw_landmarks(
        frame,
        results.left_hand_landmarks,
        mp_drawing.HAND_CONNECTIONS
    )

    drawing.draw_landmarks(
        frame,
        results.right_hand_landmarks,
        mp_drawing.HAND_CONNECTIONS
    )

    drawing.draw_landmarks(
        frame,
        results.pose_landmarks,
        mp_drawing.POSE_CONNECTIONS
    )


def main():

    logger.info("Starting real-time ISL recognition")

    # Load trained model
    model, model_name, device = load_best_model()

    label_map = load_label_map()

    # Load training normalization statistics
    normalizer = FeatureNormalizer(
        statistics_path=statistics_path()
    )

    # Initialize pipeline
    import json
    import os
    bundle = os.environ.get("ISL_BUNDLE_DIR")
    inference_config = json.loads((Path(bundle) / "inference_config.json").read_text()) if bundle and (Path(bundle) / "inference_config.json").exists() else None
    processor = FeatureProcessor(
        sequence_length=inference_config["preprocessing"]["frames"] if inference_config else None,
        feature_dim=1633,
        mediapipe_settings=inference_config["mediapipe"] if inference_config else None
    )

    engine = PredictionEngine(
        model=model,
        label_map=label_map,
        device=device,
        normalizer=normalizer
    )

    smoother = PredictionSmoother(
        window_size=7,
        confidence_threshold=0.70
    )

    # Open webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to open webcam")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_prediction_time = 0

    prediction_interval = 0.15

    current_sign = "Waiting..."
    current_confidence = 0.0

    try:

        while True:

            success, frame = camera.read()

            if not success:
                logger.warning("Unable to read webcam frame")
                break

            frame = cv2.flip(frame, 1)

            results = processor.process_frame(frame)

            draw_landmarks(
                frame,
                results,
                processor
            )

            sequence = processor.get_sequence()

            if sequence is not None:

                current_time = time.time()

                if (
                    current_time - last_prediction_time
                    >= prediction_interval
                ):

                    prediction = engine.predict(sequence)

                    stable_class = smoother.update(
                        prediction["class_id"],
                        prediction["confidence"]
                    )

                    if stable_class is not None:

                        current_sign = label_map.get(
                            stable_class,
                            "Unknown"
                        )

                        current_confidence = (
                            prediction["confidence"]
                        )

                    last_prediction_time = current_time

            # Display prediction
            cv2.rectangle(
                frame,
                (10, 10),
                (600, 120),
                (30, 30, 30),
                -1
            )

            cv2.putText(
                frame,
                f"Model: {model_name.upper()}",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Sign: {current_sign}",
                (25, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {current_confidence:.2%}",
                (25, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Press Q to quit | R to reset",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Real-Time ISL Recognition",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("r"):

                processor.reset()
                smoother.reset()

                current_sign = "Waiting..."
                current_confidence = 0.0

    finally:

        camera.release()

        processor.close()

        cv2.destroyAllWindows()

        logger.info("Camera application stopped")


if __name__ == "__main__":
    main()

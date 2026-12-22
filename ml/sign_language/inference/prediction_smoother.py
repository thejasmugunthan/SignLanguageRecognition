from collections import deque, Counter


class PredictionSmoother:

    def __init__(
        self,
        window_size=7,
        confidence_threshold=0.70
    ):

        self.predictions = deque(
            maxlen=window_size
        )

        self.confidence_threshold = confidence_threshold

    def update(self, class_id, confidence):

        if confidence < self.confidence_threshold:

            self.predictions.clear()
            return None

        self.predictions.append(class_id)

        if len(self.predictions) < 4:
            return None

        counts = Counter(self.predictions)

        predicted_class, frequency = counts.most_common(1)[0]

        if frequency >= 4:
            return predicted_class

        return None

    def reset(self):

        self.predictions.clear()
from sign_language.models.lstm_model import LSTMModel
from sign_language.models.gru_model import GRUModel
from sign_language.models.transformer_model import TransformerModel
from sign_language.config import load_settings


def create_model(
    model_name,
    input_size,
    num_classes,
    architecture=None
):

    model_name = model_name.lower()
    if model_name not in {"lstm", "gru", "transformer"}:
        raise ValueError(f"Unsupported model: {model_name}")
    options = architecture if architecture is not None else load_settings()["models"][model_name]

    if model_name == "lstm":

        return LSTMModel(
            input_size=input_size,
            num_classes=num_classes,
            **options
        )

    elif model_name == "gru":

        return GRUModel(
            input_size=input_size,
            num_classes=num_classes,
            **options
        )

    elif model_name == "transformer":

        return TransformerModel(
            input_size=input_size,
            num_classes=num_classes,
            **options
        )

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

from sign_language.models.lstm_model import LSTMModel
from sign_language.models.gru_model import GRUModel
from sign_language.models.transformer_model import TransformerModel


def create_model(
    model_name,
    input_size,
    num_classes
):

    model_name = model_name.lower()

    if model_name == "lstm":

        return LSTMModel(
            input_size=input_size,
            hidden_size=256,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.3
        )

    elif model_name == "gru":

        return GRUModel(
            input_size=input_size,
            hidden_size=256,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.3
        )

    elif model_name == "transformer":

        return TransformerModel(
            input_size=input_size,
            num_classes=num_classes,
            d_model=256,
            num_heads=8,
            num_layers=3,
            dropout=0.3
        )

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )
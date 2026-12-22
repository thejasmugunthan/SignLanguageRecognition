"""Inspect supported model architectures without training."""
import argparse
from sign_language.models.model_factory import create_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-size", type=int, default=1633)
    parser.add_argument("--classes", type=int, default=100)
    args = parser.parse_args()
    if args.input_size < 1 or args.classes < 1:
        parser.error("Dimensions must be positive")
    for name in ("lstm", "gru", "transformer"):
        model = create_model(name, args.input_size, args.classes)
        count = sum(p.numel() for p in model.parameters())
        print(f"{name}: {count:,} parameters (input={args.input_size}, classes={args.classes})")


if __name__ == "__main__":
    main()

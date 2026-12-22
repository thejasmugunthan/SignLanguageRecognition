from sign_language.config import DATA_ROOT, ARTIFACT_ROOT
import pandas as pd
import matplotlib.pyplot as plt

from sign_language.config import PROJECT_ROOT


REPORTS_DIR = ARTIFACT_ROOT / "reports"


def main():

    results_path = (
        REPORTS_DIR / "validation_model_comparison.csv"
    )

    if not results_path.exists():
        raise FileNotFoundError(
            "Run evaluate.py first."
        )

    df = pd.read_csv(results_path)

    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1"
    ]

    print("\nMODEL COMPARISON")
    print("=" * 70)

    print(
        df[["model"] + metrics].to_string(index=False)
    )

    best_model = df.sort_values(
        "macro_f1",
        ascending=False
    ).iloc[0]

    print("\nBEST MODEL")
    print("=" * 70)

    print("Model:", best_model["model"])
    print("Accuracy:", round(best_model["accuracy"], 4))
    print("Macro F1:", round(best_model["macro_f1"], 4))

    # Metric comparison chart
    df.set_index("model")[metrics].plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Validation Model Performance Comparison")
    plt.ylabel("Score")
    plt.xlabel("Model")

    plt.ylim(0, 1)
    plt.xticks(rotation=0)

    plt.tight_layout()

    output_path = (
        REPORTS_DIR / "validation_model_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close()

    print("\nChart saved:", output_path)


if __name__ == "__main__":
    main()
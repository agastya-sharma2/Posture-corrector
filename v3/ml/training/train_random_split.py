
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split

from ml.training.common import (
    FIGURES_PATH,
    POSTURE_ORDER,
    GEOMETRY_FEATURE_COLUMNS,
    load_training_data,
    create_model,
)


def evaluate_random_split(X, y, feature_set_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = create_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 60)
    print(f"RANDOM SPLIT: {feature_set_name.upper()}")
    print("=" * 60)

    print(f"Training observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")

    print(f"\nAccuracy: {accuracy:.4f} ({accuracy:.2%})")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=POSTURE_ORDER,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=POSTURE_ORDER,
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Random 80/20 Split - {feature_set_name}")
    plt.tight_layout()

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    output_path = (
        FIGURES_PATH
        / f"confusion_random_{feature_set_name}.png"
    )

    plt.savefig(output_path)
    plt.close()

    print(f"Confusion matrix saved: {output_path}")

    return accuracy


def main():
    X, y, subjects, sessions = load_training_data()

    X_geometry = X[GEOMETRY_FEATURE_COLUMNS].copy()

    print("\nRANDOM 80/20 SPLIT EXPERIMENTS")
    print("=" * 60)

    evaluate_random_split(X, y, "all_features")

    evaluate_random_split(
        X_geometry,
        y,
        "geometry_only",
    )


if __name__ == "__main__":
    main()

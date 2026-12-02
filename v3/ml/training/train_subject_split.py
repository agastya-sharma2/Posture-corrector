
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from ml.training.common import (
    FIGURES_PATH,
    POSTURE_ORDER,
    GEOMETRY_FEATURE_COLUMNS,
    load_training_data,
    create_model,
)


def evaluate_subject_split(
    X,
    y,
    subjects,
    test_subject,
    feature_set_name,
):
    train_mask = subjects != test_subject
    test_mask = subjects == test_subject

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    model = create_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 60)
    print(f"SUBJECT SPLIT: {feature_set_name.upper()}")
    print("=" * 60)

    print(f"Training subject: all except {test_subject}")
    print(f"Testing subject: {test_subject}")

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

    plt.title(
        f"Leave-One-Subject-Out - "
        f"{feature_set_name} - {test_subject}"
    )

    plt.tight_layout()

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    output_path = (
        FIGURES_PATH
        / f"confusion_{feature_set_name}_excluding_{test_subject}.png"
    )

    plt.savefig(output_path)
    plt.close()

    print(f"Confusion matrix saved: {output_path}")

    return accuracy


def main():
    X, y, subjects, sessions = load_training_data()

    X_geometry = X[GEOMETRY_FEATURE_COLUMNS].copy()

    participants = sorted(subjects.unique())

    print("\nPARTICIPANTS:", participants)

    for feature_set_name, feature_data in [
        ("all_features", X),
        ("geometry_only", X_geometry),
    ]:
        print("\n" + "=" * 60)
        print(f"FEATURE SET: {feature_set_name.upper()}")
        print("=" * 60)

        accuracies = []

        for test_subject in participants:
            accuracy = evaluate_subject_split(
                feature_data,
                y,
                subjects,
                test_subject,
                feature_set_name,
            )

            accuracies.append(accuracy)

        average_accuracy = sum(accuracies) / len(accuracies)

        print(
            f"\nAverage accuracy for {feature_set_name}: "
            f"{average_accuracy:.2%}"
        )


if __name__ == "__main__":
    main()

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


def evaluate_session_split(
    X,
    y,
    sessions,
    test_session,
    feature_set_name,
):
    train_mask = sessions != test_session
    test_mask = sessions == test_session

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    model = create_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 60)
    print(f"SESSION SPLIT: {feature_set_name.upper()}")
    print("=" * 60)

    print(f"Testing session: {test_session}")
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

    print("\nConfusion Matrix:")
    print(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=POSTURE_ORDER,
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(
        f"Leave-One-Session-Out - "
        f"{feature_set_name} - {test_session}"
    )

    plt.tight_layout()

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    output_path = (
        FIGURES_PATH
        / f"confusion_session_{feature_set_name}_{test_session}.png"
    )

    plt.savefig(output_path)
    plt.close()

    print(f"Confusion matrix saved: {output_path}")

    return accuracy, y_test, predictions



def main():
    X, y, subjects, sessions = load_training_data()

    X_geometry = X[GEOMETRY_FEATURE_COLUMNS].copy()

    unique_sessions = sorted(sessions.unique())

    print("\nUNIQUE SESSIONS:", len(unique_sessions))

    for feature_set_name, feature_data in [
        ("all_features", X),
        ("geometry_only", X_geometry),
    ]:
        print("\n" + "=" * 60)
        print(f"FEATURE SET: {feature_set_name.upper()}")
        print("=" * 60)

        accuracies = []
        all_y_true = []
        all_y_pred = []

        # Test each session independently
        for test_session in unique_sessions:
            accuracy, y_true, y_pred = evaluate_session_split(
                feature_data,
                y,
                sessions,
                test_session,
                feature_set_name,
            )

            accuracies.append(accuracy)
            all_y_true.extend(y_true.tolist())
            all_y_pred.extend(y_pred.tolist())

        average_accuracy = sum(accuracies) / len(accuracies)

        # Combined evaluation
        print("\n" + "=" * 60)
        print("COMBINED SESSION PREDICTIONS")
        print("=" * 60)

        print("\nOverall Classification Report:")
        print(
            classification_report(
                all_y_true,
                all_y_pred,
                labels=POSTURE_ORDER,
                zero_division=0,
            )
        )

        combined_matrix = confusion_matrix(
            all_y_true,
            all_y_pred,
            labels=POSTURE_ORDER,
        )

        print("\nCombined Confusion Matrix:")
        print(combined_matrix)

        display = ConfusionMatrixDisplay(
            confusion_matrix=combined_matrix,
            display_labels=POSTURE_ORDER,
        )

        display.plot(cmap="Blues", values_format="d")

        plt.title(
            f"Combined Leave-One-Session-Out - {feature_set_name}"
        )

        plt.tight_layout()

        output_path = (
            FIGURES_PATH
            / f"confusion_session_combined_{feature_set_name}.png"
        )

        plt.savefig(output_path)
        plt.close()

        print(f"Combined confusion matrix saved: {output_path}")

        # Session summary
        print("\n" + "=" * 60)
        print("SESSION CROSS-VALIDATION SUMMARY")
        print("=" * 60)

        print(f"Sessions tested: {len(accuracies)}")
        print(f"Average accuracy: {average_accuracy:.2%}")
        print(f"Minimum accuracy: {min(accuracies):.2%}")
        print(f"Maximum accuracy: {max(accuracies):.2%}")




if __name__ == "__main__":
    main()
